"""Durable, scoped owner decisions over verified fixture evidence."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec
from agent_optimizer_lab.control import (
    CandidateReview,
    ModelAccess,
    PromotionApplicability,
)
from agent_optimizer_lab.decision import (
    DecisionTask,
    StrategyOption,
    configuration_digest,
)
from agent_optimizer_lab.memory import (
    ArtifactReference,
    EvidenceScope,
    ExperimentRecord,
    ObservedMetrics,
    SQLiteExperimentMemory,
)
from agent_optimizer_lab.optimization.candidates import (
    RegisteredConfiguration,
    VariantFamily,
)
from agent_optimizer_lab.promotion import MemoryPromotionVerifier
from agent_optimizer_lab.research.lifecycle import (
    Freshness,
    IntegrityCheck,
    Receipt,
    Revocation,
)
from agent_optimizer_lab.research.retrieval import EvidenceCustody, record_ref
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.runtime.promotion import (
    OwnerPromotionGrant,
    PromotionIntent,
    PromotionRefused,
    PromotionService,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    ProjectLimits,
    SQLiteRuntimeRegistry,
    StrategyDefinition,
    StrategyRef,
    TaskDefinition,
)

_NOW = datetime(2026, 1, 10, tzinfo=UTC)
_POLICY = "fixture-owner-policy"
_MODEL = ModelAccess(provider_id="fixture", model_id="test-model")
_SCOPE = DeploymentScope(
    project_id="project", project_version=1, task_id="task", task_version=1
)
_TASK = DecisionTask(
    scope="project.task",
    task_family="normalization",
    dataset_id="fixture",
    dataset_revision="v1",
    dataset_sha256="e" * 64,
    evaluator_sha256="f" * 64,
    min_quality=0.9,
)
_VARIANTS = ("first", "second", "third")


def _strategy(name: str, variant: VariantFamily) -> StrategyDefinition:
    profile = ModelProfile.model_validate(
        {
            **_MODEL.model_dump(),
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "max_context_tokens": 100,
                "tool_calling": False,
                "reasoning": False,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "0",
                "cached_input_per_million": "0",
                "cache_write_per_million": "0",
                "output_per_million": "0",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )
    config = CompositionConfig(
        composition_id=name,
        stages=(StageSpec(stage_id=f"{name}-execution", kind="execute"),),
    )
    return StrategyDefinition(
        project_id=_SCOPE.project_id,
        project_version=_SCOPE.project_version,
        adapter_id="fixture",
        registration=RegisteredConfiguration(
            option=StrategyOption(
                strategy_id=name,
                version="v1",
                kind="standard" if variant == "baseline" else "prompt",
                configuration_sha256=configuration_digest(config, profile),
                task_families=frozenset({_TASK.task_family}),
                profile=profile,
                estimated_cost_usd=Decimal("0.01"),
                estimated_latency_ms=20,
            ),
            config=config,
            variant=variant,
        ),
    )


def _evidence(strategy: StrategyDefinition, artifact: Path) -> ExperimentRecord:
    content = b"Measured fixture custody artifact"
    artifact.write_bytes(content)
    return ExperimentRecord(
        experiment_id=f"evidence-{strategy.ref.strategy_id}",
        version=1,
        observed_on=_NOW.date(),
        hypothesis="A synthetic test of promotion contracts.",
        strategy_id=strategy.ref.strategy_id,
        strategy_version=strategy.ref.version,
        baseline_strategy_id="baseline",
        evaluation_protocol_id="fixture-protocol",
        evaluation_protocol_sha256=_TASK.evaluator_sha256,
        scope=EvidenceScope(
            scope=_TASK.scope,
            task_family=_TASK.task_family,
            dataset_id=_TASK.dataset_id,
            dataset_sha256=_TASK.dataset_sha256,
            dataset_revision=_TASK.dataset_revision,
            provider_id=_MODEL.provider_id,
            model_id=_MODEL.model_id,
            configuration_sha256=strategy.registration.option.configuration_sha256,
        ),
        metrics=ObservedMetrics(evaluated=10, passed=10, quality_lower_bound=0.95),
        outcome="PASS",
        source="empirical",
        strength="limited",
        owner_approval="approved",
        artifacts=(
            ArtifactReference(
                artifact_id="run",
                role="run",
                sha256=sha256(content).hexdigest(),
                availability="verified",
            ),
        ),
    )


def _review(record: ExperimentRecord, action_id: str) -> CandidateReview:
    assert record.scope.configuration_sha256 is not None
    return CandidateReview(
        approval_id=action_id,
        policy_version=_POLICY,
        scope=_TASK.scope,
        strategy_id=record.strategy_id,
        strategy_version=record.strategy_version,
        applicability=PromotionApplicability(
            task_family=_TASK.task_family,
            dataset_id=_TASK.dataset_id,
            dataset_sha256=_TASK.dataset_sha256,
            dataset_revision=_TASK.dataset_revision,
            model=_MODEL,
        ),
        configuration_sha256=record.scope.configuration_sha256,
        evaluator_sha256=_TASK.evaluator_sha256,
        evidence_experiment_id=record.experiment_id,
        evidence_version=record.version,
        evidence_sha256=record.digest,
        evidence_source="empirical",
        outcome="PASS",
        decision="approve",
    )


@dataclass
class _Fixture:
    registry: SQLiteRuntimeRegistry
    memory: SQLiteExperimentMemory
    records: dict[str, ExperimentRecord]
    artifacts: dict[str, Path]
    grants: set[OwnerPromotionGrant] = field(default_factory=set)
    unsafe: set[str] = field(default_factory=set)

    def service(
        self, *, restarted: bool = False, revoked: str | None = None
    ) -> PromotionService:
        paths = {
            (record.experiment_id, record.version): {"run": self.artifacts[name]}
            for name, record in self.records.items()
        }
        records = tuple(self.records.values())
        custody = EvidenceCustody(
            self.memory,
            receipts=tuple(
                Receipt(
                    ref=record_ref(record),
                    observed_at=_NOW,
                    available_at=_NOW,
                    checks=(IntegrityCheck(checked_at=_NOW, status="verified"),),
                )
                for record in records
            ),
            artifact_paths={
                record_ref(record): paths[(record.experiment_id, record.version)]
                for record in records
            },
            revocations=(
                Revocation(ref=record_ref(self.records[revoked]), effective_at=_NOW),
            )
            if revoked
            else (),
        )
        registry = (
            SQLiteRuntimeRegistry(self.registry.path) if restarted else self.registry
        )
        return PromotionService(
            registry,
            memory=self.memory,
            verifier=MemoryPromotionVerifier(self.memory, paths),
            verify_owner=self.grants.__contains__,
            verify_safety=lambda scope, review: (
                scope == _SCOPE and review.strategy_id not in self.unsafe
            ),
            policy_version=_POLICY,
            custody=custody,
            freshness=Freshness(observation_days=1, verification_days=1),
            now=lambda: _NOW,
        )

    def grant(
        self,
        review: CandidateReview,
        *,
        previous: str | None = None,
        restore_action_id: str | None = None,
        action_id: str | None = None,
    ) -> OwnerPromotionGrant:
        identity = action_id or review.approval_id
        assert identity is not None
        grant = OwnerPromotionGrant(
            action_id=identity,
            owner_id="test-owner",
            intent=PromotionIntent.for_review(
                _SCOPE,
                review,
                expected_active_action_id=previous,
                rollback_target_action_id=restore_action_id,
            ),
            expires_at=_NOW + timedelta(minutes=1),
        )
        self.grants.add(grant)
        return grant


@pytest.fixture
def fixture(tmp_path: Path) -> _Fixture:
    registry = SQLiteRuntimeRegistry(tmp_path / "runtime.sqlite", now=lambda: _NOW)
    memory = SQLiteExperimentMemory(tmp_path / "memory.sqlite")
    baseline = _strategy("baseline", "baseline")
    variants = tuple(_strategy(name, "prompt") for name in _VARIANTS)
    registry.register_project(
        ProjectDefinition(
            project_id=_SCOPE.project_id,
            version=_SCOPE.project_version,
            task_families=(_TASK.task_family,),
            adapter_ids=("fixture",),
            baseline=baseline.ref,
            allowed_strategies=(baseline.ref, *(row.ref for row in variants)),
            allowed_models=(_MODEL,),
            limits=ProjectLimits(
                max_requests=10, max_model_calls=10, max_cost_usd=Decimal(1)
            ),
        )
    )
    registry.register_task(
        TaskDefinition(
            scope=_SCOPE,
            decision=_TASK,
            input_contract_id="input-v1",
            output_contract_id="output-v1",
        )
    )
    registry.register_strategy(baseline)
    records: dict[str, ExperimentRecord] = {}
    artifacts: dict[str, Path] = {}
    for item in variants:
        registry.register_strategy(item)
        name = item.ref.strategy_id
        for prior, state in (
            ("draft", "experimental"),
            ("experimental", "evaluated"),
            ("evaluated", "eligible-for-review"),
        ):
            registry.transition_strategy(
                _SCOPE,
                item.ref,
                expected_state=prior,
                state=state,
                action_id=f"{name}-{state}",
                reason="fixture lifecycle",
            )
        path = tmp_path / f"{name}.json"
        record = _evidence(item, path)
        memory.insert(record)
        records[name] = record
        artifacts[name] = path
    return _Fixture(registry, memory, records, artifacts)


def test_promotion_and_rollback_are_durable_and_preserve_history(
    fixture: _Fixture,
) -> None:
    service = fixture.service()
    first, second, third = (
        _review(fixture.records[name], f"promote-{name}") for name in _VARIANTS
    )
    previous = None
    for review in (first, second, third):
        event = service.promote(
            _SCOPE, review, fixture.grant(review, previous=previous)
        )
        previous = event.action_id
    reopened = fixture.service(restarted=True)
    assert (active := reopened.resolve_active(_SCOPE)) is not None
    assert active.ref == StrategyRef(strategy_id="third", version="v1")

    restoring = fixture.grant(
        second,
        previous="promote-third",
        restore_action_id="promote-second",
        action_id="undo-third",
    )
    assert reopened.rollback(_SCOPE, restoring).strategy == StrategyRef(
        strategy_id="second", version="v1"
    )
    assert reopened.rollback(
        _SCOPE,
        fixture.grant(
            first,
            previous="undo-third",
            restore_action_id="promote-first",
            action_id="undo-second",
        ),
    ).strategy == StrategyRef(strategy_id="first", version="v1")
    assert [
        event.action_id for event in fixture.registry.deployment_history(_SCOPE)
    ] == [
        "promote-first",
        "promote-second",
        "promote-third",
        "undo-third",
        "undo-second",
    ]
    with pytest.raises(PromotionRefused, match="active deployment differs"):
        reopened.rollback(_SCOPE, restoring)


def test_grants_are_exact_and_must_be_authenticated(fixture: _Fixture) -> None:
    service = fixture.service()
    review = _review(fixture.records["first"], "promote-first")
    grant = fixture.grant(review)
    forged = grant.model_copy(update={"owner_id": "someone-else"})
    with pytest.raises(PromotionRefused, match="authenticated"):
        service.promote(_SCOPE, review, forged)
    with pytest.raises(PromotionRefused, match="scope"):
        service.promote(_SCOPE.model_copy(update={"task_version": 2}), review, grant)
    with pytest.raises(PromotionRefused, match="bind"):
        service.promote(_SCOPE, review.model_copy(update={"scope": "elsewhere"}), grant)
    with pytest.raises(PromotionRefused, match="expired"):
        service.promote(_SCOPE, review, grant.model_copy(update={"expires_at": _NOW}))
    assert service.resolve_active(_SCOPE) is None
    assert service.promote(_SCOPE, review, grant).action_id == "promote-first"


def test_rollback_rechecks_artifacts_and_runtime_rechecks_evidence(
    fixture: _Fixture,
) -> None:
    service = fixture.service()
    first = _review(fixture.records["first"], "promote-first")
    second = _review(fixture.records["second"], "promote-second")
    service.promote(_SCOPE, first, fixture.grant(first))
    service.promote(_SCOPE, second, fixture.grant(second, previous="promote-first"))
    restoring = fixture.grant(
        first,
        previous="promote-second",
        restore_action_id="promote-first",
        action_id="undo-second",
    )
    artifact = fixture.artifacts["first"]
    original = artifact.read_bytes()
    artifact.write_bytes(b"Unverified fixture replacement")
    with pytest.raises(PromotionRefused, match="evidence"):
        service.rollback(_SCOPE, restoring)
    assert len(fixture.registry.deployment_history(_SCOPE)) == 2
    artifact.write_bytes(original)
    with pytest.raises(PromotionRefused, match="evidence"):
        fixture.service(revoked="first").rollback(_SCOPE, restoring)
    assert service.rollback(_SCOPE, restoring).action_id == "undo-second"
    assert fixture.service(revoked="first").resolve_active(_SCOPE) is None


def test_synthetic_reviews_and_unsatisfied_safety_gates_never_activate(
    fixture: _Fixture,
) -> None:
    service = fixture.service()
    review = _review(fixture.records["first"], "promote-first")
    simulated = review.model_copy(update={"evidence_source": "synthetic"})
    with pytest.raises(PromotionRefused, match="empirical"):
        service.promote(_SCOPE, simulated, fixture.grant(simulated))
    fixture.unsafe.add("first")
    with pytest.raises(PromotionRefused, match="safety"):
        service.promote(_SCOPE, review, fixture.grant(review))
    assert (
        fixture.registry.strategy_state(
            _SCOPE, StrategyRef(strategy_id="first", version="v1")
        )
        == "eligible-for-review"
    )
    assert service.resolve_active(_SCOPE) is None


def test_failed_activation_write_rolls_back_state_and_grant(
    fixture: _Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = fixture.service()
    review = _review(fixture.records["first"], "promote-first")
    grant = fixture.grant(review)

    def fail_write(*args: object, **kwargs: object) -> None:
        raise OSError("simulated deployment write failure")

    with monkeypatch.context() as patch:
        patch.setattr(fixture.registry, "set_active_strategy", fail_write)
        with pytest.raises(OSError, match="write failure"):
            service.promote(_SCOPE, review, grant)
    assert fixture.registry.strategy_state(_SCOPE, grant.intent.strategy) == (
        "eligible-for-review"
    )
    assert service.promote(_SCOPE, review, grant).action_id == "promote-first"


def test_quality_below_task_floor_refuses_promotion(fixture: _Fixture) -> None:
    original = fixture.records["first"]
    weak = ExperimentRecord.model_validate(
        {
            **original.model_dump(),
            "version": 2,
            "metrics": {"evaluated": 10, "passed": 8, "quality_lower_bound": 0.7},
        }
    )
    fixture.memory.insert(weak)
    fixture.records["first"] = weak
    service = fixture.service()
    review = _review(weak, "promote-first")
    with pytest.raises(PromotionRefused, match="quality floor"):
        service.promote(_SCOPE, review, fixture.grant(review))
    assert service.resolve_active(_SCOPE) is None


def test_revoked_strategy_cannot_be_restored(fixture: _Fixture) -> None:
    service = fixture.service()
    first = _review(fixture.records["first"], "promote-first")
    second = _review(fixture.records["second"], "promote-second")
    first_grant = fixture.grant(first)
    service.promote(_SCOPE, first, first_grant)
    service.promote(_SCOPE, second, fixture.grant(second, previous="promote-first"))
    fixture.registry.transition_strategy(
        _SCOPE,
        first_grant.intent.strategy,
        expected_state="approved",
        state="revoked",
        action_id="revoke-first",
        reason="fixture revocation",
    )
    rollback = fixture.grant(
        first,
        previous="promote-second",
        restore_action_id="promote-first",
        action_id="undo-second",
    )
    with pytest.raises(PromotionRefused, match="no longer approved"):
        service.rollback(_SCOPE, rollback)
    assert (active := service.resolve_active(_SCOPE)) is not None
    assert active.ref.strategy_id == "second"

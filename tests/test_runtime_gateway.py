from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec
from agent_optimizer_lab.contracts import ExecutionResult, JsonValue, MetricResult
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
from agent_optimizer_lab.optimization.candidates import RegisteredConfiguration
from agent_optimizer_lab.promotion import MemoryPromotionVerifier
from agent_optimizer_lab.research.lifecycle import Freshness, IntegrityCheck, Receipt
from agent_optimizer_lab.research.retrieval import EvidenceCustody, record_ref
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.runtime.gateway import RuntimeGateway, RuntimeRequest
from agent_optimizer_lab.runtime.ledger import (
    Revalidate,
    RuntimeAttempt,
    RuntimeAuthorization,
    RuntimeBinding,
    RuntimeIntent,
    RuntimeLedgerError,
    SQLiteExecutionLedger,
)
from agent_optimizer_lab.runtime.promotion import (
    OwnerPromotionGrant,
    PromotionIntent,
    PromotionService,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    ProjectLimits,
    SQLiteRuntimeRegistry,
    StrategyDefinition,
    StrategyRef,
    StrategyState,
    TaskDefinition,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
OUTPUT_MARKER = "fixture-response-private-value"
INPUT_MARKER = "fixture-request-private-value"
ESTIMATE = Decimal("0.05")
ACCOUNTED_COST = Decimal("0.01")
_CANDIDATE = StrategyRef(strategy_id="echo-candidate", version="v1")


class _Adapter:
    def __init__(
        self,
        *,
        output: JsonValue = OUTPUT_MARKER,
        cost: Decimal | None = ACCOUNTED_COST,
    ) -> None:
        self.output = output
        self.cost = cost
        self.calls: list[tuple[str, JsonValue, float]] = []

    def execute(
        self, *, case_id: str, input_data: JsonValue, timeout_seconds: float
    ) -> ExecutionResult:
        self.calls.append((case_id, input_data, timeout_seconds))
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output=self.output,
            metrics=MetricResult(
                input_tokens=2,
                output_tokens=1,
                tool_calls=0,
                model_calls=1,
                latency_ms=1,
                cost_usd=self.cost,
            ),
        )


def _valid_input(value: JsonValue) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"message"}
        and isinstance(value["message"], str)
    )


def _valid_output(value: JsonValue) -> bool:
    return isinstance(value, str) and bool(value)


def _now() -> datetime:
    return NOW


@dataclass
class _Fixture:
    database: Path
    scope: DeploymentScope
    grant: RuntimeAuthorization
    adapter: _Adapter
    registry: SQLiteRuntimeRegistry
    ledger: SQLiteExecutionLedger
    factory_calls: list[str] = field(default_factory=list)

    def _factory(self, intent: RuntimeIntent) -> _Adapter:
        persisted = self.ledger.get(intent.project_id, intent.request_id)
        assert persisted is not None
        assert persisted.intent == intent
        assert persisted.state == "admitted"
        self.factory_calls.append(intent.request_id)
        return self.adapter

    def gateway(
        self, *, reopen: bool = False, promotion: PromotionService | None = None
    ) -> RuntimeGateway:
        return RuntimeGateway(
            registry=SQLiteRuntimeRegistry(self.database, now=_now)
            if reopen
            else self.registry,
            ledger=SQLiteExecutionLedger(self.database, now=_now)
            if reopen
            else self.ledger,
            memory=SQLiteExperimentMemory(self.database),
            adapters={"echo-fixture": self._factory},
            contracts={"input-v1": _valid_input, "output-v1": _valid_output},
            promotion=promotion,
            now=_now,
        )

    def request(self, request_id: str, *, payload: JsonValue = None) -> RuntimeRequest:
        return RuntimeRequest(
            scope=self.scope,
            request_id=request_id,
            input={"message": INPUT_MARKER} if payload is None else payload,
            deadline=NOW + timedelta(seconds=5),
        )


def _fixture(
    tmp_path: Path,
    *,
    project_id: str = "example-project",
    max_cost: Decimal = Decimal("0.10"),
    adapter: _Adapter | None = None,
    candidate: bool = False,
    min_quality: float | None = None,
) -> _Fixture:
    database = tmp_path / "runtime.sqlite3"
    registry = SQLiteRuntimeRegistry(database, now=_now)
    ledger = SQLiteExecutionLedger(database, now=_now)
    scope = DeploymentScope(
        project_id=project_id,
        project_version=1,
        task_id="echo-task",
        task_version=1,
    )
    strategy_ref = StrategyRef(strategy_id="echo-standard", version="v1")
    model = ModelAccess(provider_id="offline-fixture", model_id="echo-model")
    config = CompositionConfig(
        composition_id="echo-standard",
        stages=(StageSpec(stage_id="execute", kind="execute"),),
    )
    profile = ModelProfile.model_validate(
        {
            **model.model_dump(),
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "max_context_tokens": 128,
                "tool_calling": False,
                "reasoning": False,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "1",
                "cached_input_per_million": "1",
                "cache_write_per_million": "1",
                "output_per_million": "1",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )
    option = StrategyOption(
        strategy_id=strategy_ref.strategy_id,
        version=strategy_ref.version,
        kind="standard",
        configuration_sha256=configuration_digest(config, profile),
        task_families=frozenset({"echo"}),
        profile=profile,
        estimated_cost_usd=ESTIMATE,
        estimated_latency_ms=1,
    )
    registry.register_project(
        ProjectDefinition(
            project_id=project_id,
            version=scope.project_version,
            task_families=("echo",),
            adapter_ids=("echo-fixture",),
            baseline=strategy_ref,
            allowed_strategies=(strategy_ref, _CANDIDATE)
            if candidate
            else (strategy_ref,),
            allowed_models=(model,),
            limits=ProjectLimits(
                max_requests=2, max_model_calls=2, max_cost_usd=max_cost
            ),
        )
    )
    registry.register_task(
        TaskDefinition(
            scope=scope,
            input_contract_id="input-v1",
            output_contract_id="output-v1",
            decision=DecisionTask(
                task_family="echo",
                scope="production",
                dataset_id="echo-workload",
                dataset_sha256="0" * 64,
                evaluator_sha256="1" * 64,
                min_quality=min_quality,
            ),
        )
    )
    registry.register_strategy(
        StrategyDefinition(
            project_id=project_id,
            project_version=scope.project_version,
            adapter_id="echo-fixture",
            registration=RegisteredConfiguration(option=option, config=config),
        )
    )
    bindings = [
        RuntimeBinding(
            task_id=scope.task_id,
            task_version=scope.task_version,
            strategy_id=strategy_ref.strategy_id,
            strategy_version=strategy_ref.version,
            configuration_sha256=option.configuration_sha256,
            model=model,
        )
    ]
    if candidate:
        candidate_config = CompositionConfig(
            composition_id="echo-compact",
            stages=(StageSpec(stage_id="compact-execute", kind="execute"),),
        )
        candidate_option = StrategyOption.model_validate(
            {
                **option.model_dump(),
                "strategy_id": _CANDIDATE.strategy_id,
                "configuration_sha256": configuration_digest(candidate_config, profile),
                "kind": "prompt",
                "estimated_cost_usd": Decimal("0.02"),
            }
        )
        registry.register_strategy(
            StrategyDefinition(
                project_id=project_id,
                project_version=scope.project_version,
                adapter_id="echo-fixture",
                registration=RegisteredConfiguration(
                    option=candidate_option, config=candidate_config, variant="prompt"
                ),
            )
        )
        choices: tuple[tuple[StrategyState, StrategyState], ...] = (
            ("draft", "experimental"),
            ("experimental", "evaluated"),
            ("evaluated", "eligible-for-review"),
        )
        for prior, state in choices:
            registry.transition_strategy(
                scope,
                _CANDIDATE,
                expected_state=prior,
                state=state,
                action_id=f"candidate-{state}",
                reason="test lifecycle",
            )
        bindings.append(
            RuntimeBinding(
                task_id=scope.task_id,
                task_version=scope.task_version,
                strategy_id=_CANDIDATE.strategy_id,
                strategy_version=_CANDIDATE.version,
                configuration_sha256=candidate_option.configuration_sha256,
                model=model,
            )
        )
    grant = RuntimeAuthorization(
        authorization_id=f"{project_id}-owner-grant",
        project_id=project_id,
        project_version=scope.project_version,
        bindings=tuple(bindings),
        expires_at=NOW + timedelta(minutes=1),
        max_requests=2,
        max_model_calls=2,
        max_tool_calls=0,
        max_cost_usd=max_cost,
    )
    ledger.register_authorization(grant)
    return _Fixture(database, scope, grant, adapter or _Adapter(), registry, ledger)


def _evidence_record(
    fixture: _Fixture, binding: RuntimeBinding, artifact_sha256: str
) -> ExperimentRecord:
    definition = fixture.registry.get_task(fixture.scope)
    assert definition is not None
    decision = definition.decision
    return ExperimentRecord(
        experiment_id=f"run-{binding.strategy_id}",
        version=1,
        observed_on=NOW.date(),
        hypothesis="Test the runtime's verification of a scoped evidence record.",
        strategy_id=binding.strategy_id,
        strategy_version=binding.strategy_version,
        baseline_strategy_id=fixture.grant.bindings[0].strategy_id,
        evaluation_protocol_id="echo-fixture-evaluation",
        evaluation_protocol_sha256=decision.evaluator_sha256,
        scope=EvidenceScope(
            task_family=decision.task_family,
            scope=decision.scope,
            dataset_id=decision.dataset_id,
            dataset_sha256=decision.dataset_sha256,
            dataset_revision=decision.dataset_revision,
            provider_id=binding.model.provider_id,
            model_id=binding.model.model_id,
            configuration_sha256=binding.configuration_sha256,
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
                sha256=artifact_sha256,
                availability="verified",
            ),
        ),
    )


def test_unverified_baseline_metadata_cannot_satisfy_quality_floor(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path, min_quality=0.9)
    SQLiteExperimentMemory(fixture.database).insert(
        _evidence_record(fixture, fixture.grant.bindings[0], "a" * 64)
    )

    result = fixture.gateway().execute(
        fixture.request("baseline-quality"),
        authorization_id=fixture.grant.authorization_id,
    )

    assert result.status == "abstained"
    assert result.decision.evidence_refs == ()
    assert "insufficient-evidence" in result.decision.reasons
    assert fixture.factory_calls == []


def test_verified_approved_execution_and_revocation_fallback(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, candidate=True)
    binding = fixture.grant.bindings[1]
    memory = SQLiteExperimentMemory(fixture.database)
    artifact = tmp_path / "verified-run.json"
    content = b'{"fixture":"evaluation receipt"}'
    artifact.write_bytes(content)
    record = _evidence_record(fixture, binding, sha256(content).hexdigest())
    memory.insert(record)
    memory.insert(record.model_copy(update={"version": 2, "outcome": "FAIL"}))
    ref = record_ref(record)
    paths = {"run": artifact}
    custody = EvidenceCustody(
        memory,
        receipts=(
            Receipt(
                ref=ref,
                observed_at=NOW,
                available_at=NOW,
                checks=(IntegrityCheck(checked_at=NOW, status="verified"),),
            ),
        ),
        artifact_paths={ref: paths},
    )
    scope = record.scope
    assert scope.dataset_sha256 is not None
    assert record.evaluation_protocol_sha256 is not None
    review = CandidateReview(
        approval_id="owner-echo-activation",
        policy_version="fixture-promotion",
        scope=scope.scope,
        strategy_id=record.strategy_id,
        strategy_version=record.strategy_version,
        applicability=PromotionApplicability(
            task_family=scope.task_family,
            dataset_id=scope.dataset_id,
            dataset_sha256=scope.dataset_sha256,
            dataset_revision=scope.dataset_revision,
            model=binding.model,
        ),
        configuration_sha256=binding.configuration_sha256,
        evaluator_sha256=record.evaluation_protocol_sha256,
        evidence_experiment_id=ref.experiment_id,
        evidence_version=ref.version,
        evidence_sha256=ref.record_sha256,
        evidence_source="empirical",
        outcome="PASS",
        decision="approve",
    )
    owner_grant = OwnerPromotionGrant(
        action_id="owner-echo-activation",
        owner_id="fixture-owner",
        intent=PromotionIntent.for_review(
            fixture.scope, review, expected_active_action_id=None
        ),
        expires_at=NOW + timedelta(minutes=1),
    )
    promotion = PromotionService(
        fixture.registry,
        memory=memory,
        verifier=MemoryPromotionVerifier(
            memory, {(ref.experiment_id, ref.version): paths}
        ),
        verify_owner=lambda grant: grant == owner_grant,
        verify_safety=lambda current_scope, current_review: (
            current_scope == fixture.scope and current_review == review
        ),
        policy_version="fixture-promotion",
        custody=custody,
        freshness=Freshness(observation_days=7, verification_days=7),
        now=_now,
    )
    gateway = fixture.gateway(promotion=promotion)
    baseline_request = fixture.request("reviewed-baseline")
    baseline = gateway.review(
        baseline_request, authorization_id=fixture.grant.authorization_id
    )
    assert baseline.decision.action == "execute-baseline"
    assert baseline.reviewed_decision_sha256 is not None
    promotion.promote(fixture.scope, review, owner_grant)
    changed = gateway.execute(
        baseline_request,
        authorization_id=fixture.grant.authorization_id,
        reviewed_decision_sha256=baseline.reviewed_decision_sha256,
    )
    assert changed.error_code == "reviewed-decision-changed"
    assert fixture.ledger.get(fixture.scope.project_id, "reviewed-baseline") is None
    assert not fixture.factory_calls
    assert not fixture.adapter.calls

    result = gateway.execute(
        fixture.request("approved"), authorization_id=fixture.grant.authorization_id
    )

    assert result.status == "executed" and result.decision.action == "execute-approved"
    assert result.decision.evidence_refs == ((record.experiment_id, record.version),)
    assert (
        result.attempt is not None
        and result.attempt.intent.strategy_id == _CANDIDATE.strategy_id
    )

    reviewed_request = fixture.request("reviewed")
    reviewed = gateway.review(
        reviewed_request, authorization_id=fixture.grant.authorization_id
    )
    assert reviewed.decision.strategy == _CANDIDATE
    assert reviewed.reviewed_decision_sha256 is not None
    fixture.registry.transition_strategy(
        fixture.scope,
        _CANDIDATE,
        expected_state="active",
        state="revoked",
        action_id="owner-echo-revocation",
        reason="test authorization revocation",
    )
    refused = gateway.execute(
        reviewed_request,
        authorization_id=fixture.grant.authorization_id,
        reviewed_decision_sha256=reviewed.reviewed_decision_sha256,
    )
    assert (refused.status, refused.error_code) == (
        "refused",
        "reviewed-decision-changed",
    )
    assert fixture.ledger.get(fixture.scope.project_id, "reviewed") is None
    assert fixture.factory_calls == ["approved"]
    assert len(fixture.adapter.calls) == 1

    fallback = gateway.execute(
        fixture.request("fallback"), authorization_id=fixture.grant.authorization_id
    )
    assert (
        fallback.status == "executed" and fallback.decision.action == "execute-baseline"
    )
    assert fallback.decision.evidence_refs == ()
    assert fixture.factory_calls == ["approved", "fallback"]


def test_review_binds_input_identity_and_reservation_and_replays(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    gateway = fixture.gateway()
    grant = fixture.grant.authorization_id
    request = fixture.request("reviewed-request")
    review = gateway.review(request, authorization_id=grant)
    assert (review.reservation_usd, review.model_calls, review.tool_calls) == (
        ESTIMATE,
        1,
        0,
    )
    digest = review.reviewed_decision_sha256
    assert digest is not None
    for changed in (
        fixture.request(request.request_id, payload={"message": "different"}),
        fixture.request("different-id"),
        request.model_copy(
            update={"deadline": request.deadline + timedelta(seconds=1)}
        ),
    ):
        refusal = gateway.execute(
            changed,
            authorization_id=grant,
            reviewed_decision_sha256=digest,
        )
        assert refusal.error_code == "reviewed-decision-changed"
    assert not fixture.factory_calls
    assert not fixture.adapter.calls
    result = gateway.execute(
        request, authorization_id=grant, reviewed_decision_sha256=digest
    )
    assert result.status == "executed"
    replay = fixture.gateway(reopen=True).execute(
        request,
        authorization_id=grant,
        reviewed_decision_sha256=digest,
    )
    assert replay.status == "replayed" and replay.attempt == result.attempt
    assert fixture.factory_calls == [request.request_id]


def test_gateway_requires_shared_registry_and_ledger_database(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    with pytest.raises(ValueError, match="share one database"):
        RuntimeGateway(
            registry=fixture.registry,
            ledger=SQLiteExecutionLedger(tmp_path / "alternate.sqlite"),
            memory=SQLiteExperimentMemory(fixture.database),
            adapters={},
            contracts={},
        )


def test_one_owner_policy_admits_multiple_requests_and_replays_after_restart(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    gateway = fixture.gateway()
    first = fixture.request("first")
    second = fixture.request("second")

    decision = gateway.preview(first, authorization_id=fixture.grant.authorization_id)
    assert decision.action == "execute-baseline"
    assert fixture.factory_calls == []
    assert fixture.ledger.get(fixture.scope.project_id, first.request_id) is None

    for request in (first, second):
        result = gateway.execute(
            request, authorization_id=fixture.grant.authorization_id
        )
        assert result.status == "executed"
        assert result.decision.action == "execute-baseline"
        assert result.output == OUTPUT_MARKER
        assert result.attempt is not None and result.attempt.state == "settled"
        assert result.attempt.observation is not None
        assert result.attempt.observation.output_valid is True

    assert fixture.factory_calls == ["first", "second"]
    assert [(case_id, payload) for case_id, payload, _ in fixture.adapter.calls] == [
        ("first", {"message": INPUT_MARKER}),
        ("second", {"message": INPUT_MARKER}),
    ]
    assert all(0 < timeout <= 10 for _, _, timeout in fixture.adapter.calls)
    usage = fixture.ledger.authorization_usage(fixture.grant.authorization_id)
    assert usage is not None and usage.requests_used == 2
    assert usage.cost_usd == 2 * ACCOUNTED_COST

    restarted = fixture.gateway(reopen=True)
    replayed = restarted.execute(first, authorization_id=fixture.grant.authorization_id)
    assert replayed.status == "replayed" and replayed.output is None
    changed = fixture.request("first", payload={"message": "changed"})
    assert (
        restarted.execute(
            changed, authorization_id=fixture.grant.authorization_id
        ).status
        == "refused"
    )
    exhausted = restarted.execute(
        fixture.request("third"), authorization_id=fixture.grant.authorization_id
    )
    assert exhausted.status == "refused" and exhausted.attempt is None
    assert fixture.factory_calls == ["first", "second"]
    assert fixture.ledger.authorization_usage(fixture.grant.authorization_id) == usage
    audit = [
        row.event
        for row in fixture.ledger.audit(fixture.scope.project_id, request_id="first")
    ]
    assert audit == [
        "admitted",
        "potentially-dispatched",
        "response-observed",
        "observation-stored",
        "settled",
    ]
    persisted = fixture.database.read_bytes()
    assert OUTPUT_MARKER.encode() not in persisted
    assert INPUT_MARKER.encode() not in persisted


def test_concurrent_gateways_cannot_spend_the_same_grant_twice(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, max_cost=ESTIMATE)
    start = Barrier(2)
    first = fixture.gateway()
    second = fixture.gateway(reopen=True)

    def run(gateway: RuntimeGateway, name: str) -> str:
        start.wait(timeout=5)
        return gateway.execute(
            fixture.request(name), authorization_id=fixture.grant.authorization_id
        ).status

    with ThreadPoolExecutor(max_workers=2) as executor:
        active = [
            executor.submit(run, first, "parallel-first"),
            executor.submit(run, second, "parallel-second"),
        ]
        assert sorted(job.result(timeout=10) for job in active) == [
            "executed",
            "refused",
        ]

    assert len(fixture.factory_calls) == len(fixture.adapter.calls) == 1
    usage = fixture.ledger.authorization_usage(fixture.grant.authorization_id)
    assert usage is not None and usage.requests_used == 1
    assert usage.cost_usd == ACCOUNTED_COST


def test_authorization_does_not_grant_another_registered_project(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    other = _fixture(tmp_path, project_id="other-project")
    gateway = fixture.gateway()
    request = other.request("same-request")

    decision = gateway.preview(request, authorization_id=fixture.grant.authorization_id)
    assert decision.action == "abstain"
    denied = gateway.execute(request, authorization_id=fixture.grant.authorization_id)
    assert denied.status == "refused" and denied.attempt is None
    assert fixture.factory_calls == []
    assert fixture.ledger.get(other.scope.project_id, request.request_id) is None
    granted = gateway.execute(request, authorization_id=other.grant.authorization_id)
    assert granted.status == "executed"
    own = gateway.execute(
        fixture.request(request.request_id),
        authorization_id=fixture.grant.authorization_id,
    )
    assert own.status == "executed"
    assert fixture.ledger.get(other.scope.project_id, request.request_id) is not None
    assert fixture.ledger.get(fixture.scope.project_id, request.request_id) is not None


def test_input_contract_rejects_before_claim_and_invalid_output_settles_usage(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path, adapter=_Adapter(output={"invalid": OUTPUT_MARKER}))
    gateway = fixture.gateway()
    denied = gateway.execute(
        fixture.request("bad-input", payload={"message": 1}),
        authorization_id=fixture.grant.authorization_id,
    )
    assert denied.status == "refused" and denied.attempt is None
    assert fixture.factory_calls == []
    assert fixture.ledger.get(fixture.scope.project_id, "bad-input") is None
    invalid = gateway.execute(
        fixture.request("bad-output"), authorization_id=fixture.grant.authorization_id
    )
    assert invalid.status == "failed" and invalid.output is None
    assert invalid.attempt is not None and invalid.attempt.state == "settled"
    assert invalid.attempt.observation is not None
    assert invalid.attempt.observation.output_valid is False
    usage = fixture.ledger.authorization_usage(fixture.grant.authorization_id)
    assert usage is not None and usage.cost_usd == ACCOUNTED_COST
    assert fixture.factory_calls == ["bad-output"]
    assert OUTPUT_MARKER.encode() not in fixture.database.read_bytes()


def test_unknown_usage_keeps_reservation_and_never_retries(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, max_cost=ESTIMATE, adapter=_Adapter(cost=None))
    gateway = fixture.gateway()
    request = fixture.request("unknown-usage")

    result = gateway.execute(request, authorization_id=fixture.grant.authorization_id)

    assert result.status == "executed" and result.output == OUTPUT_MARKER
    assert result.attempt is not None and result.attempt.observation is not None
    assert result.attempt.observation.metrics.cost_usd is None
    usage = fixture.ledger.authorization_usage(fixture.grant.authorization_id)
    assert usage is not None and usage.cost_usd == ESTIMATE
    restarted = fixture.gateway(reopen=True)
    replay = restarted.execute(request, authorization_id=fixture.grant.authorization_id)
    assert replay.status == "replayed" and replay.output is None
    denied = restarted.execute(
        fixture.request("exhausted"), authorization_id=fixture.grant.authorization_id
    )
    assert denied.status == "refused"
    assert fixture.factory_calls == [request.request_id]


def test_settlement_failure_exposes_no_output_and_survives_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)

    def unavailable(project_id: str, request_id: str) -> None:
        raise RuntimeLedgerError("ledger-unavailable")

    monkeypatch.setattr(fixture.ledger, "settle", unavailable)
    request = fixture.request("settlement-failed")
    result = fixture.gateway().execute(
        request, authorization_id=fixture.grant.authorization_id
    )
    assert result.status == "uncertain" and result.output is None
    persisted = fixture.ledger.get(fixture.scope.project_id, request.request_id)
    assert persisted is not None and persisted.observation is not None

    replayed = fixture.gateway(reopen=True).execute(
        request, authorization_id=fixture.grant.authorization_id
    )
    assert replayed.status == "replayed"
    assert replayed.output is None
    assert fixture.factory_calls == [request.request_id]


def test_deadline_is_rechecked_after_admission_before_adapter_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    current = NOW
    fixture.ledger = SQLiteExecutionLedger(fixture.database, now=lambda: current)
    check_ready = fixture.ledger.check_ready

    def expire(
        project_id: str, request_id: str, *, validate: Revalidate | None = None
    ) -> RuntimeAttempt:
        nonlocal current
        current = NOW + timedelta(seconds=6)
        return check_ready(project_id, request_id, validate=validate)

    monkeypatch.setattr(fixture.ledger, "check_ready", expire)
    result = fixture.gateway().execute(
        fixture.request("late"), authorization_id=fixture.grant.authorization_id
    )

    assert result.status == "refused"
    assert result.error_code == "execution-deadline-expired"
    assert result.attempt is not None and result.attempt.state == "cancelled"
    assert fixture.factory_calls == []
    usage = fixture.ledger.authorization_usage(fixture.grant.authorization_id)
    assert usage is not None and usage.requests_used == 1 and usage.cost_usd == 0


def test_unrecognized_model_binding_cannot_select_or_construct_backend(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    binding = fixture.grant.bindings[0].model_copy(
        update={"model": ModelAccess(provider_id="offline-fixture", model_id="unknown")}
    )
    grant = fixture.grant.model_copy(
        update={"authorization_id": "unknown-model-grant", "bindings": (binding,)}
    )
    fixture.ledger.register_authorization(grant)
    request = fixture.request("unknown-model")

    result = fixture.gateway().execute(request, authorization_id=grant.authorization_id)

    assert result.status == "abstained" and result.decision.action == "abstain"
    assert result.attempt is None and fixture.factory_calls == []


def test_revoked_baseline_causes_abstention_before_factory(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    binding = fixture.grant.bindings[0]
    ref = StrategyRef(strategy_id=binding.strategy_id, version=binding.strategy_version)
    previous = fixture.registry.strategy_state(fixture.scope, ref)
    fixture.registry.transition_strategy(
        fixture.scope,
        ref,
        expected_state=previous,
        state="revoked",
        action_id="revoke-baseline",
        reason="owner-revocation",
    )

    result = fixture.gateway().execute(
        fixture.request("disabled"), authorization_id=fixture.grant.authorization_id
    )

    assert result.status == "abstained" and result.decision.action == "abstain"
    assert result.attempt is None and fixture.factory_calls == []

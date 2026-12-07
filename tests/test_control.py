"""Adversarial offline checks at the protected execution boundary."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Event

import pytest

from agent_optimizer_lab.contracts import ExecutionResult, JsonValue, MetricResult
from agent_optimizer_lab.control import (
    CandidateReview,
    ControlPolicy,
    ControlRefusal,
    ExecutionApproval,
    ExecutionIntent,
    ModelAccess,
    PromotionApplicability,
    ProtectedControlPlane,
    input_digest,
)
from agent_optimizer_lab.memory import (
    ArtifactReference,
    ExperimentRecord,
    SQLiteExperimentMemory,
)
from agent_optimizer_lab.promotion import MemoryPromotionVerifier

_NOW = datetime(2026, 11, 28, tzinfo=UTC)
_MODEL = ModelAccess(provider_id="offline", model_id="fake")
_INPUT = {"question": "safe"}


class _Backend:
    def __init__(
        self,
        *,
        cost: str | None = "0.1",
        block: bool = False,
        metrics: MetricResult | None = None,
    ) -> None:
        self.metrics = (
            metrics
            if metrics is not None
            else MetricResult(model_calls=1, cost_usd=cost)
        )
        self.calls: list[float] = []
        self.entered = Event()
        self.release = Event()
        if not block:
            self.release.set()

    def execute(
        self, *, case_id: str, input_data: JsonValue, timeout_seconds: float
    ) -> ExecutionResult:
        assert input_data == _INPUT
        self.calls.append(timeout_seconds)
        self.entered.set()
        assert self.release.wait(5)
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output={"answer": "A"},
            metrics=MetricResult(),
        ).model_copy(update={"metrics": self.metrics})


def _policy() -> ControlPolicy:
    return ControlPolicy(
        version="v1",
        scopes=frozenset({"offline"}),
        strategy_ids=frozenset({"baseline", "optimized"}),
        allowed_models=(_MODEL,),
        evaluator_sha256="a" * 64,
        max_cost_usd=Decimal(1),
        max_requests=2,
        max_iterations=1,
        deadline=_NOW + timedelta(seconds=60),
        call_timeout_seconds=10,
    )


def _intent() -> ExecutionIntent:
    return ExecutionIntent(
        experiment_id="exp",
        scope="offline",
        strategy_id="baseline",
        case_id="case",
        model=_MODEL,
        iteration=1,
        input_sha256=input_digest(_INPUT),
        dataset_sha256="b" * 64,
        configuration_sha256="c" * 64,
        evaluator_sha256="a" * 64,
        reservation_usd=Decimal("0.6"),
    )


def _approval(intent: ExecutionIntent, approval_id: str = "first") -> ExecutionApproval:
    return ExecutionApproval(
        approval_id=approval_id,
        policy_version="v1",
        intent_sha256=intent.digest,
        expires_at=_NOW + timedelta(seconds=30),
    )


def test_intent_governs_scope_identity_criteria_and_payload() -> None:
    backend = _Backend()
    plane = ProtectedControlPlane(
        _policy(), {("offline", "fake", "c" * 64): backend}, now=lambda: _NOW
    )
    intent = _intent()
    with pytest.raises(ControlRefusal, match="missing execution approval"):
        plane.authorize(intent, None)
    for field, value, reason in (
        ("strategy_id", "unapproved", "strategy is not allowed"),
        ("scope", "live", "scope is not allowed"),
        ("evaluator_sha256", "f" * 64, "protocol"),
        (
            "model",
            ModelAccess(provider_id="other", model_id="fake"),
            "provider and model",
        ),
        ("iteration", 2, "iteration limit"),
    ):
        changed = intent.model_copy(update={field: value})
        with pytest.raises(ControlRefusal, match=reason):
            plane.authorize(changed, _approval(changed))
    missing = intent.model_copy(update={"dataset_sha256": ""})
    with pytest.raises(ControlRefusal, match="invalid authorization contract"):
        plane.authorize(missing, _approval(intent))
    wrong_hash = intent.model_copy(update={"configuration_sha256": "f" * 64})
    with pytest.raises(ControlRefusal, match="approval does not match"):
        plane.authorize(wrong_hash, _approval(intent))

    adapter = plane.authorize(intent, _approval(intent))
    assert not hasattr(adapter, "authorize")
    assert not hasattr(adapter, "review_candidate")
    with pytest.raises(ControlRefusal, match="differs from the approved intent"):
        adapter.execute(case_id="case", input_data={"question": "changed"})
    assert backend.calls == []
    assert adapter.execute(case_id="case", input_data=_INPUT).status == "success"
    with pytest.raises(ControlRefusal, match="consumed authorization"):
        adapter.execute(case_id="case", input_data=_INPUT)
    with pytest.raises(ControlRefusal, match="approval does not match"):
        plane.authorize(intent, _approval(intent))
    assert backend.calls == [10.0]


def test_budget_is_atomic_with_concurrent_dispatch_and_unknown_cost() -> None:
    backend = _Backend(cost=None, block=True)
    plane = ProtectedControlPlane(
        _policy(), {("offline", "fake", "c" * 64): backend}, now=lambda: _NOW
    )
    intent = _intent()
    first = plane.authorize(intent, _approval(intent))
    second = plane.authorize(intent, _approval(intent, "second"))
    with ThreadPoolExecutor(max_workers=2) as executor:
        task = executor.submit(first.execute, case_id="case", input_data=_INPUT)
        try:
            assert backend.entered.wait(5)
            with pytest.raises(ControlRefusal, match="budget exhausted"):
                second.execute(case_id="case", input_data=_INPUT)
        finally:
            backend.release.set()
        assert task.result(timeout=5).status == "success"
    with pytest.raises(ControlRefusal, match="budget exhausted"):
        second.execute(case_id="case", input_data=_INPUT)
    assert [event.event for event in plane.audit_events()] == [
        "approved",
        "approved",
        "reserved",
        "refused",
        "settled",
        "refused",
    ]
    assert plane.audit_events()[-1].accounted_usd == Decimal("0.6")


def test_reported_cost_is_settled_and_request_count_is_not_refunded() -> None:
    backend = _Backend()
    plane = ProtectedControlPlane(
        _policy(), {("offline", "fake", "c" * 64): backend}, now=lambda: _NOW
    )
    intent = _intent()
    for number in range(2):
        permit = plane.authorize(intent, _approval(intent, str(number)))
        assert permit.execute(case_id="case", input_data=_INPUT).status == "success"
    third = plane.authorize(intent, _approval(intent, "third"))
    with pytest.raises(ControlRefusal, match="request limit"):
        third.execute(case_id="case", input_data=_INPUT)
    assert plane.audit_events()[-1].accounted_usd == Decimal("0.2")


def test_elapsed_timeout_retains_usage_and_expired_authorization_cannot_start() -> None:
    backend = _Backend()
    now = _NOW
    ticks = iter((0.0, 11.0))
    plane = ProtectedControlPlane(
        _policy(),
        {("offline", "fake", "c" * 64): backend},
        now=lambda: now,
        clock=lambda: next(ticks),
    )
    intent = _intent()
    earlier = plane.authorize(intent, _approval(intent))
    later = plane.authorize(intent, _approval(intent, "later"))
    result = earlier.execute(case_id="case", input_data=_INPUT)
    assert result.status == "timeout"
    assert result.metrics.cost_usd == Decimal("0.1")
    now += timedelta(seconds=31)
    with pytest.raises(ControlRefusal, match="deadline expired"):
        later.execute(case_id="case", input_data=_INPUT)
    assert backend.calls == [10.0]


@pytest.mark.parametrize("count", [0, 1])
def test_known_model_call_counts_are_distinct_from_dispatches(count: int) -> None:
    backend = _Backend(metrics=MetricResult(model_calls=count, input_tokens=0))
    plane = ProtectedControlPlane(
        _policy(), {("offline", "fake", "c" * 64): backend}, now=lambda: _NOW
    )
    intent = _intent()
    result = plane.authorize(intent, _approval(intent)).execute(
        case_id="case", input_data=_INPUT
    )
    assert result.status == "success"
    assert result.metrics.model_calls == count
    assert len(backend.calls) == 1
    assert plane.audit_events()[-1].model_calls == count
    assert plane.audit_events()[-1].requests_used == 1


@pytest.mark.parametrize(
    ("count", "expected", "tokens", "reason"),
    [
        (2, 2, 8, "model-call count exceeds dispatch authorization"),
        (None, None, 8, "missing model-call telemetry"),
        (-1, None, 8, "invalid model-call telemetry"),
        ("1", None, 8, "invalid model-call telemetry"),
        (True, None, 8, "invalid model-call telemetry"),
        (1.0, None, 8, "invalid model-call telemetry"),
        (0, 0, 8, "zero model calls contradict reported model tokens"),
    ],
)
def test_model_call_breach_preserves_usage_and_blocks_further_dispatch(
    count: object, expected: int | None, tokens: int, reason: str
) -> None:
    metrics = MetricResult(input_tokens=tokens, latency_ms=10, cost_usd=Decimal("0.1"))
    backend = _Backend(metrics=metrics.model_copy(update={"model_calls": count}))
    plane = ProtectedControlPlane(
        _policy(), {("offline", "fake", "c" * 64): backend}, now=lambda: _NOW
    )
    intent = _intent()
    first = plane.authorize(intent, _approval(intent))
    second = plane.authorize(intent, _approval(intent, "second"))
    result = first.execute(case_id="case", input_data=_INPUT)
    assert result.status == "error"
    assert result.error_message == reason
    assert result.metrics == metrics.model_copy(update={"model_calls": expected})
    reservation, settlement, breach = plane.audit_events()[-3:]
    assert (reservation.event, reservation.requests_used) == ("reserved", 1)
    assert (settlement.event, settlement.accounted_usd) == ("settled", Decimal("0.1"))
    assert (breach.event, breach.reason) == ("settlement_breach", reason)
    assert breach.model_calls == expected
    with pytest.raises(ControlRefusal, match="consumed authorization"):
        first.execute(case_id="case", input_data=_INPUT)
    with pytest.raises(ControlRefusal, match="settlement breach"):
        second.execute(case_id="case", input_data=_INPUT)
    assert backend.calls == [10.0]


def _evidence_artifact(path: Path, content: bytes) -> dict[str, str]:
    path.write_bytes(content)
    return {
        "artifact_id": "run",
        "role": "run",
        "sha256": hashlib.sha256(content).hexdigest(),
        "availability": "verified",
    }


def _record(path: Path, *, version: int = 1, config: str = "b") -> ExperimentRecord:
    return ExperimentRecord.model_validate(
        {
            "experiment_id": "promotion-unit-test",
            "version": version,
            "observed_on": _NOW.date(),
            "hypothesis": "Unit-test fixture for the host evidence contract",
            "strategy_id": "optimized",
            "strategy_version": "v1",
            "scope": {
                "scope": "offline",
                "task_family": "qa",
                "dataset_id": "fixture",
                "dataset_sha256": "e" * 64,
                "dataset_revision": "fixture-v1",
                "configuration_sha256": config * 64,
                "provider_id": _MODEL.provider_id,
                "model_id": _MODEL.model_id,
            },
            "baseline_strategy_id": "baseline",
            "evaluation_protocol_id": "unit-test-protocol",
            "evaluation_protocol_sha256": "a" * 64,
            "metrics": {"evaluated": 12, "passed": 12},
            "outcome": "PASS",
            "source": "empirical",
            "strength": "limited",
            "owner_approval": "approved",
            "artifacts": [_evidence_artifact(path, f"Fixture run {version}".encode())],
        }
    )


def _review(record: ExperimentRecord, approval_id: str) -> CandidateReview:
    config = record.scope.configuration_sha256
    assert config is not None
    return CandidateReview(
        approval_id=approval_id,
        policy_version="v1",
        scope="offline",
        strategy_id="optimized",
        strategy_version="v1",
        applicability=PromotionApplicability(
            task_family="qa",
            dataset_id="fixture",
            dataset_sha256="e" * 64,
            dataset_revision="fixture-v1",
            model=_MODEL,
        ),
        configuration_sha256=config,
        evaluator_sha256="a" * 64,
        evidence_experiment_id=record.experiment_id,
        evidence_version=record.version,
        evidence_sha256=record.digest,
        evidence_source="empirical",
        outcome="PASS",
        decision="approve",
    )


def test_only_owner_review_with_matching_empirical_evidence_can_promote(
    tmp_path: Path,
) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "memory.sqlite")
    first_run, second_run = tmp_path / "first.json", tmp_path / "second.json"
    first_record = _record(first_run)
    second_record = _record(second_run, version=2, config="d")
    assert memory.insert(first_record)
    assert memory.insert(second_record)
    paths = {
        (first_record.experiment_id, 1): {"run": first_run},
        (second_record.experiment_id, 2): {"run": second_run},
    }
    plane = ProtectedControlPlane(
        _policy(),
        {},
        now=lambda: _NOW,
        evidence_verifier=MemoryPromotionVerifier(memory, paths),
    )
    first = _review(first_record, "approval-1")
    impossible = first.model_copy(update={"evidence_source": "synthetic"})
    with pytest.raises(ControlRefusal, match="empirical pass"):
        plane.review_candidate(impossible)
    with pytest.raises(ControlRefusal, match="conflicts with policy"):
        plane.review_candidate(first.model_copy(update={"evaluator_sha256": "d" * 64}))
    with pytest.raises(ControlRefusal, match="missing owner approval"):
        plane.review_candidate(first.model_copy(update={"approval_id": None}))
    assert plane.active_candidate("offline") is None
    plane.review_candidate(first)
    assert plane.audit_events()[-1].evidence_sha256 == first_record.digest
    second = _review(second_record, "approval-2")
    with pytest.raises(ControlRefusal, match="could not be verified"):
        plane.review_candidate(second.model_copy(update={"evidence_sha256": "f" * 64}))
    assert plane.active_candidate("offline") == first
    plane.review_candidate(second)
    plane.review_candidate(
        first.model_copy(
            update={"approval_id": "reject-3", "decision": "reject", "outcome": "FAIL"}
        )
    )
    assert plane.active_candidate("offline") == second
    with pytest.raises(ControlRefusal, match="rollback target"):
        plane.rollback(scope="offline", current_sha256=first.configuration_sha256)
    assert (
        plane.rollback(scope="offline", current_sha256=second.configuration_sha256)
        == first
    )
    assert (
        plane.rollback(scope="offline", current_sha256=first.configuration_sha256)
        is None
    )


@pytest.mark.parametrize(
    ("changes", "applicability_changes"),
    [
        ({"evidence_experiment_id": "missing"}, {}),
        ({"evidence_version": 2}, {}),
        ({"strategy_id": "baseline"}, {}),
        ({"strategy_version": "v2"}, {}),
        ({"configuration_sha256": "d" * 64}, {}),
        ({"scope": "other"}, {}),
        ({}, {"task_family": "summarization"}),
        ({}, {"dataset_id": "other"}),
        ({}, {"dataset_sha256": "d" * 64}),
        ({}, {"dataset_revision": None}),
        ({}, {"model": None}),
        ({}, {"model": ModelAccess(provider_id="other", model_id="different")}),
    ],
)
def test_promotion_rejects_unresolved_or_mismatched_binding(
    tmp_path: Path, changes: dict[str, object], applicability_changes: dict[str, object]
) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "memory.sqlite")
    run = tmp_path / "run.json"
    record = _record(run)
    assert memory.insert(record)
    policy = _policy().model_copy(
        update={
            "scopes": frozenset({"offline", "other"}),
            "allowed_models": (
                _MODEL,
                ModelAccess(provider_id="other", model_id="different"),
            ),
        }
    )
    verifier = MemoryPromotionVerifier(
        memory, {(record.experiment_id, 1): {"run": run}}
    )
    plane = ProtectedControlPlane(
        policy, {}, now=lambda: _NOW, evidence_verifier=verifier
    )
    review = _review(record, "approval")
    applicability = review.applicability.model_copy(update=applicability_changes)
    with pytest.raises(ControlRefusal, match="could not be verified"):
        plane.review_candidate(
            review.model_copy(update={**changes, "applicability": applicability})
        )
    assert plane.active_candidate("offline") is None
    assert plane.active_candidate("other") is None


@pytest.mark.parametrize("integrity", ["missing", "mismatch", "wrong-protocol-digest"])
def test_promotion_rechecks_artifact_integrity(tmp_path: Path, integrity: str) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "memory.sqlite")
    run = tmp_path / "run.json"
    record = _record(run)
    paths = {"run": run}
    if integrity == "missing":
        run.unlink()
    elif integrity == "mismatch":
        run.write_bytes(b"changed run")
    else:
        protocol = tmp_path / "protocol.json"
        reference = _evidence_artifact(protocol, b"different evaluation protocol")
        reference.update(artifact_id="protocol", role="protocol")
        record = record.model_copy(
            update={
                "artifacts": (
                    *record.artifacts,
                    ArtifactReference.model_validate(reference),
                ),
            }
        )
        paths["protocol"] = protocol
    assert memory.insert(record)
    verifier = MemoryPromotionVerifier(memory, {(record.experiment_id, 1): paths})
    plane = ProtectedControlPlane(
        _policy(), {}, now=lambda: _NOW, evidence_verifier=verifier
    )
    with pytest.raises(ControlRefusal, match="could not be verified"):
        plane.review_candidate(_review(record, "approval"))
    assert plane.active_candidate("offline") is None


@pytest.mark.parametrize(
    "changes",
    [
        {
            "source": "synthetic",
            "strength": "synthetic",
            "owner_approval": "unreviewed",
        },
        {"source": "historical-report", "strength": "report-only"},
        {"outcome": "FAIL"},
        {"outcome": "INCONCLUSIVE"},
        {"owner_approval": "unreviewed"},
        {"metrics": {"evaluated": 0, "passed": 0}},
    ],
    ids=["synthetic", "report-only", "fail", "inconclusive", "unreviewed", "empty"],
)
def test_promotion_checks_record_classification_and_coverage(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    memory = SQLiteExperimentMemory(tmp_path / "memory.sqlite")
    run = tmp_path / "run.json"
    record = _record(run)
    record = ExperimentRecord.model_validate({**record.model_dump(), **changes})
    assert memory.insert(record)
    verifier = MemoryPromotionVerifier(
        memory, {(record.experiment_id, 1): {"run": run}}
    )
    plane = ProtectedControlPlane(
        _policy(), {}, now=lambda: _NOW, evidence_verifier=verifier
    )
    with pytest.raises(ControlRefusal, match="could not be verified"):
        plane.review_candidate(_review(record, "approval"))
    assert plane.active_candidate("offline") is None


def test_promotion_fails_closed_without_working_host_verifier(tmp_path: Path) -> None:
    class BrokenVerifier:
        def verify(self, review: CandidateReview) -> bool:
            raise OSError("private custody path")

    review = _review(_record(tmp_path / "run.json"), "approval")
    for verifier, message in (
        (None, "promotion evidence verifier is unavailable"),
        (BrokenVerifier(), "promotion evidence could not be verified"),
    ):
        plane = ProtectedControlPlane(
            _policy(), {}, now=lambda: _NOW, evidence_verifier=verifier
        )
        with pytest.raises(ControlRefusal, match=f"^{message}$"):
            plane.review_candidate(review)
        assert plane.active_candidate("offline") is None
        assert plane.audit_events()[-1].reason == message

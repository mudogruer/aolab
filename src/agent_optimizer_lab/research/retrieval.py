"""Read-only, allowlisted retrieval of scoped experiment evidence."""

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

from agent_optimizer_lab.contracts import CostUsd, Count, NonNegativeFloat, UnitScore
from agent_optimizer_lab.memory import (
    EvidenceSignal,
    ExperimentRecord,
    verify_artifacts,
)
from agent_optimizer_lab.research import ResearchModel, Timestamp
from agent_optimizer_lab.research.lifecycle import (
    Assessment,
    EvidenceAuthority,
    EvidenceEntry,
    EvidenceLane,
    EvidenceRef,
    EvidenceTarget,
    Freshness,
    History,
    IntegrityCheck,
    IntegrityStatus,
    Receipt,
    Revocation,
    Supersession,
    _assess,
    _bind_history,
)


class MemoryReader(Protocol):
    def get(self, experiment_id: str, version: int) -> ExperimentRecord | None: ...
    def find(self, *, task_family: str) -> tuple[ExperimentRecord, ...]: ...


class RetrievalLimits(ResearchModel):
    min_quality: UnitScore | None = None
    max_cost_usd: CostUsd | None = None
    max_mean_latency_ms: NonNegativeFloat | None = None
    min_evaluated: Count | None = None


class Finding(ResearchModel):
    ref: EvidenceRef
    signal: EvidenceSignal
    reasons: tuple[str, ...]
    observed_at: Timestamp | None
    available_at: Timestamp
    integrity: IntegrityStatus | None = None
    lineage_refs: tuple[EvidenceRef, ...] = ()


class FailurePattern(ResearchModel):
    strategy_id: str
    reason: Literal["fail"] = "fail"
    count: Count
    lane: EvidenceLane
    target: EvidenceTarget


class Retrieval(ResearchModel):
    lane: EvidenceLane
    supporting: tuple[Finding, ...]
    related: tuple[Finding, ...]
    insufficient: tuple[Finding, ...]
    failure_patterns: tuple[FailurePattern, ...]


def record_ref(record: ExperimentRecord) -> EvidenceRef:
    record = ExperimentRecord.model_validate(record)
    return EvidenceRef(
        experiment_id=record.experiment_id,
        version=record.version,
        record_sha256=record.digest,
    )


def check_custody(
    record: ExperimentRecord, paths: Mapping[str, Path], *, at: datetime
) -> IntegrityCheck:
    """Rehash host-selected artifacts. Verification timestamps come from the host."""
    record = ExperimentRecord.model_validate(record)
    status: IntegrityStatus
    try:
        checked = verify_artifacts(record, paths)
    except OSError:
        return IntegrityCheck(checked_at=at, status="unavailable")
    expected = {
        "protocol": record.evaluation_protocol_sha256,
        "dataset": record.scope.dataset_sha256,
    }
    if "mismatch" in checked.values() or any(
        ref.role in expected and expected[ref.role] != ref.sha256
        for ref in record.artifacts
    ):
        status = "mismatch"
    elif (
        not any(ref.role == "run" for ref in record.artifacts)
        or "unavailable" in checked.values()
    ):
        status = "unavailable"
    else:
        status = "verified"
    return IntegrityCheck(checked_at=at, status=status)


class EvidenceCustody:
    """Read-only evidence authority configured by the host outside policy inputs."""

    def __init__(
        self,
        memory: MemoryReader,
        *,
        receipts: tuple[Receipt, ...],
        artifact_paths: Mapping[EvidenceRef, Mapping[str, Path]] | None = None,
        supersessions: tuple[Supersession, ...] = (),
        revocations: tuple[Revocation, ...] = (),
    ) -> None:
        self._memory = memory
        self._receipts = {
            (r.ref.experiment_id, r.ref.version): Receipt.model_validate(r)
            for r in receipts
        }
        if len(self._receipts) != len(receipts):
            raise ValueError("duplicate evidence receipts")
        self._paths = {
            ref: dict(paths) for ref, paths in (artifact_paths or {}).items()
        }
        self._supersessions = tuple(
            Supersession.model_validate(e) for e in supersessions
        )
        self._revocations = tuple(Revocation.model_validate(e) for e in revocations)

    def _entry(self, receipt: Receipt) -> EvidenceEntry:
        ref = receipt.ref
        record = self._memory.get(ref.experiment_id, ref.version)
        if record is None or record_ref(record) != ref:
            raise ValueError(
                "receipt identity or digest differs from authoritative record"
            )
        if record.source == "empirical":
            membership = receipt.membership
            if membership is not None and not any(
                a.role == "run"
                and a.availability == "verified"
                and a.sha256 == membership.run_sha256
                for a in record.artifacts
            ):
                raise ValueError("study run differs from the authoritative record")
            verified = next((c for c in receipt.checks if c.status == "verified"), None)
            if (
                verified is not None
                and check_custody(
                    record, self._paths.get(ref, {}), at=verified.checked_at
                ).status
                != "verified"
            ):
                raise ValueError(
                    "empirical receipt lacks matching artifacts in host custody"
                )
        return EvidenceEntry(receipt=receipt, signal=EvidenceSignal.from_record(record))

    def _history(self, entries: tuple[EvidenceEntry, ...]) -> History:
        refs = {e.receipt.ref for e in entries}
        return History(
            entries=entries,
            supersessions=tuple(
                s
                for s in self._supersessions
                if s.previous in refs or s.replacement in refs
            ),
            revocations=tuple(r for r in self._revocations if r.ref in refs),
        )

    def bind(self, history: History) -> History:
        history = History.model_validate(history)
        entries = []
        for supplied in history.entries:
            ref = supplied.receipt.ref
            official = self._receipts.get((ref.experiment_id, ref.version))
            if official is None or official != supplied.receipt:
                raise ValueError(
                    "evidence receipt differs from the host release register"
                )
            entry = self._entry(official)
            if entry != supplied:
                raise ValueError("evidence differs from the authoritative record")
            entries.append(entry)
        bound = self._history(tuple(entries))
        if (
            history.supersessions != bound.supersessions
            or history.revocations != bound.revocations
        ):
            raise ValueError("evidence lineage differs from the host release register")
        return bound

    def history(self, task_family: str) -> History:
        entries = []
        for record in self._memory.find(task_family=task_family):
            receipt = self._receipts.get((record.experiment_id, record.version))
            if receipt is not None and record.scope.task_family == task_family:
                if receipt.ref != record_ref(record):
                    raise ValueError("receipt digest differs from memory record")
                entries.append(self._entry(receipt))
        return self._history(tuple(entries))


def read_history(custody: EvidenceCustody, *, task_family: str) -> History:
    """Read only records in the host's task-scoped release register."""
    return custody.history(task_family)


def _limits(signal: EvidenceSignal, limits: RetrievalLimits) -> tuple[str, ...]:
    metrics = signal.metrics
    reasons = []
    if limits.min_quality is not None:
        if metrics.quality_lower_bound is None:
            reasons.append("quality-unknown")
        elif metrics.quality_lower_bound < limits.min_quality:
            reasons.append("quality-below-floor")
    for measured, maximum, name in (
        (metrics.cost_usd, limits.max_cost_usd, "cost"),
        (metrics.mean_latency_ms, limits.max_mean_latency_ms, "latency"),
    ):
        if maximum is not None:
            if measured is None:
                reasons.append(f"{name}-unknown")
            elif measured > maximum:
                reasons.append(f"{name}-above-limit")
    if limits.min_evaluated is not None and (
        metrics.evaluated is None or metrics.evaluated < limits.min_evaluated
    ):
        reasons.append("coverage-insufficient")
    return tuple(reasons)


def retrieve(
    history: History,
    target: EvidenceTarget,
    *,
    at: datetime,
    freshness: Freshness,
    limits: RetrievalLimits,
    lane: EvidenceLane = "empirical",
    custody: EvidenceAuthority | None = None,
) -> Retrieval:
    """Retrieve scoped evidence and count qualified failures in the requested lane."""
    history = _bind_history(history, custody)
    target = EvidenceTarget.model_validate(target)
    limits = RetrievalLimits.model_validate(limits)
    assessed = _assess(history, target, at=at, freshness=freshness, lane=lane)
    by_ref: dict[EvidenceRef, Assessment] = {a.ref: a for a in assessed.assessments}
    supporting: list[Finding] = []
    related: list[Finding] = []
    insufficient: list[Finding] = []
    qualified_failures = 0
    for entry in history.entries:
        ref, signal = entry.receipt.ref, entry.signal
        if (
            entry.receipt.available_at > at
            or signal.scope.task_family != target.scope.task_family
            or signal.scope.scope != target.scope.scope
        ):
            continue
        assessment = by_ref.get(ref)
        if assessment is None:
            related.append(
                Finding(
                    ref=ref,
                    signal=signal,
                    reasons=("different-applicability",),
                    observed_at=entry.receipt.observed_at,
                    available_at=entry.receipt.available_at,
                )
            )
            continue
        if assessment.outcome == "negative" and signal.outcome == "FAIL":
            qualified_failures += 1
        constraints = (
            _limits(signal, limits) if assessment.outcome == "positive" else ()
        )
        finding = Finding(
            ref=ref,
            signal=signal,
            reasons=(assessment.reason, *constraints),
            observed_at=entry.receipt.observed_at,
            available_at=entry.receipt.available_at,
            integrity=assessment.integrity,
            lineage_refs=assessment.related_refs,
        )
        if assessment.outcome == "positive" and not constraints:
            supporting.append(finding)
        else:
            insufficient.append(finding)
    related.sort(
        key=lambda f: (
            f.signal.strategy_id != target.strategy.strategy_id,
            f.signal.scope.dataset_id != target.scope.dataset_id,
            f.signal.scope.model_id != target.scope.model_id,
            f.ref.experiment_id,
            f.ref.version,
        )
    )
    return Retrieval(
        lane=assessed.lane,
        supporting=tuple(
            sorted(supporting, key=lambda f: (f.ref.experiment_id, f.ref.version))
        ),
        related=tuple(related),
        insufficient=tuple(
            sorted(insufficient, key=lambda f: (f.ref.experiment_id, f.ref.version))
        ),
        failure_patterns=(
            FailurePattern(
                strategy_id=target.strategy.strategy_id,
                count=qualified_failures,
                lane=assessed.lane,
                target=target,
            ),
        )
        if qualified_failures
        else (),
    )

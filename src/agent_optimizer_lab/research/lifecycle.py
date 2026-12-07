"""Assess time-bound, scoped evidence without changing any experiment record."""

from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol, Self

from pydantic import Field, TypeAdapter, model_validator

from agent_optimizer_lab.contracts import Count, RequiredText
from agent_optimizer_lab.memory import EvidenceScope, EvidenceSignal
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp

type IntegrityStatus = Literal["verified", "unavailable", "mismatch"]
type EvidenceLane = Literal["empirical", "synthetic"]
_CLOCK = TypeAdapter(Timestamp)


class EvidenceRef(ResearchModel):
    experiment_id: RequiredText
    version: Count = Field(gt=0)
    record_sha256: Digest


class StrategyIdentity(ResearchModel):
    strategy_id: RequiredText
    version: RequiredText
    configuration_sha256: Digest

    @property
    def key(self) -> tuple[str, str, str]:
        return self.strategy_id, self.version, self.configuration_sha256


class EvidenceTarget(ResearchModel):
    strategy: StrategyIdentity
    scope: EvidenceScope
    evaluator_sha256: Digest

    @model_validator(mode="after")
    def _complete_scope(self) -> Self:
        if (
            self.scope.dataset_sha256 is None
            or self.scope.configuration_sha256 != self.strategy.configuration_sha256
        ):
            raise ValueError("target requires exact dataset and strategy configuration")
        return self

    def matches(self, signal: EvidenceSignal) -> bool:
        return (
            signal.strategy_id == self.strategy.strategy_id
            and signal.strategy_version == self.strategy.version
            and signal.scope == self.scope
            and signal.evaluation_protocol_sha256 == self.evaluator_sha256
        )


class IntegrityCheck(ResearchModel):
    checked_at: Timestamp
    status: IntegrityStatus


class StudyMembership(ResearchModel):
    study_id: PublicId
    split: Literal["development", "held-out"]
    opportunity_id: PublicId
    case_sha256: Digest
    observation_sha256: Digest
    run_sha256: Digest | None = None


class Receipt(ResearchModel):
    """Host-supplied timing and rechecks, bound to one immutable memory record."""

    ref: EvidenceRef
    observed_at: Timestamp | None = None
    available_at: Timestamp
    checks: tuple[IntegrityCheck, ...] = ()
    membership: StudyMembership | None = None

    @model_validator(mode="after")
    def _chronology(self) -> Self:
        if self.observed_at is not None and self.observed_at > self.available_at:
            raise ValueError("evidence cannot be available before observation")
        previous = None
        for check in self.checks:
            if check.checked_at < self.available_at or (
                previous is not None and check.checked_at <= previous
            ):
                raise ValueError("integrity checks must be chronological after release")
            previous = check.checked_at
        return self


class EvidenceEntry(ResearchModel):
    receipt: Receipt
    signal: EvidenceSignal

    @model_validator(mode="after")
    def _identity(self) -> Self:
        ref = self.receipt.ref
        if (ref.experiment_id, ref.version) != (
            self.signal.experiment_id,
            self.signal.version,
        ):
            raise ValueError("receipt identity differs from evidence")
        time = self.receipt.observed_at
        if time is not None and time.astimezone(UTC).date() != self.signal.observed_on:
            raise ValueError("receipt time differs from the record's observation date")
        return self


class Supersession(ResearchModel):
    previous: EvidenceRef
    replacement: EvidenceRef
    effective_at: Timestamp


class Revocation(ResearchModel):
    ref: EvidenceRef
    effective_at: Timestamp


class History(ResearchModel):
    entries: tuple[EvidenceEntry, ...] = ()
    supersessions: tuple[Supersession, ...] = ()
    revocations: tuple[Revocation, ...] = ()

    @model_validator(mode="after")
    def _unique_records(self) -> Self:
        keys = {
            (entry.signal.experiment_id, entry.signal.version) for entry in self.entries
        }
        if len(keys) != len(self.entries):
            raise ValueError("duplicate evidence identity or digest substitution")
        return self


class EvidenceAuthority(Protocol):
    """Host-owned record and release resolver. Never read it from study inputs."""

    def bind(self, history: History) -> History: ...


def _bind_history(history: History, authority: EvidenceAuthority | None) -> History:
    history = History.model_validate(history)
    if history.entries or history.supersessions or history.revocations:
        if authority is None:
            raise ValueError("nonempty evidence history requires host custody")
        return authority.bind(history)
    return history


class Freshness(ResearchModel):
    observation_days: Count = Field(le=3_652_059)
    verification_days: Count = Field(le=3_652_059)


class Assessment(ResearchModel):
    ref: EvidenceRef
    outcome: Literal["positive", "negative", "insufficient", "conflict"]
    reason: str
    integrity: IntegrityStatus | None
    related_refs: tuple[EvidenceRef, ...] = ()


class LifecycleResult(ResearchModel):
    lane: EvidenceLane
    assessments: tuple[Assessment, ...]
    reason: str


def _order(ref: EvidenceRef) -> tuple[str, int, str]:
    return ref.experiment_id, ref.version, ref.record_sha256


def _integrity(entry: EvidenceEntry, at: datetime) -> IntegrityCheck | None:
    return next(
        (check for check in reversed(entry.receipt.checks) if check.checked_at <= at),
        None,
    )


def _age_exceeds(at: datetime, since: datetime, days: int) -> bool:
    return at.astimezone(UTC) - since.astimezone(UTC) > timedelta(days=days)


def _provenance(entry: EvidenceEntry, at: datetime, lane: EvidenceLane) -> str | None:
    signal = entry.signal
    if (
        signal.source != lane
        or (lane == "empirical" and signal.strength not in {"limited", "strong"})
        or (lane == "synthetic" and signal.strength != "synthetic")
    ):
        return "non-empirical" if lane == "empirical" else "outside-simulation"
    if lane == "empirical" and signal.owner_approval != "approved":
        return "evidence-unapproved"
    if entry.receipt.observed_at is None or not signal.metrics.evaluated:
        return "missing-observation-provenance"
    check = _integrity(entry, at)
    if check is None:
        return "integrity-unknown"
    if check.status != "verified":
        return f"integrity-{check.status}"
    return None


def _qualification(
    entry: EvidenceEntry, at: datetime, freshness: Freshness, lane: EvidenceLane
) -> str | None:
    reason = _provenance(entry, at, lane)
    if reason is not None:
        return reason
    observed = entry.receipt.observed_at
    if observed is not None and _age_exceeds(at, observed, freshness.observation_days):
        return "stale-observation"
    check = _integrity(entry, at)
    if check is not None and _age_exceeds(
        at, check.checked_at, freshness.verification_days
    ):
        return "stale-verification"
    return None


def _lineage(
    history: History,
    visible: dict[EvidenceRef, EvidenceEntry],
    target: EvidenceTarget,
    at: datetime,
    lane: EvidenceLane,
) -> dict[EvidenceRef, EvidenceRef]:
    retired: dict[EvidenceRef, EvidenceRef] = {}
    for event in sorted(history.supersessions, key=lambda item: item.effective_at):
        if event.effective_at > at:
            continue
        old, new = visible.get(event.previous), visible.get(event.replacement)
        if (
            old is None
            or new is None
            or old.receipt.available_at > event.effective_at
            or new.receipt.available_at > event.effective_at
        ):
            raise ValueError("supersession references unresolved evidence")
        if not target.matches(old.signal) and not target.matches(new.signal):
            continue
        if (
            not target.matches(old.signal)
            or not target.matches(new.signal)
            or old.signal.source != new.signal.source
            or event.previous in retired
            or event.replacement in retired
            or old.receipt.observed_at is None
            or new.receipt.observed_at is None
            or new.receipt.observed_at <= old.receipt.observed_at
            or (
                old.signal.experiment_id == new.signal.experiment_id
                and new.signal.version <= old.signal.version
            )
        ):
            raise ValueError("invalid or incompatible evidence supersession")
        if old.signal.source == lane:
            if _provenance(new, event.effective_at, lane) is not None:
                raise ValueError("replacement lacked provenance at supersession")
            if any(
                revoke.ref == event.replacement
                and revoke.effective_at <= event.effective_at
                for revoke in history.revocations
            ):
                raise ValueError("replacement was already revoked")
            retired[event.previous] = event.replacement
    return retired


def assess(
    history: History,
    target: EvidenceTarget,
    *,
    at: datetime,
    freshness: Freshness,
    lane: EvidenceLane = "empirical",
    custody: EvidenceAuthority | None = None,
) -> LifecycleResult:
    """Return a deterministic advisory assessment at a specified point in time."""
    return _assess(
        _bind_history(history, custody), target, at=at, freshness=freshness, lane=lane
    )


def _assess(
    history: History,
    target: EvidenceTarget,
    *,
    at: datetime,
    freshness: Freshness,
    lane: EvidenceLane = "empirical",
) -> LifecycleResult:
    target = EvidenceTarget.model_validate(target)
    at = _CLOCK.validate_python(at)
    freshness = Freshness.model_validate(freshness)
    if lane not in ("empirical", "synthetic"):
        raise ValueError("invalid evidence lane")
    visible = {
        e.receipt.ref: e for e in history.entries if e.receipt.available_at <= at
    }
    retired = _lineage(history, visible, target, at, lane)
    revoked: set[EvidenceRef] = set()
    for event in history.revocations:
        if event.effective_at <= at:
            if (
                event.ref not in visible
                or visible[event.ref].receipt.available_at > event.effective_at
            ):
                raise ValueError("revocation references unresolved evidence")
            revoked.add(event.ref)
    assessments: list[Assessment] = []
    for ref in sorted(visible, key=_order):
        entry = visible[ref]
        if not target.matches(entry.signal):
            continue
        check = _integrity(entry, at)
        related_refs = (retired[ref],) if ref in retired else ()
        reason = (
            "revoked"
            if ref in revoked
            else "superseded"
            if ref in retired
            else _qualification(entry, at, freshness, lane)
        )
        outcome: Literal["positive", "negative", "insufficient", "conflict"]
        if reason is not None:
            outcome = "insufficient"
        elif entry.signal.outcome == "PASS":
            outcome, reason = "positive", "applicable-pass"
        else:
            outcome, reason = "negative", f"applicable-{entry.signal.outcome.lower()}"
        assessments.append(
            Assessment(
                ref=ref,
                outcome=outcome,
                reason=reason,
                integrity=check.status if check else None,
                related_refs=related_refs,
            )
        )
    positive = tuple(a.ref for a in assessments if a.outcome == "positive")
    negative = tuple(a.ref for a in assessments if a.outcome == "negative")
    if positive and negative:
        assessments = [
            Assessment(
                ref=a.ref,
                outcome="conflict",
                reason="contradictory-outcomes",
                integrity=a.integrity,
                related_refs=negative if a.outcome == "positive" else positive,
            )
            if a.outcome in {"positive", "negative"}
            else a
            for a in assessments
        ]
        reason = "contradictory-outcomes"
    elif positive:
        reason = "applicable-pass"
    elif negative:
        reason = "applicable-negative-evidence"
    else:
        reason = "no-qualifying-evidence" if assessments else "no-matching-evidence"
    return LifecycleResult(lane=lane, assessments=tuple(assessments), reason=reason)

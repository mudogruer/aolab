"""Offline adversarial evidence and read-only memory tests for TASK-040/041."""

import hashlib
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.memory import (
    EvidenceSignal,
    ExperimentRecord,
    SQLiteExperimentMemory,
)
from agent_optimizer_lab.research.demo import (
    ECONOMICAL,
    FRESHNESS,
    START,
    evidence_fixture,
)
from agent_optimizer_lab.research.lifecycle import (
    EvidenceEntry,
    EvidenceRef,
    EvidenceTarget,
    History,
    IntegrityCheck,
    Receipt,
    Revocation,
    Supersession,
    assess,
)
from agent_optimizer_lab.research.retrieval import (
    EvidenceCustody,
    RetrievalLimits,
    check_custody,
    read_history,
    record_ref,
    retrieve,
)

TARGET = ECONOMICAL.target


def _record(
    name: str, *, day: int = 1, outcome: str = "PASS", target: EvidenceTarget = TARGET
) -> ExperimentRecord:
    """Contract fixture for approved empirical record shape, never archived."""
    return ExperimentRecord.model_validate(
        {
            "experiment_id": name,
            "version": 1,
            "observed_on": (START - timedelta(days=day)).date(),
            "hypothesis": "private-note-omitted-from-view",
            "scope": target.scope,
            "strategy_id": target.strategy.strategy_id,
            "strategy_version": target.strategy.version,
            "baseline_strategy_id": "standard",
            "evaluation_protocol_id": "locked-protocol",
            "evaluation_protocol_sha256": target.evaluator_sha256,
            "metrics": {"evaluated": 10, "passed": 9, "quality_lower_bound": 0.85},
            "outcome": outcome,
            "owner_approval": "approved",
            "source": "empirical",
            "strength": "limited",
            "lessons": ["private-lesson-omitted-from-view"],
            "artifacts": [
                {
                    "artifact_id": "run",
                    "role": "run",
                    "sha256": hashlib.sha256(b"scripted unit-test bytes").hexdigest(),
                    "availability": "verified",
                }
            ],
        }
    )


class _Host:
    def __init__(self, tmp_path: Path):
        self.memory = SQLiteExperimentMemory(tmp_path / "custody.sqlite")
        self.path = tmp_path / "run.bin"
        self.path.write_bytes(b"scripted unit-test bytes")

    def entry(
        self,
        name: str,
        *,
        day: int = 1,
        outcome: str = "PASS",
        target: EvidenceTarget = TARGET,
    ) -> EvidenceEntry:
        record = _record(name, day=day, outcome=outcome, target=target)
        self.memory.insert(record)
        time = START - timedelta(days=day)
        return EvidenceEntry(
            signal=EvidenceSignal.from_record(record),
            receipt=Receipt(
                ref=record_ref(record),
                observed_at=time,
                available_at=time,
                checks=(IntegrityCheck(checked_at=time, status="verified"),),
            ),
        )

    def custody(self, history: History) -> EvidenceCustody:
        receipts = tuple(item.receipt for item in history.entries)
        return EvidenceCustody(
            self.memory,
            receipts=receipts,
            artifact_paths={r.ref: {"run": self.path} for r in receipts},
            supersessions=history.supersessions,
            revocations=history.revocations,
        )

    def assess(self, history: History):
        return assess(
            history,
            TARGET,
            at=START,
            freshness=FRESHNESS,
            custody=self.custody(history),
        )


@pytest.fixture
def host(tmp_path: Path):
    return _Host(tmp_path)


@pytest.mark.parametrize(
    ("day", "check_day", "status", "reason"),
    [
        (20, 1, "verified", "stale-observation"),
        (10, 10, "verified", "stale-verification"),
        (1, 1, "mismatch", "integrity-mismatch"),
        (1, 1, "unavailable", "integrity-unavailable"),
        (1, -1, "verified", "integrity-unknown"),
        (1, 1, "verified", "applicable-pass"),
    ],
)
def test_observation_and_verification_windows_are_independent(
    host, day, check_day, status, reason
):
    entry = host.entry("result", day=day)
    receipt = entry.receipt.model_copy(
        update={
            "checks": (
                IntegrityCheck(
                    checked_at=START - timedelta(days=check_day), status=status
                ),
            )
        }
    )
    entry = entry.model_copy(update={"receipt": receipt})
    policy = FRESHNESS.model_copy(update={"verification_days": 7})
    history = History(entries=(entry,))
    result = assess(
        history, TARGET, at=START, freshness=policy, custody=host.custody(history)
    )
    assert result.assessments[0].reason == reason
    if reason == "integrity-unknown":
        assert result.assessments[0].integrity is None


def test_conflict_requires_explicit_supersession_and_never_reactivates_old_pass(host):
    old = host.entry("older", day=4)
    new = host.entry("newer", day=2, outcome="FAIL")
    old_ref, new_ref = old.receipt.ref, new.receipt.ref
    history = History(entries=(old, new))
    assert host.assess(history).reason == "contradictory-outcomes"
    assert all(
        a.outcome == "conflict" and a.related_refs
        for a in host.assess(history).assessments
    )
    event = Supersession(previous=old_ref, replacement=new_ref, effective_at=START)
    history = History(entries=(new, old), supersessions=(event,))
    result = host.assess(history)
    assert result.reason == "applicable-negative-evidence"
    assert {item.ref: item.reason for item in result.assessments} == {
        old_ref: "superseded",
        new_ref: "applicable-fail",
    }
    revoked = history.model_copy(
        update={
            "revocations": (
                Revocation(ref=new_ref, effective_at=START + timedelta(seconds=1)),
            )
        }
    )
    after = assess(
        revoked,
        TARGET,
        at=START + timedelta(seconds=2),
        freshness=FRESHNESS,
        custody=host.custody(revoked),
    )
    assert after.reason == "no-qualifying-evidence"
    assert {a.reason for a in after.assessments} == {"superseded", "revoked"}
    assert old.signal.outcome == "PASS"


@pytest.mark.parametrize("fault", ["forged", "reverse", "scope", "future", "duplicate"])
def test_lineage_rejects_manipulation(host, fault):
    earlier, later = host.entry("earlier", day=4), host.entry("later", day=2)
    previous, replacement = earlier.receipt.ref, later.receipt.ref
    effective = START
    if fault == "forged":
        replacement = replacement.model_copy(update={"record_sha256": "f" * 64})
    elif fault == "reverse":
        previous, replacement = replacement, previous
    elif fault == "scope":
        scope = TARGET.scope.model_copy(update={"dataset_revision": "v2"})
        later = host.entry(
            "later-other-scope",
            day=2,
            target=TARGET.model_copy(update={"scope": scope}),
        )
        replacement = later.receipt.ref
    elif fault == "future":
        effective = START - timedelta(days=3)
    event = Supersession(
        previous=previous, replacement=replacement, effective_at=effective
    )
    history = History(
        entries=(earlier, later),
        supersessions=(event, event) if fault == "duplicate" else (event,),
    )
    with pytest.raises(ValueError, match="supersession"):
        host.assess(history)


def test_dated_recheck_and_revocation_do_not_leak_into_earlier_assessments(host):
    entry = host.entry("visible")
    past = entry.receipt.checks[0]
    future = START + timedelta(days=1)
    entry = entry.model_copy(
        update={
            "receipt": entry.receipt.model_copy(
                update={
                    "checks": (
                        past,
                        IntegrityCheck(status="mismatch", checked_at=future),
                    ),
                }
            )
        }
    )
    revocation = Revocation(
        ref=entry.receipt.ref, effective_at=future + timedelta(days=1)
    )
    history = History(entries=(entry,), revocations=(revocation,))
    assert host.assess(history).reason == "applicable-pass"
    assert (
        assess(
            history,
            TARGET,
            at=future,
            freshness=FRESHNESS,
            custody=host.custody(history),
        )
        .assessments[0]
        .reason
        == "integrity-mismatch"
    )
    ref = EvidenceRef(experiment_id="visible", version=1, record_sha256="f" * 64)
    forged = history.model_copy(
        update={"revocations": (Revocation(ref=ref, effective_at=START),)}
    )
    with pytest.raises(ValueError, match="host release register"):
        assess(
            forged, TARGET, at=START, freshness=FRESHNESS, custody=host.custody(history)
        )


def test_unknown_and_non_empirical_records_never_support_empirical_decisions(host):
    time = START - timedelta(days=1)
    synthetic, receipt = evidence_fixture("fixture", TARGET, 0.99, time, time)
    host.memory.insert(synthetic)
    entry = EvidenceEntry(receipt=receipt, signal=EvidenceSignal.from_record(synthetic))
    empirical = host.entry("unknown").model_copy(
        update={
            "receipt": host.entry("unknown").receipt.model_copy(
                update={"observed_at": None}
            )
        }
    )
    record = ExperimentRecord.model_validate(
        {
            **_record("report").model_dump(),
            "source": "historical-report",
            "strength": "report-only",
            "owner_approval": "unreviewed",
        }
    )
    host.memory.insert(record)
    report = EvidenceEntry(
        receipt=Receipt(ref=record_ref(record), available_at=time),
        signal=EvidenceSignal.from_record(record),
    )
    result = host.assess(History(entries=(entry, empirical, report)))
    assert {a.reason for a in result.assessments} == {
        "non-empirical",
        "missing-observation-provenance",
    }
    assert result.reason == "no-qualifying-evidence"
    assert (
        assess(
            History(entries=(entry,)),
            TARGET,
            at=START,
            freshness=FRESHNESS,
            lane="synthetic",
            custody=host.custody(History(entries=(entry,))),
        ).reason
        == "applicable-pass"
    )


def test_scope_privacy_ranking_risk_and_resource_limits(host):
    entries = []
    for name, scope_changes, outcome in (
        ("exact", {}, "PASS"),
        ("related-negative", {"model_id": "other"}, "FAIL"),
        ("related-positive", {"dataset_id": "other"}, "PASS"),
        ("outside-task", {"task_family": "another-task"}, "PASS"),
        ("outside-deployment", {"scope": "private-scope"}, "PASS"),
    ):
        target = TARGET.model_copy(
            update={"scope": TARGET.scope.model_copy(update=scope_changes)}
        )
        entries.append(host.entry(name, target=target, outcome=outcome))
    custody = host.custody(History(entries=tuple(entries)))
    history = read_history(custody, task_family=TARGET.scope.task_family)
    result = retrieve(
        history,
        TARGET,
        at=START,
        freshness=FRESHNESS,
        limits=RetrievalLimits(min_quality=0.8),
        custody=custody,
    )
    assert [hit.ref.experiment_id for hit in result.supporting] == ["exact"]
    assert [(hit.ref.experiment_id, hit.signal.outcome) for hit in result.related] == [
        ("related-negative", "FAIL"),
        ("related-positive", "PASS"),
    ]
    assert not result.failure_patterns
    for protected in (
        "outside-task",
        "outside-deployment",
        "private-note",
        "private-lesson",
    ):
        assert protected not in result.model_dump_json()
    strict = retrieve(
        history,
        TARGET,
        at=START,
        freshness=FRESHNESS,
        limits=RetrievalLimits(min_quality=0.95, max_cost_usd="1"),
        custody=custody,
    )
    assert not strict.supporting
    assert strict.insufficient[0].reasons == (
        "applicable-pass",
        "quality-below-floor",
        "cost-unknown",
    )
    conflicted = history.model_copy(
        update={"entries": (*history.entries, host.entry("fail", outcome="FAIL"))}
    )
    conflict = retrieve(
        conflicted,
        TARGET,
        at=START,
        freshness=FRESHNESS,
        limits=RetrievalLimits(),
        custody=host.custody(conflicted),
    )
    assert not conflict.supporting
    assert not conflict.failure_patterns
    assert {hit.reasons for hit in conflict.insufficient} == {
        ("contradictory-outcomes",)
    }
    assert host.memory.get("exact", 1).outcome == "PASS"


def test_rehash_uses_current_artifact_bytes_and_memory_receipt_digest(
    host, tmp_path: Path
):
    record = _record("review")
    path = tmp_path / "scripted.bin"
    assert check_custody(record, {"run": path}, at=START).status == "unavailable"
    path.write_bytes(b"scripted unit-test bytes")
    assert check_custody(record, {"run": path}, at=START).status == "verified"
    path.write_bytes(b"corrupt")
    assert check_custody(record, {"run": path}, at=START).status == "mismatch"
    memory = SQLiteExperimentMemory(tmp_path / "memory.sqlite")
    memory.insert(record)
    receipt = host.entry("review").receipt
    receipt = receipt.model_copy(
        update={"ref": receipt.ref.model_copy(update={"record_sha256": "0" * 64})}
    )
    with pytest.raises(ValueError, match="digest"):
        read_history(
            EvidenceCustody(memory, receipts=(receipt,)),
            task_family=TARGET.scope.task_family,
        )
    with pytest.raises(ValidationError):
        Receipt(ref=receipt.ref, available_at=START.replace(tzinfo=None))


@pytest.mark.parametrize(
    "change", ["outcome", "source", "scope", "metrics", "time", "digest", "check"]
)
def test_lifecycle_and_retrieval_reject_forged_authoritative_projections(host, change):
    entry = host.entry("trusted")
    history = History(entries=(entry,))
    authority = host.custody(history)
    signal, receipt = entry.signal, entry.receipt
    if change == "outcome":
        signal = signal.model_copy(update={"outcome": "FAIL"})
    elif change == "source":
        signal = signal.model_copy(
            update={
                "source": "synthetic",
                "strength": "synthetic",
                "owner_approval": "unreviewed",
            }
        )
    elif change == "scope":
        signal = signal.model_copy(
            update={"scope": signal.scope.model_copy(update={"model_id": "other"})}
        )
    elif change == "metrics":
        signal = signal.model_copy(
            update={"metrics": signal.metrics.model_copy(update={"cost_usd": "0"})}
        )
    elif change == "digest":
        receipt = receipt.model_copy(
            update={"ref": receipt.ref.model_copy(update={"record_sha256": "0" * 64})}
        )
    elif change == "check":
        receipt = receipt.model_copy(update={"checks": ()})
    else:
        receipt = receipt.model_copy(
            update={
                "available_at": receipt.observed_at + timedelta(seconds=1),
                "checks": (),
            }
        )
    forged = History(entries=(EvidenceEntry(receipt=receipt, signal=signal),))
    for claimed_history in (forged, history):
        with pytest.raises(ValueError, match="requires host custody"):
            assess(claimed_history, TARGET, at=START, freshness=FRESHNESS)
    with pytest.raises(ValueError, match="authoritative record|host release register"):
        assess(forged, TARGET, at=START, freshness=FRESHNESS, custody=authority)
    with pytest.raises(ValueError, match="authoritative record|host release register"):
        retrieve(
            forged,
            TARGET,
            at=START,
            freshness=FRESHNESS,
            limits=RetrievalLimits(),
            custody=authority,
        )
    assert (
        assess(history, TARGET, at=START, freshness=FRESHNESS, custody=authority).reason
        == "applicable-pass"
    )


def test_empirical_receipt_cannot_replace_artifacts_or_omit_authorized_revocation(host):
    entry = host.entry("revoked")
    revocation = Revocation(ref=entry.receipt.ref, effective_at=START)
    history = History(entries=(entry,), revocations=(revocation,))
    authority = host.custody(history)
    assert (
        assess(history, TARGET, at=START, freshness=FRESHNESS, custody=authority)
        .assessments[0]
        .reason
        == "revoked"
    )
    with pytest.raises(ValueError, match="lineage differs"):
        assess(
            History(entries=(entry,)),
            TARGET,
            at=START,
            freshness=FRESHNESS,
            custody=authority,
        )
    host.path.write_bytes(b"substituted bytes")
    with pytest.raises(ValueError, match="matching artifacts"):
        assess(history, TARGET, at=START, freshness=FRESHNESS, custody=authority)


def _synthetic_failure(host: _Host, name: str) -> EvidenceEntry:
    stamp = START - timedelta(days=1)
    record, receipt = evidence_fixture(name, TARGET, 0.1, stamp, stamp)
    host.memory.insert(record)
    return EvidenceEntry(receipt=receipt, signal=EvidenceSignal.from_record(record))


def test_task050_probes_do_not_count_synthetic_or_revoked_empirical_failures(host):
    synthetic = _synthetic_failure(host, "synthetic-fail")
    revoked = host.entry("revoked-fail", outcome="FAIL")
    history = History(
        entries=(synthetic, revoked),
        revocations=(Revocation(ref=revoked.receipt.ref, effective_at=START),),
    )
    custody = host.custody(history)
    options = dict(
        at=START, freshness=FRESHNESS, limits=RetrievalLimits(), custody=custody
    )
    empirical = retrieve(history, TARGET, **options)
    assert empirical.lane == "empirical"
    assert not empirical.failure_patterns
    assert {hit.ref.experiment_id: hit.reasons for hit in empirical.insufficient} == {
        "revoked-fail": ("revoked",),
        "synthetic-fail": ("non-empirical",),
    }

    simulation = retrieve(history, TARGET, lane="synthetic", **options)
    assert simulation.lane == "synthetic"
    (pattern,) = simulation.failure_patterns
    assert (pattern.lane, pattern.target, pattern.reason, pattern.count) == (
        "synthetic",
        TARGET,
        "fail",
        1,
    )


def test_qualified_failures_are_counted_in_their_exact_scope_and_requested_lane(host):
    empirical_fail = host.entry("empirical-fail", outcome="FAIL")
    another_empirical = host.entry("another-empirical-fail", day=2, outcome="FAIL")
    synthetic_fail = _synthetic_failure(host, "synthetic-fail")
    related_scope = TARGET.scope.model_copy(
        update={"dataset_revision": "other-revision"}
    )
    related = host.entry(
        "different-dataset-revision",
        outcome="FAIL",
        target=TARGET.model_copy(update={"scope": related_scope}),
    )
    history = History(
        entries=(synthetic_fail, empirical_fail, related, another_empirical)
    )
    options = dict(
        at=START,
        freshness=FRESHNESS,
        limits=RetrievalLimits(min_quality=0.99),
        custody=host.custody(history),
    )
    empirical = retrieve(history, TARGET, lane="empirical", **options)
    simulation = retrieve(history, TARGET, lane="synthetic", **options)
    assert [(p.lane, p.target, p.count) for p in empirical.failure_patterns] == [
        ("empirical", TARGET, 2),
    ]
    assert [(p.lane, p.target, p.count) for p in simulation.failure_patterns] == [
        ("synthetic", TARGET, 1),
    ]
    assert [hit.ref.experiment_id for hit in empirical.related] == [
        "different-dataset-revision"
    ]
    reordered = History(entries=history.entries[::-1])
    assert retrieve(reordered, TARGET, **options) == empirical


def test_superseded_failure_remains_visible_without_counting_as_active(host):
    old = host.entry("old-fail", day=3, outcome="FAIL")
    replacement = host.entry("replacement-pass")
    history = History(
        entries=(old, replacement),
        supersessions=(
            Supersession(
                previous=old.receipt.ref,
                replacement=replacement.receipt.ref,
                effective_at=START,
            ),
        ),
    )
    result = retrieve(
        history,
        TARGET,
        at=START,
        freshness=FRESHNESS,
        limits=RetrievalLimits(),
        custody=host.custody(history),
    )
    assert not result.failure_patterns
    assert [hit.ref for hit in result.supporting] == [replacement.receipt.ref]
    (adverse,) = result.insufficient
    assert adverse.signal.outcome == "FAIL"
    assert adverse.reasons == ("superseded",)
    assert adverse.lineage_refs == (replacement.receipt.ref,)


@pytest.mark.parametrize(
    ("day", "status", "verification_days", "reason"),
    [
        (20, "verified", 14, "stale-observation"),
        (5, "verified", 2, "stale-verification"),
        (1, "unavailable", 14, "integrity-unavailable"),
        (1, "mismatch", 14, "integrity-mismatch"),
        (1, None, 14, "integrity-unknown"),
    ],
)
def test_unqualified_failures_remain_visible_without_inflating_patterns(
    host,
    day,
    status,
    verification_days,
    reason,
):
    entry = host.entry("adverse", day=day, outcome="FAIL")
    checks = (
        ()
        if status is None
        else (IntegrityCheck(status=status, checked_at=entry.receipt.available_at),)
    )
    history = History(
        entries=(
            entry.model_copy(
                update={"receipt": entry.receipt.model_copy(update={"checks": checks})},
            ),
        )
    )
    result = retrieve(
        history,
        TARGET,
        at=START,
        freshness=FRESHNESS.model_copy(update={"verification_days": verification_days}),
        limits=RetrievalLimits(),
        custody=host.custody(history),
    )
    assert not result.failure_patterns
    (adverse,) = result.insufficient
    assert adverse.signal.outcome == "FAIL"
    assert adverse.reasons == (reason,)


def test_report_only_and_inconclusive_outcomes_do_not_count_as_confirmed_failures(host):
    report = ExperimentRecord.model_validate(
        {
            **_record("report-only", outcome="FAIL").model_dump(),
            "source": "historical-report",
            "strength": "report-only",
            "owner_approval": "unreviewed",
            "artifacts": (),
        }
    )
    host.memory.insert(report)
    stamp = START - timedelta(days=1)
    report_entry = EvidenceEntry(
        receipt=Receipt(ref=record_ref(report), observed_at=stamp, available_at=stamp),
        signal=EvidenceSignal.from_record(report),
    )
    inconclusive = host.entry("inconclusive", outcome="INCONCLUSIVE")
    history = History(entries=(report_entry, inconclusive))
    result = retrieve(
        history,
        TARGET,
        at=START,
        freshness=FRESHNESS,
        limits=RetrievalLimits(),
        custody=host.custody(history),
    )
    assert not result.failure_patterns
    assert [
        (hit.signal.source, hit.signal.outcome, hit.reasons)
        for hit in result.insufficient
    ] == [
        ("empirical", "INCONCLUSIVE", ("applicable-inconclusive",)),
        ("historical-report", "FAIL", ("non-empirical",)),
    ]

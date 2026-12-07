"""Exercise persistent submission and the worker's non-retry recovery boundary."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event

import pytest

from agent_optimizer_lab.runtime.ledger import SQLiteExecutionLedger
from agent_optimizer_lab.runtime.registry import DeploymentScope
from agent_optimizer_lab.service.jobs import (
    JobError,
    JobKind,
    JobStore,
    JobSubmission,
    JobSummary,
    JobWorker,
)

_NOW = datetime(2026, 11, 29, tzinfo=UTC)


def _submit(
    job_id: str,
    *,
    kind: JobKind = "experiment",
    project_id: str = "project",
    handler_id: str = "registered",
) -> JobSubmission:
    return JobSubmission(
        scope=DeploymentScope(
            project_id=project_id,
            project_version=1,
            task_id="task",
            task_version=1,
        ),
        job_id=job_id,
        kind=kind,
        handler_id=handler_id,
    )


def _complete(_submission: JobSubmission, cancelled: Callable[[], bool]) -> JobSummary:
    assert not cancelled()
    return JobSummary(
        outcome="pass",
        observations=4,
        report_sha256="a" * 64,
        reason_codes=("fixture",),
    )


def test_worker_heartbeat_is_independent_of_claims_and_ages(tmp_path: Path) -> None:
    now = _NOW
    path = tmp_path / "jobs.sqlite3"
    observer = JobStore(path, now=lambda: now)
    worker = JobStore(path, now=lambda: now)

    assert observer.worker_status().state == "unknown"
    worker.record_heartbeat()
    assert observer.worker_status().state == "recent"
    assert observer.worker_status().last_seen == _NOW
    assert observer.last_worker_activity("project", 1) is None

    now += timedelta(seconds=31)
    assert observer.worker_status().state == "stale"
    worker.record_heartbeat()
    assert observer.worker_status().state == "recent"
    assert observer.worker_status().last_seen == now


def test_queue_replays_identical_submission_and_pages_projects(tmp_path: Path) -> None:
    path = tmp_path / "runtime.sqlite"
    SQLiteExecutionLedger(path)
    store = JobStore(path, now=lambda: _NOW)
    first = store.enqueue(_submit("first"))
    assert first.status == "queued"
    assert first.scope.project_id == "project"
    assert store.enqueue(_submit("first")) == first
    with pytest.raises(JobError, match="job-identity-conflict"):
        store.enqueue(_submit("first", kind="optimization"))
    second = store.enqueue(_submit("second", kind="optimization"))
    store.enqueue(_submit("first", project_id="separate"))

    recovered = JobStore(path, now=lambda: _NOW)
    assert recovered.get("project", "first") == first
    assert recovered.list("project", limit=1) == (first,)
    assert recovered.list("project", limit=1, offset=1) == (second,)
    assert recovered.list("project", after_job_id="first") == (second,)
    assert recovered.list("project", kind="optimization") == (second,)
    assert recovered.list("project", kind="optimization", offset=1) == ()
    assert len(recovered.list("separate")) == 1
    assert recovered.get("separate", "second") is None


@pytest.mark.parametrize("offset", [-1, 100_001, True])
def test_queue_rejects_invalid_offset(tmp_path: Path, offset: int) -> None:
    store = JobStore(tmp_path / "jobs.sqlite", now=lambda: _NOW)
    with pytest.raises(ValueError, match="invalid job pagination"):
        store.list("project", offset=offset)


def test_worker_claims_once_across_two_connections(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite"
    first = JobStore(path, now=lambda: _NOW)
    second = JobStore(path, now=lambda: _NOW)
    first.enqueue(_submit("job"))
    started = Event()
    proceed = Event()

    def blocking(
        submission: JobSubmission, cancelled: Callable[[], bool]
    ) -> JobSummary:
        started.set()
        assert proceed.wait(timeout=5)
        return _complete(submission, cancelled)

    worker = JobWorker(first, {"registered": blocking})
    another = JobWorker(second, {"registered": _complete})
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = pool.submit(worker.run_one)
        try:
            assert started.wait(timeout=5)
            assert another.run_one() is None
        finally:
            proceed.set()
        done = active.result(timeout=5)
    assert done is not None and done.status == "completed"
    assert done.summary is not None and done.summary.observations == 4
    assert second.enqueue(_submit("job")) == done


def test_queued_cancel_releases_only_that_projects_queue_slot(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path, now=lambda: _NOW, max_active_per_project=1)
    existing = store.enqueue(_submit("first"))
    assert store.enqueue(_submit("first")) == existing
    with pytest.raises(JobError, match="job-quota-exhausted"):
        store.enqueue(_submit("second"))
    store.enqueue(_submit("first", project_id="separate"))
    assert store.cancel("separate", "second") is None
    cancelled = store.cancel("project", "first")
    assert cancelled is not None and cancelled.status == "cancelled"
    assert cancelled.cancel_requested and cancelled.finished_at is not None
    assert store.cancel("project", "first") == cancelled
    assert store.enqueue(_submit("second")).status == "queued"


def test_running_cancel_is_visible_to_handler_without_advancing_queue(
    tmp_path: Path,
) -> None:
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path, now=lambda: _NOW)
    cancel_store = JobStore(path, now=lambda: _NOW)
    store.enqueue(_submit("job"))

    def cancellable(
        submission: JobSubmission, cancelled: Callable[[], bool]
    ) -> JobSummary:
        assert not cancelled()
        current = cancel_store.cancel(submission.scope.project_id, submission.job_id)
        assert current is not None and current.status == "running"
        assert current.cancel_requested and cancelled()
        return JobSummary(outcome="inconclusive", observations=1)

    stopped = JobWorker(store, {"registered": cancellable}).run_one()
    assert stopped is not None and stopped.status == "cancelled"
    assert stopped.summary is not None and stopped.summary.observations == 1
    assert store.enqueue(_submit("job")) == stopped


def test_crash_leaves_durable_claim_that_is_never_requeued(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite"
    clock = [_NOW]
    store = JobStore(path, now=lambda: clock[0])
    store.enqueue(_submit("stopped"))

    def crash(_submission: JobSubmission, _cancelled: Callable[[], bool]) -> JobSummary:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        JobWorker(store, {"registered": crash}, lease_seconds=1).run_one()
    reopened = JobStore(path, now=lambda: clock[0])
    pending = reopened.get("project", "stopped")
    assert pending is not None and pending.status == "running"
    worker = JobWorker(reopened, {"registered": _complete})
    assert worker.run_one() is None
    clock[0] += timedelta(seconds=1)
    assert reopened.expire() == 1
    expired = reopened.get("project", "stopped")
    assert expired is not None and expired.status == "interrupted"
    assert expired.error_code == "worker-lease-expired"
    assert worker.run_one() is None
    assert reopened.enqueue(_submit("stopped")) == expired

    reopened.enqueue(_submit("new"))
    done = worker.run_one()
    assert done is not None and done.job_id == "new" and done.status == "completed"


def test_late_worker_cannot_overwrite_interrupted_receipt(tmp_path: Path) -> None:
    clock = [_NOW]
    store = JobStore(tmp_path / "jobs.sqlite", now=lambda: clock[0])
    store.enqueue(_submit("job"))

    def late(_submission: JobSubmission, cancelled: Callable[[], bool]) -> JobSummary:
        clock[0] += timedelta(seconds=1)
        assert cancelled()
        assert store.expire() == 1
        return JobSummary(outcome="pass", observations=10)

    stale = JobWorker(store, {"registered": late}, lease_seconds=1).run_one()
    assert stale is not None and stale.status == "interrupted"
    assert stale.summary is None
    assert store.get("project", "job") == stale


def test_worker_sanitizes_failure_and_unregistered_handler(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite", now=lambda: _NOW)
    store.enqueue(_submit("unconfigured", handler_id="missing"))
    store.enqueue(_submit("failing"))

    def failing(
        _submission: JobSubmission, _cancelled: Callable[[], bool]
    ) -> JobSummary:
        raise RuntimeError("private example content")

    worker = JobWorker(store, {"registered": failing})
    unavailable = worker.run_one()
    assert unavailable is not None and unavailable.status == "failed"
    assert unavailable.error_code == "handler-unavailable"
    failure = worker.run_one()
    assert failure is not None and failure.status == "failed"
    assert failure.error_code == "handler-failed"
    assert "private example content" not in failure.model_dump_json()
    assert worker.run_one() is None


def test_rejects_extra_job_arguments_and_unbounded_handler_result() -> None:
    with pytest.raises(ValueError):
        JobSubmission.model_validate(
            {**_submit("job").model_dump(), "arbitrary_invocation": ["some-command"]}
        )
    with pytest.raises(ValueError):
        JobSummary(reason_codes=("fixture",) * 21)

"""Exercise the local release interfaces with synthetic data and adapters."""

import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.control import (
    CandidateReview,
    ModelAccess,
    PromotionApplicability,
    input_digest,
)
from agent_optimizer_lab.memory import ExperimentRecord
from agent_optimizer_lab.optimization.workflow import OptimizationReport
from agent_optimizer_lab.promotion import MemoryPromotionVerifier
from agent_optimizer_lab.runtime.promotion import (
    OwnerPromotionGrant,
    PromotionIntent,
    PromotionRefused,
    PromotionService,
)
from agent_optimizer_lab.runtime.registry import StrategyState
from agent_optimizer_lab.sdk import AOLAB, AOLABError
from agent_optimizer_lab.service.backup import (
    create_backup,
    restore_backup,
    verify_backup,
)
from agent_optimizer_lab.service.example import (
    CV_EXPERIMENT,
    NORMALIZATION_OPTIMIZATION,
    ExampleService,
    make_example,
)
from agent_optimizer_lab.service.jobs import JobSubmission


def _require(condition: bool, check: str) -> None:
    if not condition:
        raise RuntimeError(check)


@contextmanager
def _loopback(example: ExampleService, key: str) -> Iterator[AOLAB]:
    import uvicorn

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
        server = uvicorn.Server(
            uvicorn.Config(example.app(), log_level="critical", access_log=False)
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        thread.start()
        client = AOLAB(f"http://127.0.0.1:{port}", key, timeout=1)
        try:
            deadline = time.monotonic() + 10
            while thread.is_alive() and time.monotonic() < deadline:
                try:
                    if client.ready().status == "ready":
                        break
                except AOLABError:
                    time.sleep(0.025)
            else:
                raise RuntimeError("loopback service failed to become ready")
            yield client
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            _require(not thread.is_alive(), "loopback service did not shut down")


def _promotion_drill(example: ExampleService, record: ExperimentRecord) -> None:
    """Exercise only the transient synthetic registry owned by this demo."""
    scope = example.optimization_scope
    evidence = record.scope
    if (
        record.source != "synthetic"
        or record.outcome != "PASS"
        or evidence.dataset_sha256 is None
        or evidence.configuration_sha256 is None
        or evidence.provider_id != "offline-fixture"
        or evidence.model_id is None
        or record.evaluation_protocol_sha256 is None
    ):
        raise RuntimeError("the drill requires a completed fixture pass")
    review = CandidateReview(
        approval_id="synthetic-approval",
        policy_version="synthetic-drill",
        scope=evidence.scope,
        strategy_id=record.strategy_id,
        strategy_version=record.strategy_version,
        applicability=PromotionApplicability(
            task_family=evidence.task_family,
            dataset_id=evidence.dataset_id,
            dataset_sha256=evidence.dataset_sha256,
            dataset_revision=evidence.dataset_revision,
            model=ModelAccess(
                provider_id=evidence.provider_id, model_id=evidence.model_id
            ),
        ),
        configuration_sha256=evidence.configuration_sha256,
        evaluator_sha256=record.evaluation_protocol_sha256,
        evidence_experiment_id=record.experiment_id,
        evidence_version=record.version,
        evidence_sha256=record.digest,
        evidence_source="synthetic",
        outcome="PASS",
        decision="approve",
    )
    grant = OwnerPromotionGrant(
        action_id="synthetic-approval",
        owner_id="fixture-reviewer",
        intent=PromotionIntent.for_review(
            scope, review, expected_active_action_id=None
        ),
        expires_at=example.now() + timedelta(minutes=1),
    )
    registry = example.registry
    ref = grant.intent.strategy
    states: tuple[StrategyState, ...] = (
        "draft",
        "experimental",
        "evaluated",
        "eligible-for-review",
    )
    for before, after in zip(states, states[1:], strict=False):
        registry.transition_strategy(
            scope,
            ref,
            expected_state=before,
            state=after,
            action_id=f"synthetic-{after}",
            reason="fixture-review",
        )
    example.memory.insert(record)
    service = PromotionService(
        registry,
        memory=example.memory,
        verifier=MemoryPromotionVerifier(example.memory, {}),
        verify_owner=lambda submitted: submitted == grant,
        verify_safety=lambda target, candidate: target == scope and candidate == review,
        policy_version="synthetic-drill",
    )
    try:
        service.promote(scope, review, grant)
    except PromotionRefused:
        _require(
            registry.active_strategy(scope) is None, "synthetic evidence activated"
        )
    else:
        raise RuntimeError("production promotion accepted synthetic evidence")
    with registry.transaction() as connection:
        registry.transition_strategy(
            scope,
            ref,
            expected_state="eligible-for-review",
            state="approved",
            action_id=grant.action_id,
            reason="isolated-synthetic-approval",
            connection=connection,
        )
        registry.set_active_strategy(
            scope,
            ref,
            expected_current=None,
            action_id=grant.action_id,
            reason="isolated-synthetic-promotion",
            connection=connection,
        )
    _require(registry.active_strategy(scope) == ref, "fixture activation unavailable")
    registry.set_active_strategy(
        scope,
        None,
        expected_current=ref,
        action_id="synthetic-rollback",
        reason="isolated-synthetic-rollback",
    )
    _require(registry.active_strategy(scope) is None, "fixture rollback unavailable")


def run_release_demo() -> dict[str, JsonValue]:
    """Run an HTTP integration, restart, and verified restore in temporary state."""
    with TemporaryDirectory(prefix="aolab-release-") as temporary:
        root = Path(temporary)
        state = root / "aolab.sqlite3"
        example = make_example(state)
        key = example.issue_key("release-demo", role="operator")
        project_id = example.scope.project_id
        request = example.make_request("release-execution")
        cv = JobSubmission(
            scope=example.scope,
            job_id="release-benchmark",
            kind="experiment",
            handler_id=CV_EXPERIMENT,
        )
        optimization = JobSubmission(
            scope=example.optimization_scope,
            job_id="release-optimization",
            kind="optimization",
            handler_id=NORMALIZATION_OPTIMIZATION,
        )
        with _loopback(example, key) as client:
            _require(bool(client.list_projects().items), "fixture project unavailable")
            _require(bool(client.list_tasks(project_id=project_id).items), "no tasks")
            _require(
                bool(client.list_strategies(project_id=project_id).items),
                "no strategies",
            )
            _require(
                client.preview(request).action == "execute-baseline", "no baseline"
            )
            result = client.execute(request)
            _require(
                result.status == "executed" and result.output is not None, "no output"
            )
            for job in (cv, optimization):
                client.submit_job(job)
                example.worker.run_one()
                receipt = client.job_status(job.kind, project_id, job.job_id)
                _require(receipt.status == "completed", "fixture job incomplete")
            signals = client.list_evidence(project_id=project_id).items
            _require(
                {"PASS", "FAIL"} <= {row.outcome for row in signals},
                "fixture evidence lacks a positive or negative outcome",
            )
            _require(bool(client.audit(project_id).items), "no audit history")
        run_id = "job-" + input_digest(optimization.model_dump(mode="json"))
        saved = example.optimization_journal.get(run_id)
        report = OptimizationReport.model_validate(saved.report if saved else None)
        choice = next(
            row
            for row in report.evaluations
            if row.candidate.candidate_id == report.selection.candidate_id
        )
        evidence = example.memory.get(choice.evidence_id or "", 1)
        if evidence is None:
            raise RuntimeError("fixture recommendation lacks evidence")
        _promotion_drill(make_example(root / "drill.sqlite3"), evidence)
        with _loopback(make_example(state), key) as client:
            _require(
                client.execute(request).status == "replayed", "restart redispatched"
            )
            _require(client.metrics(project_id).requests_used == 1, "incorrect quota")
        archive = root / "release.zip"
        create_backup(state, archive)
        verify_backup(archive)
        restored = root / "restored"
        restore_backup(archive, restored)
        with _loopback(make_example(restored / "aolab.sqlite3"), key) as client:
            restored_receipt = client.execution_status(
                example.scope, request.request_id
            )
            _require(restored_receipt == result.attempt, "restore changed the receipt")
        return {
            "source": "synthetic",
            "execution": "settled",
            "optimization_generations": report.generations,
            "recommended_strategy": choice.candidate.strategy_id,
            "production_promotion": "refused",
            "synthetic_promotion": "rolled-back",
            "restart": "replayed",
            "backup": "verified",
            "restore": "matched-receipt",
        }


if __name__ == "__main__":
    print(json.dumps(run_release_demo(), indent=2))

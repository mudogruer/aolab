import hashlib
import hmac
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.contracts import BenchmarkCase, ExecutionResult, MetricResult
from agent_optimizer_lab.control import BackendIdentity, input_digest
from agent_optimizer_lab.datasets.catalog import (
    BenchmarkManifest,
    BenchmarkRegistry,
    DatasetArtifact,
)
from agent_optimizer_lab.evaluators import ExactMatchEvaluator
from agent_optimizer_lab.optimization.journal import SQLiteOptimizationJournal
from agent_optimizer_lab.research.grand_benchmark import (
    Arm,
    CaseIdentity,
    GrandPlan,
    plan_prospective,
    verify_artifact,
)
from agent_optimizer_lab.research.grand_execution import (
    GrandAdapterFactory,
    GrandApproval,
    GrandCustody,
    GrandExecutionRefused,
    GrandPriceQuote,
    GrandStudyExecutor,
    _approval_key,
    _study_key,
    recover_prospective,
)
from agent_optimizer_lab.research.lifecycle import StrategyIdentity
from agent_optimizer_lab.workflow import exact_match_policy_digest

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_KEY = b"fictional-study-signing-key-use-in-tests-only"
_UNIT_COST = Decimal("0.001")


@dataclass(frozen=True)
class _Study:
    plan: GrandPlan
    custody: GrandCustody
    approval: GrandApproval
    journal_path: Path


def _signed(approval: GrandApproval, **updates: object) -> GrandApproval:
    draft = GrandApproval.model_validate(
        {**approval.model_dump(), **updates, "signature": "0" * 64}
    )
    return draft.model_copy(
        update={
            "signature": hmac.digest(
                _KEY, draft.signing_digest.encode("ascii"), "sha256"
            ).hex()
        }
    )


def _study(tmp_path: Path) -> _Study:
    dataset_file = tmp_path / "fictional-dataset.json"
    dataset_bytes = b"fictional content for a no-network contract test"
    dataset_file.write_bytes(dataset_bytes)
    rights_file = tmp_path / "fictional-rights.txt"
    rights_file.write_text(
        "fictional rights review; no external data", encoding="utf-8"
    )
    cases = tuple(
        BenchmarkCase(case_id=case_id, input={"visible": name}, expected_output=name)
        for case_id, name in (("a" * 128, "atlas"), ("two", "meadow"))
    )
    manifest = BenchmarkManifest(
        dataset_id="contract-test-data",
        version="v1",
        revision="v1",
        source_kind="public",
        official_source="https://example.invalid/contract-test",
        task_family="short-answer",
        license="Synthetic contract test rights",
        license_source="https://example.invalid/contract-test-license",
        content_restrictions="Fictional test records only.",
        attribution="AOLAB synthetic tests",
        split_policy="Exact test sample",
        evaluator_id="exact-match",
        contamination="All records are fictional.",
        sampling="All fixture rows are included.",
        acquisition="local-verification",
        transmission="owner-authorization-required",
        artifacts=(
            DatasetArtifact(
                artifact_id="test",
                filename="test.json",
                sha256=hashlib.sha256(dataset_bytes).hexdigest(),
                size_bytes=len(dataset_bytes),
            ),
        ),
    )
    registry = BenchmarkRegistry((manifest,))
    arms = []
    quote_files = {}
    for role, name in (
        ("standard", "standard"),
        ("economical", "economical"),
        ("candidate", "candidate"),
    ):
        configuration = input_digest(name)
        quote = GrandPriceQuote(
            provider_id="synthetic-contract-backend",
            model_id=name,
            configuration_sha256=configuration,
            input_capacity=64,
            output_capacity=6,
            maximum_cost_usd=_UNIT_COST,
        )
        raw = quote.model_dump_json().encode()
        quote_path = tmp_path / f"{name}-quote.json"
        quote_path.write_bytes(raw)
        quote_id = hashlib.sha256(raw).hexdigest()
        quote_files[quote_id] = quote_path
        arms.append(
            Arm.model_validate(
                {
                    "role": role,
                    "strategy": StrategyIdentity(
                        strategy_id=name,
                        version="v1",
                        configuration_sha256=configuration,
                    ),
                    "provider_id": quote.provider_id,
                    "model_id": quote.model_id,
                    "max_input_tokens": quote.input_capacity,
                    "max_output_tokens": quote.output_capacity,
                    "max_model_calls": 1,
                    "max_tool_calls": 0,
                    "reservation_usd": _UNIT_COST,
                    "price_card_sha256": quote_id,
                }
            )
        )
    files = {"test": dataset_file}
    evaluator = exact_match_policy_digest()
    plan = plan_prospective(
        registry,
        manifest.dataset_id,
        manifest.version,
        files=files,
        cases=tuple(
            CaseIdentity(
                case_id=case.case_id,
                task_family=manifest.task_family,
                case_sha256=input_digest(case.model_dump(mode="json")),
            )
            for case in cases
        ),
        arms=tuple(arms),
        evaluator_sha256=evaluator,
        max_observations=6,
        max_cost_usd=Decimal("0.006"),
    )
    custody = GrandCustody(
        registry=registry,
        manifest_files=files,
        price_quote_files=quote_files,
        rights_review=rights_file,
        evaluator_sha256=evaluator,
        evaluator=ExactMatchEvaluator(),
        cases=cases,
    )
    approval = _signed(
        GrandApproval(
            approval_id="contract-test-approval",
            plan_sha256=plan.digest,
            rights_review_sha256=hashlib.sha256(rights_file.read_bytes()).hexdigest(),
            reservation=plan.reservation,
            not_before=_NOW - timedelta(seconds=1),
            expires_at=_NOW + timedelta(minutes=1),
            call_timeout_seconds=2,
            signature="0" * 64,
        )
    )
    return _Study(plan, custody, approval, tmp_path / "study.sqlite3")


def _executor(
    study: _Study,
    journal: SQLiteOptimizationJournal,
    calls: list[str],
    *,
    cost: Decimal | None = None,
    now: Callable[[], datetime] = lambda: _NOW,
) -> GrandStudyExecutor:
    def factory(arm: Arm) -> object:
        claim = journal.get(_approval_key(study.approval.approval_id))
        snapshot = journal.get(_study_key(study.plan))
        assert claim and claim.status == "finished"
        assert snapshot and snapshot.attempts[-1].status == "pending"
        assert snapshot.attempts[-1].reservation_usd == arm.reservation_usd

        class Backend:
            def execute(self, *, case_id, input_data, timeout_seconds):
                assert 0 < timeout_seconds <= 2
                assert set(input_data) == {"visible"}
                calls.append(arm.arm_id)
                output = input_data["visible"]
                if arm.role == "economical":
                    output = "wrong-answer"
                return ExecutionResult(
                    case_id=case_id,
                    status="success",
                    output=output,
                    metrics=MetricResult(
                        model_calls=1,
                        tool_calls=0,
                        input_tokens=17,
                        output_tokens=3,
                        latency_ms=1,
                        cost_usd=(
                            cost
                            if cost is not None
                            else _UNIT_COST / 2
                            if arm.role == "candidate"
                            else _UNIT_COST
                        ),
                    ),
                )

        return Backend()

    backends: dict[BackendIdentity, GrandAdapterFactory] = {
        (arm.provider_id, arm.model_id, arm.strategy.configuration_sha256): factory
        for arm in study.plan.arms
    }
    return GrandStudyExecutor(
        journal=journal,
        approval_key=_KEY,
        custody=study.custody,
        backends=backends,
        now=now,
    )


def test_authorized_schedule_and_offline_recovery(tmp_path: Path) -> None:
    study = _study(tmp_path)
    journal = SQLiteOptimizationJournal(study.journal_path)
    calls: list[str] = []
    engine = _executor(study, journal, calls)
    result = engine.run(study.plan, study.approval, "exact-origin")
    assert len(calls) == study.approval.reservation.observations == 6
    assert study.approval.reservation.cost_usd == Decimal("0.006")
    assert result.authorization_sha256 == study.approval.digest
    assert all(
        row.run and row.run.execution.output is None for row in result.observations
    )
    assert [report.outcome for report in result.paired] == ["fail", "pass", "pass"]
    assert verify_artifact(study.plan, result) == result
    reopened = SQLiteOptimizationJournal(study.journal_path)
    assert (
        recover_prospective(study.plan, study.approval.approval_id, reopened) == result
    )
    with pytest.raises(GrandExecutionRefused, match="already been consumed"):
        engine.run(study.plan, study.approval, "new-name")
    second = _signed(study.approval, approval_id="second-approval")
    with pytest.raises(GrandExecutionRefused, match="already been claimed"):
        engine.run(study.plan, second, "second-run")
    assert len(calls) == 6


@pytest.mark.parametrize("reason", ["wrong signature", "rights", "price", "expiry"])
def test_refuses_before_claim_or_construction(tmp_path: Path, reason: str) -> None:
    study = _study(tmp_path)
    journal = SQLiteOptimizationJournal(study.journal_path)
    calls: list[str] = []
    approval = study.approval
    if reason == "wrong signature":
        approval = approval.model_copy(update={"signature": "0" * 64})
    elif reason == "rights":
        study.custody.rights_review.write_text("replacement", encoding="utf-8")
    elif reason == "price":
        next(iter(study.custody.price_quote_files.values())).write_bytes(b"replacement")
    now = _NOW + timedelta(minutes=2) if reason == "expiry" else _NOW
    engine = _executor(study, journal, calls, now=lambda: now)
    with pytest.raises(GrandExecutionRefused):
        engine.run(study.plan, approval, "refused")
    assert not calls
    assert journal.get(_approval_key(approval.approval_id)) is None
    assert journal.get(_study_key(study.plan)) is None


def test_measured_breach_is_persisted_and_never_redispatched(tmp_path: Path) -> None:
    study = _study(tmp_path)
    journal = SQLiteOptimizationJournal(study.journal_path)
    calls: list[str] = []
    engine = _executor(study, journal, calls, cost=Decimal("99"))
    with pytest.raises(GrandExecutionRefused, match="exceeds its reserved limits"):
        engine.run(study.plan, study.approval, "halted")
    saved = journal.get(_study_key(study.plan))
    assert saved and saved.status == "active" and len(saved.attempts) == 1
    observed = saved.attempts[0].observation
    assert isinstance(observed, dict) and observed["bounded"] is False
    assert observed["observation"]["run"]["execution"]["metrics"]["cost_usd"] == "99"
    with pytest.raises(GrandExecutionRefused, match="unresolved"):
        recover_prospective(study.plan, study.approval.approval_id, journal)
    with pytest.raises(GrandExecutionRefused, match="consumed"):
        engine.run(study.plan, study.approval, "retry")
    assert len(calls) == 1


def test_complete_study_recovers_after_publication_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study(tmp_path)
    journal = SQLiteOptimizationJournal(study.journal_path)
    finish = journal.finish

    def unavailable(run_id: str, report) -> None:
        if run_id == _study_key(study.plan):
            raise OSError("synthetic publication interruption")
        finish(run_id, report)

    monkeypatch.setattr(journal, "finish", unavailable)
    calls: list[str] = []
    with pytest.raises(OSError, match="publication"):
        _executor(study, journal, calls).run(study.plan, study.approval, "unpublished")
    recovered = recover_prospective(
        study.plan,
        study.approval.approval_id,
        SQLiteOptimizationJournal(study.journal_path),
    )
    assert recovered.run_id == "unpublished"
    assert len(recovered.observations) == len(calls) == 6
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(study.plan.model_dump_json(), encoding="utf-8")
    publication = tmp_path / "recovered.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "agent_optimizer_lab.research.grand_benchmark",
            "recover-prospective",
            "--plan",
            str(plan_path),
            "--journal",
            str(study.journal_path),
            "--approval-id",
            study.approval.approval_id,
            "--output",
            str(publication),
        ],
        check=True,
    )
    assert recovered == type(recovered).model_validate_json(publication.read_bytes())


def test_cancellation_before_first_reservation_consumes_claim(tmp_path: Path) -> None:
    study = _study(tmp_path)
    journal = SQLiteOptimizationJournal(study.journal_path)
    calls: list[str] = []
    engine = _executor(study, journal, calls)
    with pytest.raises(GrandExecutionRefused, match="cancelled"):
        engine.run(study.plan, study.approval, "cancelled", cancelled=lambda: True)
    assert not calls
    snapshot = journal.get(_study_key(study.plan))
    assert snapshot and snapshot.attempts == ()
    with pytest.raises(GrandExecutionRefused, match="consumed"):
        engine.run(study.plan, study.approval, "retry")

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.contracts import MetricResult
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.datasets.catalog import default_benchmark_registry
from agent_optimizer_lab.memory import EvidenceScope
from agent_optimizer_lab.optimization.journal import SQLiteOptimizationJournal
from agent_optimizer_lab.research.grand_benchmark import (
    CaseIdentity,
    GrandArtifact,
    _FixtureAdapter,
    fixture_suite,
    main,
    plan_fixture,
    plan_prospective,
    plan_retrospective,
    propose_authorization,
    recover_fixture,
    replay_retrospective,
    run_fixture,
    verify_artifact,
)
from agent_optimizer_lab.research.lifecycle import EvidenceTarget
from agent_optimizer_lab.research.replay import (
    Alternative,
    Corpus,
    CorpusCustody,
    Observation,
    Opportunity,
)


def test_fixture_plan_and_receipt_recompute_after_reopening(tmp_path: Path) -> None:
    suite = fixture_suite()
    plan = plan_fixture(suite)
    assert plan == plan_fixture(fixture_suite())
    assert plan.reservation.observations == 18
    assert plan.reservation.model_calls == 18
    assert plan.reservation.cost_usd == Decimal("0.0288")
    assert tuple(row.arm_id for row in plan.schedule[:6]) == (
        "standard",
        "economical",
        "static-filter",
        "economical",
        "static-filter",
        "standard",
    )
    journal_path = tmp_path / "journal.sqlite3"
    artifact = run_fixture(
        plan, suite, "test-run", SQLiteOptimizationJournal(journal_path)
    )
    assert artifact.lane == "synthetic"
    assert len(artifact.observations) == 18
    assert all(
        row.run and row.run.execution.output is None for row in artifact.observations
    )
    assert tuple(
        (report.baseline_id, report.candidate_id, report.paired, report.outcome)
        for report in artifact.paired
    ) == (
        ("standard", "economical", 6, "fail"),
        ("standard", "static-filter", 6, "fail"),
        ("economical", "static-filter", 6, "fail"),
    )
    assert verify_artifact(plan, artifact, expected_sha256=artifact.digest) == artifact
    assert (
        recover_fixture(plan, "test-run", SQLiteOptimizationJournal(journal_path))
        == artifact
    )
    tampered = artifact.model_copy(update={"receipt_sha256": "0" * 64})
    with pytest.raises(ValueError, match="receipt"):
        verify_artifact(plan, tampered)
    with pytest.raises(ValueError, match="receipt"):
        verify_artifact(plan, artifact, expected_sha256="0" * 64)


def test_publication_recovery_uses_only_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = fixture_suite()
    plan = plan_fixture(suite)
    path = tmp_path / "journal.sqlite3"
    journal = SQLiteOptimizationJournal(path)

    def fail_publish(*_args: object) -> None:
        raise OSError("synthetic publication fault")

    monkeypatch.setattr(journal, "finish", fail_publish)
    with pytest.raises(OSError, match="publication"):
        run_fixture(plan, suite, "unpublished", journal)

    def refuse_dispatch(*_args: object, **_kwargs: object) -> None:
        pytest.fail("recovery attempted to dispatch a fixture")

    monkeypatch.setattr(_FixtureAdapter, "execute", refuse_dispatch)
    reopened = SQLiteOptimizationJournal(path)
    recovered = recover_fixture(plan, "unpublished", reopened)
    assert run_fixture(plan, suite, "unpublished", reopened) == recovered
    assert verify_artifact(plan, recovered) == recovered
    with pytest.raises(ValueError, match="matching synthetic journal"):
        recover_fixture(plan, "unknown", reopened)


def test_prospective_planning_preserves_rights_and_unknown_pricing(
    tmp_path: Path,
) -> None:
    registry = default_benchmark_registry()
    fixture = plan_fixture(fixture_suite())
    arms = tuple(
        arm.model_copy(update={"reservation_usd": None}) for arm in fixture.arms
    )
    plan = plan_prospective(
        registry,
        "longbench-v2",
        "v2",
        files={},
        cases=(
            CaseIdentity(
                case_id="metadata-only",
                task_family=registry.get("longbench-v2", "v2").task_family,
                case_sha256="a" * 64,
            ),
        ),
        arms=arms,
        evaluator_sha256=fixture.evaluator_sha256,
    )
    proposal = propose_authorization(plan)
    assert proposal.status == "proposal-only"
    assert proposal.plan_sha256 == plan.digest
    assert proposal.reservation.cost_usd is None
    assert {
        "manifest-bytes-unverified",
        "transmission-blocked",
        "pricing-unverified",
        "explicit-owner-authorization",
    } <= set(proposal.prerequisites)
    with pytest.raises(ValueError, match="synthetic suite"):
        run_fixture(
            plan,
            fixture_suite(),
            "prospective",
            SQLiteOptimizationJournal(tmp_path / "run.db"),
        )


def test_retrospective_replay_checks_custody_and_missing_coverage(
    tmp_path: Path,
) -> None:
    fixture = plan_fixture(fixture_suite())
    archive = tmp_path / "recorded-source"
    archive.write_bytes(b"synthetic test of recorded-file custody")
    source_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    alternatives = tuple(
        Alternative(
            target=EvidenceTarget(
                strategy=arm.strategy,
                evaluator_sha256=fixture.evaluator_sha256,
                scope=EvidenceScope(
                    task_family="structured-extraction",
                    dataset_id="recorded-test-data",
                    dataset_revision="v1",
                    dataset_sha256="a" * 64,
                    scope="held-out",
                    provider_id=arm.provider_id,
                    model_id=arm.model_id,
                    configuration_sha256=arm.strategy.configuration_sha256,
                ),
            ),
            reserved_cost_usd=Decimal("0.01"),
        )
        for arm in fixture.arms
    )
    now = datetime(2026, 11, 29, tzinfo=UTC)
    recorded_at = now + timedelta(minutes=1)
    corpus = Corpus(
        source="recorded",
        study_id="archive-test",
        opportunities=tuple(
            Opportunity(
                case_sha256=input_digest(case_id),
                opportunity_id=case_id,
                split="held-out",
                decision_at=now,
                alternatives=alternatives,
            )
            for case_id in ("first", "second")
        ),
        observations=tuple(
            Observation(
                source="recorded",
                opportunity_id=case_id,
                action=arm.strategy,
                run_sha256=source_sha,
                observed_at=recorded_at,
                available_at=recorded_at,
                quality=1.0,
                usage=MetricResult(cost_usd=arm.reservation_usd),
            )
            for case_id in ("first", "second")
            for arm in fixture.arms
            if (case_id, arm.role) != ("second", "candidate")
        ),
    )
    custody = CorpusCustody(corpus, run_paths={source_sha: archive})
    plan = plan_retrospective(
        corpus,
        custody,
        split="held-out",
        arms=fixture.arms,
        evaluator_sha256=fixture.evaluator_sha256,
    )
    replayed = replay_retrospective(plan, corpus, custody, "replayed")
    assert replayed.lane == "retrospective"
    assert replayed.paired[0].outcome == "pass"
    assert replayed.paired[1].expected_cases == 2
    assert replayed.paired[1].paired == 1
    assert replayed.paired[1].outcome == "inconclusive"
    missing = [row for row in replayed.observations if row.run is None]
    assert len(missing) == 1 and missing[0].source_run_sha256 is None
    assert verify_artifact(plan, replayed) == replayed
    archive.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="run digest differs"):
        replay_retrospective(plan, corpus, custody, "tampered")


def test_cli_fixture_and_manifest_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = tmp_path / "plan.json"
    artifact = tmp_path / "artifact.json"
    recovered = tmp_path / "recovered.json"
    assert main(["plan-fixture", "--output", str(plan)]) == 0
    assert main(["inspect", "--plan", str(plan)]) == 0
    assert json.loads(capsys.readouterr().out)["reservation"]["observations"] == 18
    arguments = [
        "--plan",
        str(plan),
        "--journal",
        str(tmp_path / "run.db"),
        "--run-id",
        "cli-test",
    ]
    assert main(["run-fixture", *arguments, "--output", str(artifact)]) == 0
    assert main(["recover", *arguments, "--output", str(recovered)]) == 0
    assert artifact.read_bytes() == recovered.read_bytes()
    receipt = GrandArtifact.model_validate_json(artifact.read_bytes())
    assert (
        main(
            [
                "verify-artifact",
                "--plan",
                str(plan),
                "--artifact",
                str(artifact),
                "--expected-sha256",
                receipt.receipt_sha256,
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["receipt_sha256"] == receipt.receipt_sha256
    )
    assert main(["recover", *arguments, "--output", str(artifact)]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert main(["verify-manifest", "hotpotqa-distractor", "v1.1-candidate"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "blocked"

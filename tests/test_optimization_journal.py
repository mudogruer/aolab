"""Exercise durable optimization checkpoints through their public boundary."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.memory import SQLiteExperimentMemory
from agent_optimizer_lab.optimization.journal import (
    OptimizationJournalError,
    SQLiteOptimizationJournal,
)

_PLAN = "a" * 64
_RESERVATION = Decimal("0.123456789012345678901234567890")


def test_journal_retains_order_and_exact_cost_across_connections(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal.sqlite"
    writer = SQLiteOptimizationJournal(path)
    reader = SQLiteOptimizationJournal(path)

    assert writer.begin("run", _PLAN) is None
    assert reader.get("unknown") is None
    writer.reserve("run", "second-alphabetically", _RESERVATION, 1, 2)
    pending = reader.get("run")
    assert pending is not None
    assert pending.status == "active"
    assert pending.attempts[0].status == "pending"
    assert pending.attempts[0].reservation_usd.as_tuple() == _RESERVATION.as_tuple()
    assert pending.attempts[0].model_calls == 1
    assert pending.attempts[0].tool_calls == 2

    writer.settle("run", "second-alphabetically", {"quality": 0, "cost": "0.1"})
    writer.reserve("run", "first-alphabetically", Decimal(0), 0, 0)
    writer.settle("run", "first-alphabetically", None)
    writer.finish("run", {"stop": "no-improvement"})

    reopened = SQLiteOptimizationJournal(path)
    completed = reopened.begin("run", _PLAN)
    assert completed == reopened.get("run")
    assert completed is not None
    assert completed.status == "finished"
    assert completed.report == {"stop": "no-improvement"}
    assert [row.attempt_id for row in completed.attempts] == [
        "second-alphabetically",
        "first-alphabetically",
    ]
    assert completed.attempts[0].observation == {"quality": 0, "cost": "0.1"}
    assert completed.attempts[1].observation is None
    assert completed.attempts[1].status == "settled"


def test_interrupted_run_rejects_recovery_dispatch_and_plan_changes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal.sqlite"
    writer = SQLiteOptimizationJournal(path)
    writer.begin("run", _PLAN)
    writer.reserve("run", "attempt", _RESERVATION, 1, 2)

    recovered = SQLiteOptimizationJournal(path)
    snapshot = recovered.begin("run", _PLAN)
    assert snapshot is not None
    assert snapshot.status == "active"
    assert snapshot.attempts[0].status == "pending"
    with pytest.raises(ValueError, match="different plan"):
        recovered.begin("run", "b" * 64)
    with pytest.raises(OptimizationJournalError, match="did not claim"):
        recovered.reserve("run", "new-attempt", Decimal(0), 0, 0)
    with pytest.raises(OptimizationJournalError, match="did not claim"):
        recovered.settle("run", "attempt", {"quality": 1})
    with pytest.raises(OptimizationJournalError, match="did not claim"):
        recovered.finish("run", {})
    assert recovered.get("run") == snapshot


def test_transition_errors_keep_existing_evidence(tmp_path: Path) -> None:
    journal = SQLiteOptimizationJournal(tmp_path / "journal.sqlite")
    journal.begin("run", _PLAN)
    journal.reserve("run", "attempt", _RESERVATION, 1, 2)
    with pytest.raises(OptimizationJournalError, match="unresolved"):
        journal.reserve("run", "different-attempt", Decimal(0), 0, 0)
    with pytest.raises(OptimizationJournalError, match="unresolved"):
        journal.finish("run", {})
    with pytest.raises(OptimizationJournalError, match="missing"):
        journal.settle("run", "different-attempt", {})
    with pytest.raises(ValueError, match="finite"):
        journal.settle("run", "attempt", {"latency": float("inf")})
    journal.settle("run", "attempt", {"quality": 0})
    with pytest.raises(OptimizationJournalError, match="duplicate"):
        journal.reserve("run", "attempt", Decimal(0), 0, 0)
    with pytest.raises(OptimizationJournalError, match="settled"):
        journal.settle("run", "attempt", {"quality": 1})
    journal.finish("run", {"completed": True})
    with pytest.raises(OptimizationJournalError, match="did not claim"):
        journal.finish("run", {"completed": False})
    snapshot = journal.get("run")
    assert snapshot is not None
    assert snapshot.attempts[0].observation == {"quality": 0}
    assert snapshot.report == {"completed": True}


def test_two_journal_instances_claim_one_run_once(tmp_path: Path) -> None:
    path = tmp_path / "journal.sqlite"
    first = SQLiteOptimizationJournal(path)
    second = SQLiteOptimizationJournal(path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = [
            pool.submit(journal.begin, "run", _PLAN) for journal in (first, second)
        ]
    assert sum(claim.result() is None for claim in claims) == 1
    assert first.get("run") == second.get("run")


def test_journal_uses_independent_schema_and_detects_corrupt_payload(
    tmp_path: Path,
) -> None:
    path = tmp_path / "research.sqlite"
    SQLiteExperimentMemory(path)
    journal = SQLiteOptimizationJournal(path)
    journal.begin("run", _PLAN)
    journal.reserve("run", "attempt", Decimal(0), 0, 0)
    journal.settle("run", "attempt", {"quality": 0})
    journal.finish("run", {})
    assert SQLiteExperimentMemory(path).get("run", 1) is None

    with sqlite3.connect(path) as database:
        database.execute(
            "UPDATE optimization_attempts SET observation_json = ?",
            ('{"quality":1}',),
        )
    with pytest.raises(OptimizationJournalError, match="digest mismatch"):
        journal.get("run")


def test_journal_rejects_nonpersistent_path_and_unknown_schema(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="persistent path"):
        SQLiteOptimizationJournal(Path(":memory:"))
    path = tmp_path / "journal.sqlite"
    SQLiteOptimizationJournal(path)
    with sqlite3.connect(path) as database:
        database.execute("UPDATE optimization_schema SET version = 2")
    with pytest.raises(OptimizationJournalError, match="schema version"):
        SQLiteOptimizationJournal(path)

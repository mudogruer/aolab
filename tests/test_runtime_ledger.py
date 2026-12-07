"""Verify durable admission, dispatch provenance, and resource accounting."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from agent_optimizer_lab.contracts import MetricResult
from agent_optimizer_lab.control import ModelAccess, input_digest
from agent_optimizer_lab.runtime.ledger import (
    RuntimeAuthorization,
    RuntimeIntent,
    RuntimeLedgerError,
    RuntimeObservation,
    SQLiteExecutionLedger,
)

_NOW = datetime(2026, 11, 29, tzinfo=UTC)
_DEADLINE = _NOW + timedelta(minutes=5)
_INPUT = input_digest({"document": "synthetic"})
_CONFIG = "c" * 64


def _intent(request_id: str = "request", **overrides: object) -> RuntimeIntent:
    return RuntimeIntent.model_validate(
        {
            "project_id": "example",
            "project_version": 1,
            "task_id": "extract",
            "task_version": 1,
            "strategy_id": "baseline",
            "strategy_version": "1",
            "configuration_sha256": _CONFIG,
            "model": ModelAccess(provider_id="offline", model_id="fixture"),
            "request_id": request_id,
            "input_sha256": _INPUT,
            "reservation_usd": Decimal("0.10"),
            "model_calls": 1,
            "tool_calls": 2,
            "deadline": _DEADLINE,
            **overrides,
        }
    )


def _grant(**overrides: object) -> RuntimeAuthorization:
    return RuntimeAuthorization.model_validate(
        {
            "authorization_id": "owner-policy",
            "project_id": "example",
            "project_version": 1,
            "bindings": (_intent().binding,),
            "expires_at": _DEADLINE,
            "max_requests": 5,
            "max_model_calls": 5,
            "max_tool_calls": 10,
            "max_cost_usd": Decimal("0.50"),
            **overrides,
        }
    )


def _ledger(tmp_path: Path, **overrides: object) -> SQLiteExecutionLedger:
    ledger = SQLiteExecutionLedger(tmp_path / "runtime.sqlite", now=lambda: _NOW)
    ledger.register_authorization(_grant(**overrides))
    return ledger


def _observe(
    ledger: SQLiteExecutionLedger,
    *,
    request_id: str = "request",
    status: str = "success",
    metrics: MetricResult,
) -> RuntimeObservation:
    dispatch = ledger.begin_dispatch(
        "example", request_id, actual_input_sha256=_INPUT, effective_timeout_seconds=5
    )
    assert dispatch.dispatch_sha256 is not None
    ledger.note_response("example", request_id)
    observation = RuntimeObservation.model_validate(
        {
            "dispatch_sha256": dispatch.dispatch_sha256,
            "status": status,
            "metrics": metrics,
            "output_valid": True if status == "success" else None,
        }
    )
    ledger.record_observation("example", request_id, observation)
    return observation


def test_scoped_runtime_grant_settles_multiple_requests(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    for request_id in ("first", "second"):
        admission = ledger.admit("owner-policy", _intent(request_id))
        assert admission.created
        assert admission.attempt.state == "admitted"
        assert ledger.check_ready("example", request_id) == admission.attempt
        observation = _observe(
            ledger,
            request_id=request_id,
            metrics=MetricResult(cost_usd=Decimal("0.08"), model_calls=1, tool_calls=1),
        )
        assert ledger.get("example", request_id).state == "observation_stored"
        settled = ledger.settle("example", request_id)
        assert settled.observation == observation
        assert ledger.settle("example", request_id) == settled

    usage = ledger.authorization_usage("owner-policy")
    assert usage is not None
    assert (usage.requests_used, usage.cost_usd) == (2, Decimal("0.16"))
    assert (usage.model_calls, usage.tool_calls) == (2, 2)
    assert not usage.blocked
    assert [event.event for event in ledger.audit("example", "first")] == [
        "admitted",
        "potentially-dispatched",
        "response-observed",
        "observation-stored",
        "settled",
    ]
    assert ledger.audit("unrelated") == ()


def test_concurrent_retry_admits_same_intent_once(tmp_path: Path) -> None:
    first = _ledger(tmp_path)
    other = SQLiteExecutionLedger(tmp_path / "runtime.sqlite", now=lambda: _NOW)
    intent = _intent(
        evidence_refs=(("run", 1),), decision_reasons=("preserve-baseline",)
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(ledger.admit, "owner-policy", intent)
            for ledger in (first, other)
        ]
    assert sum(future.result().created for future in futures) == 1
    usage = first.authorization_usage("owner-policy")
    assert usage is not None and usage.requests_used == 1
    with pytest.raises(RuntimeLedgerError, match="request-identity-conflict"):
        first.admit("owner-policy", _intent(input_sha256="1" * 64))


def test_atomic_budget_race_keeps_exact_decimal_and_project_scope(
    tmp_path: Path,
) -> None:
    first = _ledger(tmp_path, max_cost_usd=Decimal("0.2"))
    other = SQLiteExecutionLedger(tmp_path / "runtime.sqlite", now=lambda: _NOW)
    reservation = Decimal("0.100000000000000000000000000001")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                ledger.admit, "owner-policy", _intent(key, reservation_usd=reservation)
            )
            for key, ledger in (("first", first), ("second", other))
        ]
    created = 0
    for future in futures:
        try:
            created += future.result().created
        except RuntimeLedgerError as exc:
            assert exc.code == "authorization-quota-exhausted"
    assert created == 1
    usage = first.authorization_usage("owner-policy")
    assert usage is not None and usage.cost_usd == reservation
    with pytest.raises(RuntimeLedgerError, match="intent-out-of-scope"):
        first.admit("owner-policy", _intent(project_id="unrelated"))
    with pytest.raises(RuntimeLedgerError, match="intent-out-of-scope"):
        first.admit(
            "owner-policy", _intent(model={"provider_id": "a", "model_id": "b"})
        )


@pytest.mark.parametrize(
    "grant_limit", [{"max_requests": 1}, {"max_model_calls": 1}, {"max_tool_calls": 2}]
)
def test_each_count_quota_is_independently_reserved(
    tmp_path: Path, grant_limit: dict[str, int]
) -> None:
    ledger = _ledger(tmp_path, **grant_limit)
    ledger.admit("owner-policy", _intent("first"))
    with pytest.raises(RuntimeLedgerError, match="authorization-quota-exhausted"):
        ledger.admit("owner-policy", _intent("second"))
    assert ledger.get("example", "second") is None


def test_research_claim_binds_one_exact_intent_and_survives_restart(
    tmp_path: Path,
) -> None:
    intent = _intent(mode="research")
    ledger = _ledger(
        tmp_path, mode="research", intent_sha256=intent.digest, max_requests=1
    )
    with pytest.raises(RuntimeLedgerError, match="intent-out-of-scope"):
        ledger.admit("owner-policy", _intent())
    with pytest.raises(RuntimeLedgerError, match="research-intent-mismatch"):
        ledger.admit("owner-policy", _intent("other-request", mode="research"))
    assert ledger.admit("owner-policy", intent).created

    recovered = SQLiteExecutionLedger(tmp_path / "runtime.sqlite", now=lambda: _NOW)
    assert not recovered.admit("owner-policy", intent).created
    with pytest.raises(RuntimeLedgerError, match="execution-dispatch-not-claimed"):
        recovered.check_ready("example", "request")
    assert recovered.cancel("example", "request").state == "cancelled"
    usage = recovered.authorization_usage("owner-policy")
    assert usage is not None and usage.requests_used == 1 and usage.cost_usd == 0
    assert not recovered.admit("owner-policy", intent).created


def test_dispatch_binds_input_checks_deadlines_and_revocation(tmp_path: Path) -> None:
    now = [_NOW]
    ledger = SQLiteExecutionLedger(tmp_path / "runtime.sqlite", now=lambda: now[0])
    ledger.register_authorization(_grant())
    ledger.admit("owner-policy", _intent("first"))
    with pytest.raises(RuntimeLedgerError, match="dispatch-input-mismatch"):
        ledger.begin_dispatch(
            "example",
            "first",
            actual_input_sha256="b" * 64,
            effective_timeout_seconds=5,
        )
    with pytest.raises(RuntimeLedgerError, match="dispatch-timeout-invalid"):
        ledger.begin_dispatch(
            "example",
            "first",
            actual_input_sha256=_INPUT,
            effective_timeout_seconds=float("inf"),
        )

    def reject_revoked_strategy(_connection: sqlite3.Connection) -> None:
        raise RuntimeLedgerError("strategy-revoked")

    with pytest.raises(RuntimeLedgerError, match="strategy-revoked"):
        ledger.check_ready("example", "first", validate=reject_revoked_strategy)
    assert ledger.get("example", "first").state == "admitted"
    now[0] = _DEADLINE - timedelta(seconds=1)
    assert (
        ledger.begin_dispatch(
            "example", "first", actual_input_sha256=_INPUT, effective_timeout_seconds=5
        ).effective_timeout_seconds
        == 1
    )
    ledger.admit("owner-policy", _intent("second"))
    now[0] = _DEADLINE
    with pytest.raises(RuntimeLedgerError, match="execution-deadline-expired"):
        ledger.check_ready("example", "second")
    now[0] = _NOW
    ledger.revoke_authorization("owner-policy")
    with pytest.raises(RuntimeLedgerError, match="authorization-revoked"):
        ledger.check_ready("example", "second")
    with pytest.raises(RuntimeLedgerError, match="authorization-revoked"):
        ledger.admit("owner-policy", _intent("third"))


def test_unknown_usage_and_timeout_keep_conservative_reserve(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.admit("owner-policy", _intent("first"))
    _observe(
        ledger,
        request_id="first",
        metrics=MetricResult(cost_usd=None, model_calls=None, tool_calls=1),
    )
    ledger.settle("example", "first")
    ledger.admit("owner-policy", _intent("second"))
    _observe(
        ledger,
        request_id="second",
        status="timeout",
        metrics=MetricResult(cost_usd=Decimal(0), model_calls=0, tool_calls=0),
    )
    ledger.settle("example", "second")
    usage = ledger.authorization_usage("owner-policy")
    assert usage is not None
    assert (usage.cost_usd, usage.model_calls, usage.tool_calls) == (
        Decimal("0.20"),
        2,
        3,
    )


def test_accounting_breach_preserves_actual_and_blocks_admission(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    ledger.admit("owner-policy", _intent())
    _observe(ledger, metrics=MetricResult(cost_usd=Decimal("0.11"), tool_calls=3))
    ledger.settle("example", "request")
    usage = ledger.authorization_usage("owner-policy")
    assert usage is not None and usage.blocked
    assert (usage.cost_usd, usage.tool_calls) == (Decimal("0.11"), 3)
    with pytest.raises(RuntimeLedgerError, match="authorization-accounting-breach"):
        ledger.admit("owner-policy", _intent("next"))
    assert "accounting-breach" in [event.event for event in ledger.audit("example")]


def test_post_dispatch_cancellation_retains_uncertain_charges(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.admit("owner-policy", _intent())
    ledger.begin_dispatch(
        "example", "request", actual_input_sha256=_INPUT, effective_timeout_seconds=5
    )
    recovered = SQLiteExecutionLedger(tmp_path / "runtime.sqlite", now=lambda: _NOW)
    attempt = recovered.cancel("example", "request")
    assert attempt.cancel_requested and attempt.state == "potentially_dispatched"
    assert recovered.mark_uncertain("example", "request").state == "uncertain"
    usage = recovered.authorization_usage("owner-policy")
    assert usage is not None and usage.cost_usd == Decimal("0.10")
    with pytest.raises(RuntimeLedgerError, match="execution-transition-refused"):
        recovered.note_response("example", "request")


def test_recovers_stored_observation_and_artifact_without_dispatch(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    ledger.admit("owner-policy", _intent())
    observation = _observe(
        ledger, metrics=MetricResult(cost_usd=Decimal(0), model_calls=0, tool_calls=0)
    )
    reopened = SQLiteExecutionLedger(tmp_path / "runtime.sqlite", now=lambda: _NOW)
    attempt = reopened.settle("example", "request")
    assert attempt.observation == observation
    assert reopened.record_artifact("example", "request").artifact_state == "failed"
    published = reopened.record_artifact("example", "request", sha256="2" * 64)
    assert published.artifact_state == "published"
    assert published.artifact_sha256 == "2" * 64
    with pytest.raises(RuntimeLedgerError, match="artifact-identity-conflict"):
        reopened.record_artifact("example", "request", sha256="3" * 64)
    assert reopened.get("example", "request") == published


def test_failed_observation_write_keeps_prior_stage_and_reservation(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    ledger.admit("owner-policy", _intent())
    attempt = ledger.begin_dispatch(
        "example", "request", actual_input_sha256=_INPUT, effective_timeout_seconds=5
    )
    assert attempt.dispatch_sha256 is not None
    ledger.note_response("example", "request")
    with sqlite3.connect(tmp_path / "runtime.sqlite") as connection:
        connection.execute("""CREATE TRIGGER refuse_observation
            BEFORE UPDATE ON runtime_attempts
            BEGIN SELECT RAISE(ABORT, 'simulated write error'); END""")
    observation = RuntimeObservation(
        dispatch_sha256=attempt.dispatch_sha256,
        status="success",
        metrics=MetricResult(cost_usd=Decimal(0), model_calls=0, tool_calls=0),
        output_valid=True,
    )
    with pytest.raises(RuntimeLedgerError, match="ledger-unavailable"):
        ledger.record_observation("example", "request", observation)
    status = ledger.get("example", "request")
    assert status is not None and status.state == "response_observed"
    assert status.observation is None
    usage = ledger.authorization_usage("owner-policy")
    assert usage is not None and usage.cost_usd == Decimal("0.10")
    with pytest.raises(RuntimeLedgerError, match="execution-transition-refused"):
        ledger.settle("example", "request")


def test_ledger_rejects_invalid_accounting_and_detects_changed_receipt(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    for cost in ("NaN", "Infinity", "-0.1"):
        with pytest.raises(ValueError, match="non-negative finite"):
            _intent(reservation_usd=cost)
    ledger.admit("owner-policy", _intent())
    with sqlite3.connect(tmp_path / "runtime.sqlite") as connection:
        connection.execute("UPDATE runtime_attempts SET snapshot_json = '{}'")
    with pytest.raises(RuntimeLedgerError, match="ledger-integrity-error"):
        ledger.get("example", "request")

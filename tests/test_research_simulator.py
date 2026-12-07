"""Adversarial checks for the bounded synthetic search."""

from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.research import _add_reservation
from agent_optimizer_lab.research.demo import ECONOMICAL, FRESHNESS, LIMITS, START
from agent_optimizer_lab.research.h007 import EpisodePlan, run_h007
from agent_optimizer_lab.research.replay import Corpus, Opportunity
from agent_optimizer_lab.research.simulator import (
    Candidate,
    Parameter,
    SearchLimits,
    SyntheticEnvironment,
    SyntheticObservation,
    simulate,
)


def _candidate(name: str, mode: str, reservation: str = "1") -> Candidate:
    return Candidate(
        candidate_id=name,
        version="v1",
        reservation_usd=Decimal(reservation),
        parameters=(Parameter(key="mode", value=mode),),
    )


def _row(
    candidate: Candidate, quality: float | None, cost: str | None, latency: float | None
):
    return SyntheticObservation(
        configuration_sha256=candidate.configuration_sha256,
        quality=quality,
        cost_usd=cost,
        latency_ms=latency,
    )


def _limits(**overrides) -> SearchLimits:
    data = {
        "max_iterations": 4,
        "max_candidates": 4,
        "budget_usd": "4",
        "repeated_failure_limit": 2,
        "min_quality": 0.8,
    }
    return SearchLimits.model_validate(data | overrides)


@pytest.mark.parametrize(
    ("limit", "reason"),
    [
        ({"max_iterations": 1}, "iteration-limit"),
        ({"max_candidates": 1}, "candidate-limit"),
    ],
)
def test_search_stops_at_configured_caps(limit, reason):
    a, b = _candidate("a", "compact"), _candidate("b", "full")
    env = SyntheticEnvironment(environment_id="test", observations=())
    result = simulate((b, a), env, _limits(**limit))
    assert result.stop == reason
    assert result.attempted == result.candidates_considered == 1
    assert result.trace[0].candidate == a
    assert result.trace[0].verdict == "unavailable"
    assert not result.pareto_front
    assert result.proposal is None


def test_unknown_usage_keeps_reservation_and_budget_refuses_later_candidate():
    a, b = _candidate("a", "unknown"), _candidate("b", "full")
    env = SyntheticEnvironment(
        environment_id="test", observations=(_row(b, 0.9, "1", 5),)
    )
    result = simulate((a, b), env, _limits(budget_usd="1"))
    assert [row.verdict for row in result.trace] == ["unavailable", "over-budget"]
    assert result.reserved_total_usd == Decimal(1)
    assert result.attempted == 1
    assert not result.pareto_front
    assert result.stop == "budget-exhausted"


def test_repeated_failures_and_under_reserved_cost_have_distinct_stops():
    a, b, c = tuple(_candidate(key, key) for key in "abc")
    env = SyntheticEnvironment(
        environment_id="test",
        observations=(
            _row(a, 0.4, "1", 3),
            _row(b, 0.4, "1", 3),
            _row(c, 0.99, "1", 2),
        ),
    )
    result = simulate((a, b, c), env, _limits())
    assert result.attempted == 2
    assert result.stop == "repeated-failure"
    assert all(row.verdict == "quality-failure" for row in result.trace)
    overrun = SyntheticEnvironment(
        environment_id="test", observations=(_row(a, 0.99, "2", 3),)
    )
    breached = simulate((a, b), overrun, _limits())
    assert breached.attempted == 1
    assert breached.stop == "reservation-exceeded"
    assert breached.proposal is None


def test_pareto_front_is_deterministic_and_excludes_dominated_and_incomplete():
    a, b, c, d, e = (
        _candidate("a", "a"),
        _candidate("b", "b"),
        _candidate("c", "c"),
        _candidate("d", "d"),
        _candidate("e", "a"),
    )
    obs = (
        _row(a, 0.9, ".3", 4),
        _row(b, 0.95, ".4", 6),
        _row(c, 0.85, ".4", 5),
        _row(d, 0.99, ".1", None),
    )
    env = SyntheticEnvironment(environment_id="test", observations=obs)
    result = simulate((a, b, c, d, e), env, _limits())
    assert result == simulate((e, d, c, b, a), env, _limits())
    assert result.duplicate_configurations == 1
    assert result.trace[-1].verdict == "unavailable"
    assert result.pareto_front == (b, a)
    assert result.proposal == b
    assert result.source == "synthetic"
    with pytest.raises(ValueError, match="identical reservations"):
        simulate(
            (a, e.model_copy(update={"reservation_usd": Decimal("0")})), env, _limits()
        )
    with pytest.raises(ValueError, match="duplicate candidate identity"):
        simulate((a, a), env, _limits())


def test_synthetic_results_cannot_relabel_or_execute_code_or_apply_promotions():
    candidate = _candidate("a", "compact")
    row = _row(candidate, 0.99, ".3", 4)
    env = SyntheticEnvironment(environment_id="test", observations=(row,))
    with pytest.raises(ValidationError):
        simulate(
            (candidate,), env.model_copy(update={"source": "empirical"}), _limits()
        )
    with pytest.raises(ValidationError):
        SyntheticObservation.model_validate(
            row.model_copy(update={"source": "recorded"})
        )
    with pytest.raises(ValidationError):
        Parameter(key="mode", value="evaluate()")
    with pytest.raises(ValidationError):
        Candidate.model_validate({**candidate.model_dump(), "promote": True})
    result = simulate((candidate,), env, _limits())
    assert result.trace[0].observation.source == "synthetic"
    assert not hasattr(result, "promote")


@pytest.mark.parametrize(
    ("reservations", "budget", "admitted", "reserved_total"),
    [
        (("0.5", "0.5"), "1", 2, "1"),
        (("0.5", "0.5000000000000000000000000001"), "1", 1, "0.5"),
        (
            ("0.5000000000000000000000000001", "0.5000000000000000000000000001"),
            "1",
            1,
            "0.5000000000000000000000000001",
        ),
        (("0", "0"), "0", 2, "0"),
        (("0.10", "0.2", "0.3", "0.40"), "1", 4, "1"),
        (
            ("0.1000000000000000000000000001", "0.2", "0.3", "0.4"),
            "1",
            3,
            "0.6000000000000000000000000001",
        ),
    ],
)
def test_research_budget_admission_is_exact_in_both_runners(
    reservations,
    budget,
    admitted,
    reserved_total,
):
    candidates = tuple(
        _candidate(f"candidate-{i}", f"mode-{i}", amount)
        for i, amount in enumerate(reservations)
    )
    corpus = Corpus(
        study_id="budget-regression",
        source="synthetic",
        opportunities=tuple(
            Opportunity(
                opportunity_id=f"budget-{i}",
                case_sha256=f"{i:064x}",
                split="development",
                decision_at=START,
                alternatives=(
                    ECONOMICAL.model_copy(update={"reserved_cost_usd": amount}),
                ),
            )
            for i, amount in enumerate(reservations)
        ),
        observations=(),
    )
    plan = EpisodePlan(
        split="development",
        constraints=LIMITS.model_copy(update={"max_cost_usd": None}),
        freshness=FRESHNESS,
        budget_usd=budget,
        max_experiments=len(candidates),
    )
    with localcontext() as caller:
        caller.prec = 3
        report = simulate(
            candidates,
            SyntheticEnvironment(environment_id="budget", observations=()),
            _limits(budget_usd=budget),
        )
        episode = run_h007(corpus, plan)
        assert caller.prec == 3
    assert report.attempted == admitted
    assert report.reserved_total_usd == Decimal(reserved_total)
    assert (
        sum(step.verdict == "over-budget" for step in report.trace)
        == len(candidates) - admitted
    )
    for arm in episode.arms:
        assert arm.summary.selections == admitted
        assert arm.steps[-1].reserved_usd == Decimal(reserved_total)
        assert (
            sum(step.reason == "budget-abstention" for step in arm.steps)
            == len(candidates) - admitted
        )


def test_reservation_sums_reject_unsupported_precision_and_inexact_underflow():
    with pytest.raises(ValueError, match="supported decimal precision"):
        _add_reservation(Decimal("1"), Decimal("1e-2000000"))
    with pytest.raises(ValueError, match="represented exactly"):
        _add_reservation(Decimal("1e-2000000"), Decimal("1e-2000000"))

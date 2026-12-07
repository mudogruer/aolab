"""Run the synthetic H007/H008 research workflow without executing any strategy."""

import argparse
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from agent_optimizer_lab.contracts import MetricResult
from agent_optimizer_lab.memory import (
    EvidenceScope,
    EvidenceSignal,
    ExperimentRecord,
    ObservedMetrics,
    SQLiteExperimentMemory,
)
from agent_optimizer_lab.research import ResearchModel
from agent_optimizer_lab.research.h007 import (
    EpisodePlan,
    EpisodeResult,
    Feedback,
    _study_measurements,
    run_h007,
)
from agent_optimizer_lab.research.h008 import DecisionStudy, DecisionStudyPlan, run_h008
from agent_optimizer_lab.research.lifecycle import (
    EvidenceEntry,
    EvidenceTarget,
    Freshness,
    History,
    IntegrityCheck,
    Receipt,
    StrategyIdentity,
    StudyMembership,
)
from agent_optimizer_lab.research.replay import (
    Alternative,
    Constraints,
    Corpus,
    CorpusCustody,
    Decision,
    Observation,
    Opportunity,
    ReplayPlan,
    ReplayResult,
    Split,
    compare_policies,
)
from agent_optimizer_lab.research.retrieval import (
    EvidenceCustody,
    Retrieval,
    RetrievalLimits,
    read_history,
    record_ref,
    retrieve,
)
from agent_optimizer_lab.research.simulator import (
    Candidate,
    Parameter,
    SearchLimits,
    SearchResult,
    SyntheticEnvironment,
    SyntheticObservation,
    simulate,
)

START = datetime(2027, 1, 1, tzinfo=UTC)
FRESHNESS = Freshness(observation_days=14, verification_days=14)
LIMITS = Constraints(min_quality=0.8, max_cost_usd=Decimal("0.5"), max_model_calls=2)


def _alternative(name: str, config: str, cost: str) -> Alternative:
    return Alternative(
        target=EvidenceTarget(
            strategy=StrategyIdentity(
                strategy_id=name, version="v1", configuration_sha256=config * 64
            ),
            scope=EvidenceScope(
                scope="synthetic-lab",
                task_family="classified-task",
                dataset_id="fixture-dataset",
                dataset_revision="v1",
                dataset_sha256="d" * 64,
                configuration_sha256=config * 64,
                provider_id="fixture",
                model_id=name,
            ),
            evaluator_sha256="e" * 64,
        ),
        reserved_cost_usd=Decimal(cost),
    )


ECONOMICAL = _alternative("economical", "a", "0.2")
STANDARD = _alternative("standard", "b", "0.4")
EXPLORATORY = _alternative("exploratory", "c", "0.3")


def evidence_fixture(
    name: str,
    target: EvidenceTarget,
    quality: float,
    observed_at: datetime,
    available_at: datetime,
) -> tuple[ExperimentRecord, Receipt]:
    """Construct explicitly synthetic evidence for an engineering scenario."""
    passed = quality >= 0.8
    record = ExperimentRecord(
        experiment_id=name,
        version=1,
        observed_on=observed_at.astimezone(UTC).date(),
        hypothesis="Synthetic engineering fixture. No provider execution.",
        scope=target.scope,
        strategy_id=target.strategy.strategy_id,
        strategy_version=target.strategy.version,
        baseline_strategy_id="standard",
        evaluation_protocol_id="fixture-evaluator",
        evaluation_protocol_sha256=target.evaluator_sha256,
        metrics=ObservedMetrics(
            evaluated=1,
            passed=int(passed),
            quality_lower_bound=quality if passed else None,
        ),
        outcome="PASS" if passed else "FAIL",
        source="synthetic",
        strength="synthetic",
        limitations=("synthetic-only",),
    )
    receipt = Receipt(
        ref=record_ref(record),
        observed_at=observed_at,
        available_at=available_at,
        checks=(IntegrityCheck(checked_at=available_at, status="verified"),),
    )
    return record, receipt


def corpus_fixture() -> Corpus:
    """The fixture contains ties, reversals, low quality and genuinely absent cells."""
    matrix: tuple[tuple[str, Split, float, float, int], ...] = (
        ("dev-one", "development", 0.95, 0.95, 5),
        ("dev-two", "development", 0.30, 0.85, 5),
        ("first", "held-out", 0.30, 0.85, 15),
        ("second", "held-out", 0.35, 0.90, 5),
        ("third", "held-out", 0.95, 0.95, 5),
        ("fourth", "held-out", 0.40, 0.35, 5),
    )
    cases, observations = [], []
    for index, (name, split, low, high, delay) in enumerate(matrix):
        stamp = START + timedelta(minutes=index * 10)
        offers = (
            (ECONOMICAL, STANDARD, EXPLORATORY)
            if name == "second"
            else (ECONOMICAL, STANDARD)
        )
        cases.append(
            Opportunity(
                opportunity_id=name,
                case_sha256=hashlib.sha256(f"fixture-case:{name}".encode()).hexdigest(),
                split=split,
                decision_at=stamp,
                alternatives=offers,
            )
        )
        for option, score in zip((ECONOMICAL, STANDARD), (low, high), strict=True):
            finish = stamp + timedelta(minutes=1)
            release = stamp + timedelta(minutes=delay)
            observations.append(
                Observation(
                    opportunity_id=name,
                    action=option.action,
                    source="synthetic",
                    observed_at=finish,
                    available_at=release,
                    quality=score,
                    usage=MetricResult(
                        cost_usd=option.reserved_cost_usd,
                        latency_ms=15 if option == ECONOMICAL else 30,
                        model_calls=1,
                    ),
                )
            )
    return Corpus(
        study_id="synthetic-case-matrix",
        source="synthetic",
        opportunities=tuple(cases),
        observations=tuple(observations),
    )


def study_fixture(
    corpus: Corpus, database: Path
) -> tuple[tuple[Feedback, ...], EvidenceCustody]:
    """Build a synthetic-only release register from the scenario's observation table."""
    if corpus.source != "synthetic":
        raise ValueError("study fixtures only accept synthetic observations")
    memory = SQLiteExperimentMemory(database)
    cases = {case.opportunity_id: case for case in corpus.opportunities}
    feedback = []
    for row in corpus.observations:
        case = cases[row.opportunity_id]
        target = next(
            opt.target for opt in case.alternatives if opt.action == row.action
        )
        # Fixtures only. A historical run must come from independently held records.
        record, receipt = evidence_fixture(
            f"{case.opportunity_id}-{row.action.strategy_id}",
            target,
            row.quality if row.quality is not None else 0.0,
            row.observed_at,
            row.available_at,
        )
        outcome, metrics = _study_measurements(row, LIMITS)
        record = ExperimentRecord.model_validate(
            {
                **record.model_dump(),
                "metrics": metrics,
                "outcome": outcome,
            }
        )
        receipt = Receipt.model_validate(
            {
                **receipt.model_dump(),
                "ref": record_ref(record),
                "membership": StudyMembership(
                    study_id=corpus.study_id,
                    split=case.split,
                    opportunity_id=case.opportunity_id,
                    case_sha256=case.case_sha256,
                    observation_sha256=row.digest,
                ),
            }
        )
        memory.insert(record)
        feedback.append(
            Feedback(
                opportunity_id=case.opportunity_id,
                entry=EvidenceEntry(
                    receipt=receipt, signal=EvidenceSignal.from_record(record)
                ),
            )
        )
    return tuple(feedback), EvidenceCustody(
        memory,
        receipts=tuple(item.entry.receipt for item in feedback),
    )


def _retrieval_fixture(database: Path) -> tuple[History, EvidenceCustody]:
    memory = SQLiteExperimentMemory(database)
    scope = ECONOMICAL.target.scope.model_copy(
        update={
            "dataset_id": "related-fixture",
            "dataset_sha256": "f" * 64,
        }
    )
    related = ECONOMICAL.target.model_copy(update={"scope": scope})
    receipts = []
    for name, target, score, days in (
        ("seed-economical", ECONOMICAL.target, 0.95, 30),
        ("seed-standard", STANDARD.target, 0.90, 5),
        ("related-pass", related, 0.90, 8),
        ("related-fail", related, 0.20, 7),
    ):
        time = START - timedelta(days=days)
        record, receipt = evidence_fixture(name, target, score, time, time)
        memory.insert(record)
        receipts.append(receipt)
    custody = EvidenceCustody(memory, receipts=tuple(receipts))
    return read_history(custody, task_family=scope.task_family), custody


@dataclass(frozen=True)
class FixedPolicy:
    action: StrategyIdentity

    def choose(self, opportunity: Opportunity) -> Decision:
        return Decision(
            action=self.action
            if any(option.action == self.action for option in opportunity.alternatives)
            else None
        )


class DemoArtifact(ResearchModel):
    source: Literal["synthetic"] = "synthetic"
    retrieval: Retrieval
    replay: ReplayResult
    h007: EpisodeResult
    h008: DecisionStudy
    simulator: SearchResult


def _search() -> SearchResult:
    candidates = tuple(
        Candidate(
            candidate_id=name,
            version="v1",
            parameters=(Parameter(key="mode", value=name),),
            reservation_usd=Decimal(cost),
        )
        for name, cost in (("compact", "0.1"), ("full", "0.3"), ("unknown", "0.2"))
    )
    compact, full, _ = candidates
    environment = SyntheticEnvironment(
        environment_id="engineering-fixture",
        observations=(
            SyntheticObservation(
                configuration_sha256=compact.configuration_sha256,
                quality=0.9,
                cost_usd=Decimal("0.1"),
                latency_ms=5,
            ),
            SyntheticObservation(
                configuration_sha256=full.configuration_sha256,
                quality=0.98,
                cost_usd=Decimal("0.3"),
                latency_ms=12,
            ),
        ),
    )
    return simulate(
        candidates,
        environment,
        SearchLimits(
            max_iterations=3,
            max_candidates=3,
            budget_usd=Decimal("0.6"),
            repeated_failure_limit=2,
            min_quality=0.8,
        ),
    )


def demonstrate() -> DemoArtifact:
    corpus = corpus_fixture()
    custody = CorpusCustody(corpus)
    with TemporaryDirectory(prefix="aolab-research-") as directory:
        retrieval_history, retrieval_custody = _retrieval_fixture(
            Path(directory) / "synthetic-memory.sqlite"
        )
        feedback, evidence_custody = study_fixture(
            corpus, Path(directory) / "synthetic-study.sqlite"
        )
        seed = History(
            entries=tuple(
                item.entry for item in feedback if item.opportunity_id == "dev-one"
            )
        )
        return DemoArtifact(
            retrieval=retrieve(
                retrieval_history,
                ECONOMICAL.target,
                at=START,
                freshness=FRESHNESS,
                limits=RetrievalLimits(min_quality=0.8),
                custody=retrieval_custody,
            ),
            replay=compare_policies(
                corpus,
                ReplayPlan(
                    baseline_id="fixed-economical",
                    candidate_id="fixed-exploratory",
                    split="held-out",
                    constraints=LIMITS,
                ),
                baseline=FixedPolicy(ECONOMICAL.action),
                candidate=FixedPolicy(EXPLORATORY.action),
            ),
            h007=run_h007(
                corpus,
                EpisodePlan(
                    split="held-out",
                    constraints=LIMITS,
                    freshness=FRESHNESS,
                    budget_usd=Decimal("1.2"),
                    max_experiments=4,
                ),
                seed=seed,
                feedback=feedback,
                custody=custody,
                evidence_custody=evidence_custody,
            ),
            h008=run_h008(
                corpus,
                DecisionStudyPlan(
                    split="held-out",
                    standard=STANDARD.action,
                    economical=ECONOMICAL.action,
                    constraints=LIMITS,
                    freshness=FRESHNESS,
                ),
                history=seed,
                custody=custody,
                evidence_custody=evidence_custody,
            ),
            simulator=_search(),
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write to a new JSON file")
    args = parser.parse_args(argv)
    report = demonstrate().model_dump_json(indent=2)
    if args.output is None:
        print(report)
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(report + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

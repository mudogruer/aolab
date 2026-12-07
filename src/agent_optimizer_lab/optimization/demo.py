"""Exercise the optimizer with fictional development cases and local adapters."""

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    ExecutionResult,
    JsonValue,
    MetricResult,
)
from agent_optimizer_lab.control import (
    ControlPolicy,
    ExecutionApproval,
    ExecutionIntent,
    ModelAccess,
)
from agent_optimizer_lab.decision import (
    DecisionTask,
    StrategyOption,
    configuration_digest,
)
from agent_optimizer_lab.memory import SQLiteExperimentMemory
from agent_optimizer_lab.optimization.candidates import (
    CandidateGenerator,
    CandidateProposal,
    ConfigurationRegistry,
    GenerationContext,
    RegisteredConfiguration,
)
from agent_optimizer_lab.optimization.diagnosis import DiagnosisLimits
from agent_optimizer_lab.optimization.journal import SQLiteOptimizationJournal
from agent_optimizer_lab.optimization.selection import SelectionPolicy
from agent_optimizer_lab.optimization.workflow import (
    OfflineOptimizer,
    OptimizationLimits,
    OptimizationPlan,
    OptimizationReport,
    development_suite_digest,
)
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.workflow import OfflineStrategy, exact_match_policy_digest

_FIXTURE_TIME = datetime(2026, 1, 1, tzinfo=UTC)
_CASE_RESERVATION = Decimal("0.001")
_COST_GOAL = Decimal("0.00015")
type _FixtureVariant = Literal["standard", "compact", "over-pruned", "minimal"]


@dataclass(frozen=True)
class _Prompt:
    prompt_id: _FixtureVariant

    def render(self, *, input_data: JsonValue) -> JsonValue:
        if not isinstance(input_data, dict) or not isinstance(
            token := input_data.get("token"), str
        ):
            raise ValueError("the fixture requires a text token")
        if self.prompt_id == "standard":
            return {
                "token": token,
                "instructions": "In this synthetic normalization task, trim whitespace "
                "and return the token with all letters in lowercase. "
                "Return a normalized token only. It has no surrounding whitespace "
                "and uses lowercase letters throughout.",
            }
        if self.prompt_id == "compact":
            return {"token": token, "instructions": "Trim and lowercase."}
        if self.prompt_id == "over-pruned":
            return {"token": token.strip()[:2]}
        return {"token": token}


class _LocalAdapter:
    """Emit simulated usage proportional to serialized input length."""

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        if (
            not isinstance(input_data, dict)
            or not set(input_data) <= {"token", "instructions"}
            or not isinstance(token := input_data.get("token"), str)
        ):
            raise ValueError("the fixture received an unexpected payload")
        units = len(json.dumps(input_data, sort_keys=True))
        return ExecutionResult(
            case_id=case_id,
            status="success",
            output={"normalized": token.strip().lower()},
            metrics=MetricResult(
                latency_ms=units,
                input_tokens=units,
                output_tokens=2,
                model_calls=1,
                tool_calls=0,
                cost_usd=Decimal("0.000001") * units,
            ),
        )


class _FixtureGenerator:
    """Use the most recent improvement and its evidence to refine the prompt."""

    def generate(
        self, context: GenerationContext, *, limit: int
    ) -> tuple[CandidateProposal, ...]:
        ideas: tuple[tuple[str, str], ...]
        if context.parent_strategy_id == "standard":
            ideas = (
                ("unknown", "Try an unregistered configuration."),
                ("compact", "A short instruction can preserve normalization quality."),
                ("compact", "Repeating a proposal produces the same configuration."),
                (
                    "over-pruned",
                    "Restricting the token prefix may remove excess input.",
                ),
            )
        elif (
            context.parent_strategy_id == "compact"
            and context.parent_candidate_id is not None
            and context.evidence_refs
        ):
            ideas = (("minimal", "The compact result justifies testing a bare token."),)
        else:
            ideas = ()
        return tuple(
            CandidateProposal(
                strategy_id=identity,
                generator_id="normalization-fixture",
                hypothesis=hypothesis,
                predicted_benefits=("Fewer synthetic input units.",),
                risks=("Removing meaningful input may lower exact-match quality.",),
            )
            for identity, hypothesis in ideas[:limit]
        )


@dataclass(frozen=True)
class _Demo:
    plan: OptimizationPlan
    policy: ControlPolicy
    cases: tuple[BenchmarkCase, ...]
    registry: ConfigurationRegistry
    strategies: tuple[OfflineStrategy, ...]
    journal: SQLiteOptimizationJournal
    memory: SQLiteExperimentMemory

    def approve(self, intent: ExecutionIntent, deadline: datetime) -> ExecutionApproval:
        return ExecutionApproval(
            approval_id=f"fixture-{intent.digest}",
            policy_version=self.policy.version,
            intent_sha256=intent.digest,
            expires_at=deadline,
        )

    def run(
        self,
        generator: CandidateGenerator | None = None,
        *,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> OptimizationReport:
        return OfflineOptimizer(
            journal=self.journal,
            memory=self.memory,
            policy=self.policy,
            registry=self.registry,
            strategies=self.strategies,
            now=lambda: _FIXTURE_TIME,
        ).run(
            self.plan,
            self.cases,
            generator if generator is not None else _FixtureGenerator(),
            approve=self.approve,
            cancelled=cancelled,
        )


def _demo(
    state_dir: Path,
    run_id: str,
    *,
    journal: SQLiteOptimizationJournal | None = None,
    memory: SQLiteExperimentMemory | None = None,
) -> _Demo:
    if journal is None or memory is None:
        state_dir.mkdir(parents=True, exist_ok=True)
    identity = ModelAccess(provider_id="offline-fixture", model_id="normalizer")
    profile = ModelProfile.model_validate(
        {
            **identity.model_dump(),
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "max_context_tokens": 512,
                "tool_calling": False,
                "reasoning": False,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "1",
                "cached_input_per_million": "1",
                "cache_write_per_million": "1",
                "output_per_million": "1",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )
    prompt_variants: tuple[_FixtureVariant, ...] = (
        "standard",
        "compact",
        "over-pruned",
        "minimal",
    )
    configurations = []
    strategies = []
    for variant in prompt_variants:
        prompt = _Prompt(variant)
        config = CompositionConfig(
            composition_id=f"fixture-{variant}",
            stages=(
                StageSpec(stage_id=prompt.prompt_id, kind="prompt"),
                StageSpec(stage_id="execute", kind="execute"),
            ),
        )
        option = StrategyOption(
            strategy_id=variant,
            version="v1",
            kind="standard" if variant == "standard" else "prompt",
            configuration_sha256=configuration_digest(config, profile),
            task_families=frozenset({"normalization-fixture"}),
            profile=profile,
            estimated_cost_usd=_CASE_RESERVATION,
            estimated_latency_ms=100,
        )
        configurations.append(
            RegisteredConfiguration(
                option=option,
                config=config,
                variant="baseline" if variant == "standard" else "prompt",
            )
        )
        strategies.append(
            OfflineStrategy(
                option, config, _LocalAdapter(), prompts={prompt.prompt_id: prompt}
            )
        )
    cases = (
        BenchmarkCase(
            case_id="synthetic-1",
            input={"token": " Pine "},
            expected_output={"normalized": "pine"},
        ),
        BenchmarkCase(
            case_id="synthetic-2",
            input={"token": " Spruce "},
            expected_output={"normalized": "spruce"},
        ),
    )
    evaluator_digest = exact_match_policy_digest()
    policy = ControlPolicy(
        version="offline-optimizer-demo-v1",
        scopes=frozenset({"development"}),
        strategy_ids=frozenset(prompt_variants),
        allowed_models=(identity,),
        evaluator_sha256=evaluator_digest,
        max_cost_usd=Decimal("0.01"),
        max_requests=10,
        max_iterations=3,
        deadline=_FIXTURE_TIME + timedelta(minutes=5),
        call_timeout_seconds=5,
    )
    plan = OptimizationPlan(
        run_id=run_id,
        task=DecisionTask(
            task_family="normalization-fixture",
            scope="development",
            dataset_id="synthetic-normalization",
            dataset_revision="v1",
            dataset_sha256=development_suite_digest(cases),
            evaluator_sha256=evaluator_digest,
            min_quality=1,
            max_cost_usd=_COST_GOAL,
        ),
        baseline_strategy_id="standard",
        limits=OptimizationLimits(
            max_generations=2,
            max_candidates=6,
            max_candidates_per_generation=4,
            max_attempts=10,
            max_model_calls=10,
            max_tool_calls=0,
            max_cost_usd=Decimal("0.01"),
            max_wall_seconds=15,
            max_candidate_complexity=2,
            no_improvement_generations=1,
            max_development_tests=3,
        ),
        selection=SelectionPolicy(
            profile="cost-constrained",
            min_quality=1,
            min_reliability=1,
            max_cost_usd=_COST_GOAL,
        ),
        diagnosis=DiagnosisLimits(max_cost_usd=_COST_GOAL, min_quality=1),
    )
    return _Demo(
        plan,
        policy,
        cases,
        ConfigurationRegistry(tuple(configurations)),
        tuple(strategies),
        journal
        if journal is not None
        else SQLiteOptimizationJournal(state_dir / "optimization.sqlite3"),
        memory
        if memory is not None
        else SQLiteExperimentMemory(state_dir / "memory.sqlite3"),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir", type=Path, help="persist the local run and evidence"
    )
    parser.add_argument("--run-id", default="recursive-optimizer-demo")
    args = parser.parse_args(argv)
    if args.state_dir is None:
        with TemporaryDirectory(prefix="aolab-optimizer-") as directory:
            report = _demo(Path(directory), args.run_id).run()
    else:
        report = _demo(args.state_dir, args.run_id).run()
    print(report.model_dump_json(indent=2))
    return 0 if report.selection.action == "recommend" else 1


if __name__ == "__main__":
    raise SystemExit(main())

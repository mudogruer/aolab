"""Host a localhost demonstration using a fictional CV and local adapters."""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, StringConstraints, ValidationError

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec
from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    ExecutionResult,
    JsonValue,
    MetricResult,
    RequiredText,
)
from agent_optimizer_lab.control import (
    ControlPolicy,
    ExecutionApproval,
    ModelAccess,
    input_digest,
)
from agent_optimizer_lab.decision import (
    DecisionTask,
    StrategyOption,
    configuration_digest,
)
from agent_optimizer_lab.memory import SQLiteExperimentMemory
from agent_optimizer_lab.optimization.candidates import RegisteredConfiguration
from agent_optimizer_lab.optimization.demo import _demo
from agent_optimizer_lab.optimization.journal import SQLiteOptimizationJournal
from agent_optimizer_lab.research import ResearchModel
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.runtime.gateway import RuntimeGateway, RuntimeRequest
from agent_optimizer_lab.runtime.ledger import (
    RuntimeAuthorization,
    RuntimeBinding,
    RuntimeIntent,
    RuntimeLedgerError,
    SQLiteExecutionLedger,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    ProjectLimits,
    SQLiteRuntimeRegistry,
    StrategyDefinition,
    TaskDefinition,
)
from agent_optimizer_lab.service.auth import (
    ApiGrant,
    ApiKeyError,
    ApiRole,
    SQLiteApiKeys,
)
from agent_optimizer_lab.service.fixture_optimization import (
    FIXTURE_OPTIMIZATION_HANDLER,
    FixtureOptimization,
    NormalizeInput,
    NormalizeOutput,
    optimization_run_id,
)
from agent_optimizer_lab.service.jobs import (
    JobStore,
    JobSubmission,
    JobSummary,
    JobWorker,
    run_worker,
)
from agent_optimizer_lab.service.research_assets import ResearchAssets
from agent_optimizer_lab.service.workspace import JobOffering
from agent_optimizer_lab.workflow import (
    OfflineStrategy,
    OfflineWorkflow,
    exact_match_policy_digest,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

EXAMPLE_DOCUMENT = (
    "Name: Rowan Vale\n"
    "Current role: Operations Analyst\n"
    "Skills: Python, SQL, Process Mapping\n"
    "Experience: Built a fictional shipping forecast for Pebble Harbor."
)
EXAMPLE_AUTHORIZATION_ID = "fictional-cv-runtime-v1"
CV_EXPERIMENT = "fictional-cv-exact-match"
NORMALIZATION_OPTIMIZATION = "offline-normalization"
_PROJECT_ID = "fictional-cv"
_CV_SCOPE = DeploymentScope(
    project_id=_PROJECT_ID, project_version=1, task_id="extract-profile", task_version=1
)
_NORMALIZATION_SCOPE = DeploymentScope(
    project_id=_PROJECT_ID,
    project_version=1,
    task_id="normalize-document",
    task_version=1,
)
_CV_MODEL = ModelAccess(provider_id="offline-fixture", model_id="cv-local-parser")
_CV_FIELDS = frozenset({"name", "current role", "skills"})
_ZERO = Decimal(0)


class _CVInput(ResearchModel):
    document: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8_192)
    ]


class _CVOutput(ResearchModel):
    name: RequiredText
    current_role: RequiredText
    skills: tuple[RequiredText, ...] = Field(min_length=1)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def example_request(
    request_id: str, *, deadline: datetime | None = None
) -> RuntimeRequest:
    """Build the fictional CV request for an external SDK client."""
    return RuntimeRequest(
        scope=_CV_SCOPE,
        request_id=request_id,
        input={"document": EXAMPLE_DOCUMENT},
        deadline=deadline
        if deadline is not None
        else _utcnow() + timedelta(seconds=15),
    )


def _cv_fields(document: str, *, compact: bool) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in document.splitlines():
        if compact and ":" not in line:
            continue
        raw_label, separator, value = line.partition(":")
        label = raw_label.strip().casefold()
        if separator and label in _CV_FIELDS:
            if label in fields:
                raise ValueError("duplicate CV section")
            fields[label] = value.strip()
    return fields


@dataclass(frozen=True)
class _CVAdapter:
    compact: bool = False

    def execute(
        self, *, case_id: str, input_data: JsonValue, timeout_seconds: float = 5.0
    ) -> ExecutionResult:
        start = perf_counter()
        document = _CVInput.model_validate(input_data).document
        fields = _cv_fields(document, compact=self.compact)
        raw_skills = fields.get("skills", "").split(",")
        output = _CVOutput(
            name=fields.get("name", ""),
            current_role=fields.get("current role", ""),
            skills=tuple(
                dict.fromkeys(skill.strip() for skill in raw_skills if skill.strip())
            ),
        )
        return ExecutionResult(
            case_id=case_id,
            output=output.model_dump(mode="json"),
            status="success",
            metrics=MetricResult(
                model_calls=0,
                tool_calls=0,
                cost_usd=_ZERO,
                latency_ms=(perf_counter() - start) * 1_000,
            ),
        )


def _check[Model: ResearchModel](model: type[Model], data: JsonValue) -> bool:
    try:
        model.model_validate(data)
    except ValidationError:
        return False
    return True


def _case() -> BenchmarkCase:
    return BenchmarkCase(
        case_id="fictional-cv-rowan-v1",
        input={"document": EXAMPLE_DOCUMENT},
        expected_output={
            "name": "Rowan Vale",
            "current_role": "Operations Analyst",
            "skills": ["Python", "SQL", "Process Mapping"],
        },
    )


def _strategies() -> tuple[StrategyDefinition, StrategyDefinition]:
    profile = ModelProfile.model_validate(
        {
            **_CV_MODEL.model_dump(),
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "tool_calling": False,
                "reasoning": False,
                "max_context_tokens": 8_192,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "0",
                "cached_input_per_million": "0",
                "cache_write_per_million": "0",
                "output_per_million": "0",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )

    def strategy(key: str, *, baseline: bool) -> StrategyDefinition:
        config = CompositionConfig(
            composition_id=f"{key}-v1",
            stages=(StageSpec(kind="execute", stage_id=key),),
        )
        option = StrategyOption(
            strategy_id=key,
            version="v1",
            kind="standard" if baseline else "context",
            configuration_sha256=configuration_digest(config, profile),
            task_families=frozenset({"fictional-cv-extraction"}),
            profile=profile,
            estimated_cost_usd=_ZERO,
            estimated_latency_ms=2 if baseline else 1,
        )
        return StrategyDefinition(
            project_id=_PROJECT_ID,
            project_version=1,
            adapter_id=key,
            registration=RegisteredConfiguration(
                option=option,
                config=config,
                max_model_calls=0,
                max_tool_calls=0,
                variant="baseline" if baseline else "context",
            ),
        )

    return strategy("cv-standard", baseline=True), strategy(
        "cv-compact", baseline=False
    )


def _register_authorization(
    ledger: SQLiteExecutionLedger,
    strategies: tuple[StrategyDefinition, ...],
    project: ProjectDefinition,
    now: datetime,
) -> RuntimeAuthorization:
    bindings = tuple(
        RuntimeBinding(
            task_id=_CV_SCOPE.task_id,
            task_version=_CV_SCOPE.task_version,
            strategy_id=strategy.ref.strategy_id,
            strategy_version=strategy.ref.version,
            model=_CV_MODEL,
            configuration_sha256=strategy.registration.option.configuration_sha256,
        )
        for strategy in strategies
    )
    existing = ledger.get_authorization(EXAMPLE_AUTHORIZATION_ID)
    new = RuntimeAuthorization(
        authorization_id=EXAMPLE_AUTHORIZATION_ID,
        project_id=project.project_id,
        project_version=project.version,
        bindings=bindings,
        operations=("execute", "cancel"),
        expires_at=existing.expires_at
        if existing is not None
        else now + timedelta(days=30),
        max_requests=project.limits.max_requests,
        max_model_calls=0,
        max_tool_calls=0,
        max_cost_usd=_ZERO,
    )
    try:
        ledger.register_authorization(new)
    except RuntimeLedgerError as exc:
        # A simultaneous initializer may have installed the same grant with an
        # earlier timestamp. Match all fields except the initial expiry.
        actual = ledger.get_authorization(EXAMPLE_AUTHORIZATION_ID)
        if (
            exc.code != "authorization-identity-conflict"
            or actual is None
            or actual != new.model_copy(update={"expires_at": actual.expires_at})
        ):
            raise
        return actual
    return new


@dataclass(frozen=True)
class ExampleService:
    """Shared local service state and preinstalled demo fixtures."""

    registry: SQLiteRuntimeRegistry
    ledger: SQLiteExecutionLedger
    memory: SQLiteExperimentMemory
    gateway: RuntimeGateway
    keys: SQLiteApiKeys
    jobs: JobStore
    optimization_journal: SQLiteOptimizationJournal
    worker: JobWorker
    authorization: RuntimeAuthorization
    job_offerings: tuple[JobOffering, ...]
    fixture_optimizer: FixtureOptimization
    now: Callable[[], datetime] = field(repr=False)
    scope: DeploymentScope = _CV_SCOPE
    optimization_scope: DeploymentScope = _NORMALIZATION_SCOPE

    def make_request(self, request_id: str) -> RuntimeRequest:
        return example_request(
            request_id,
            deadline=self.now() + timedelta(seconds=15),
        )

    def issue_key(self, key_id: str, *, role: ApiRole = "owner") -> str:
        return self.keys.issue(
            ApiGrant(
                key_id=key_id,
                role=role,
                project_ids=() if role == "owner" else (self.scope.project_id,),
                expires_at=self.now() + timedelta(days=7),
                runtime_authorization_id=self.authorization.authorization_id,
            )
        )

    def app(self) -> "FastAPI":
        from agent_optimizer_lab.service.api import create_app
        from agent_optimizer_lab.service.workspace import WorkstationStatus

        return create_app(
            registry=self.registry,
            ledger=self.ledger,
            memory=self.memory,
            gateway=self.gateway,
            keys=self.keys,
            jobs=self.jobs,
            optimization_journal=self.optimization_journal,
            job_offerings=self.job_offerings,
            fixture_optimizer=self.fixture_optimizer,
            workstation=WorkstationStatus(mode="fixture"),
            allowed_jobs={
                (self.scope.project_id, self.scope.task_id, "experiment"): (
                    CV_EXPERIMENT,
                ),
                (
                    self.optimization_scope.project_id,
                    self.optimization_scope.task_id,
                    "optimization",
                ): (NORMALIZATION_OPTIMIZATION,),
            },
        )


def make_example(
    path: Path, *, now: Callable[[], datetime] = _utcnow
) -> ExampleService:
    """Register fictional configurations in one persistent, local SQLite database."""
    if str(path) == ":memory:":
        raise ValueError("the example requires a persistent database path")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    registry = SQLiteRuntimeRegistry(path, now=now)
    ledger = SQLiteExecutionLedger(path, now=now)
    memory = SQLiteExperimentMemory(path)
    journal = SQLiteOptimizationJournal(path)
    keys = SQLiteApiKeys(path, now=now)
    jobs = JobStore(path, now=now)
    normalization = _demo(
        path.parent,
        "service-normalization-configuration",
        journal=journal,
        memory=memory,
    )
    fixture_optimizer = FixtureOptimization(
        scope=_NORMALIZATION_SCOPE,
        fixture_plan=normalization.plan,
        development_inputs=tuple(case.input for case in normalization.cases),
        jobs=jobs,
        assets=ResearchAssets(path),
    )
    baseline, compact = _strategies()
    optimization_strategies = tuple(
        StrategyDefinition(
            project_id=_PROJECT_ID,
            project_version=1,
            adapter_id=NORMALIZATION_OPTIMIZATION,
            registration=registration,
        )
        for registration in normalization.registry.configurations
    )
    strategies = (baseline, compact, *optimization_strategies)
    project = ProjectDefinition(
        project_id=_PROJECT_ID,
        version=1,
        task_families=("fictional-cv-extraction", normalization.plan.task.task_family),
        adapter_ids=(
            baseline.adapter_id,
            compact.adapter_id,
            NORMALIZATION_OPTIMIZATION,
        ),
        baseline=baseline.ref,
        allowed_strategies=tuple(strategy.ref for strategy in strategies),
        allowed_models=(_CV_MODEL, *normalization.policy.allowed_models),
        limits=ProjectLimits(
            max_requests=100, max_cost_usd=_ZERO, max_input_bytes=16_384
        ),
        optimization_policies=("cost-constrained",),
    )
    case = _case()
    cv_task = TaskDefinition(
        scope=_CV_SCOPE,
        input_contract_id="cv-document-v1",
        output_contract_id="cv-profile-v1",
        decision=DecisionTask(
            task_family="fictional-cv-extraction",
            scope="fictional-cv-demo",
            dataset_id="fictional-cv-v1",
            dataset_sha256=input_digest(case.model_dump(mode="json")),
            evaluator_sha256=exact_match_policy_digest(),
        ),
    )
    normalization_task = TaskDefinition(
        scope=_NORMALIZATION_SCOPE,
        input_contract_id="normalize-token-v1",
        output_contract_id="normalized-token-v1",
        decision=normalization.plan.task,
    )
    with registry.transaction() as connection:
        registry.register_project(project, connection=connection)
        registry.register_task(cv_task, connection=connection)
        registry.register_task(normalization_task, connection=connection)
        for strategy in strategies:
            registry.register_strategy(strategy, connection=connection)
    authorization = _register_authorization(ledger, (baseline, compact), project, now())

    def standard(_intent: RuntimeIntent) -> _CVAdapter:
        return _CVAdapter()

    def streamlined(_intent: RuntimeIntent) -> _CVAdapter:
        return _CVAdapter(compact=True)

    gateway = RuntimeGateway(
        registry=registry,
        ledger=ledger,
        memory=memory,
        adapters={baseline.adapter_id: standard, compact.adapter_id: streamlined},
        contracts={
            cv_task.input_contract_id: lambda value: _check(_CVInput, value),
            cv_task.output_contract_id: lambda value: _check(_CVOutput, value),
            normalization_task.input_contract_id: lambda value: _check(
                NormalizeInput, value
            ),
            normalization_task.output_contract_id: lambda value: _check(
                NormalizeOutput, value
            ),
        },
        now=now,
    )

    def experiment(
        submission: JobSubmission, cancelled: Callable[[], bool]
    ) -> JobSummary:
        return _run_experiment(
            submission, cancelled, memory, cv_task, baseline, case, now
        )

    def optimization(
        submission: JobSubmission, cancelled: Callable[[], bool]
    ) -> JobSummary:
        if (
            submission.scope != _NORMALIZATION_SCOPE
            or submission.kind != "optimization"
        ):
            raise ValueError("optimization requires its registered fixture scope")
        run_id = optimization_run_id(submission)
        demo = _demo(path.parent, run_id, journal=journal, memory=memory)
        if submission.handler_id == FIXTURE_OPTIMIZATION_HANDLER:
            plan = fixture_optimizer.plan(
                submission.scope.project_id, submission.job_id
            )
            if plan is None or plan.run_id != run_id or plan.task != demo.plan.task:
                raise ValueError("the immutable fixture plan is unavailable")
            demo = replace(demo, plan=plan)
        report = demo.run(cancelled=cancelled)
        evaluations = (report.baseline, *report.evaluations)
        return JobSummary(
            outcome="completed"
            if report.selection.action == "recommend"
            else "inconclusive",
            observations=sum(item.completed_cases for item in evaluations),
            report_sha256=input_digest(report.model_dump(mode="json")),
            reason_codes=("synthetic-development", report.stop_reason),
        )

    worker = JobWorker(
        jobs,
        {
            CV_EXPERIMENT: experiment,
            NORMALIZATION_OPTIMIZATION: optimization,
            FIXTURE_OPTIMIZATION_HANDLER: optimization,
        },
        lease_seconds=60,
    )
    offerings = (
        JobOffering(
            kind="experiment",
            scope=cv_task.scope,
            handler_id=CV_EXPERIMENT,
            title="Fictional CV exact match",
            configuration={
                "evidence_kind": "synthetic-development",
                "dataset": cv_task.decision.dataset_id,
                "dataset_sha256": cv_task.decision.dataset_sha256,
                "evaluator": "exact-match",
                "evaluator_sha256": cv_task.decision.evaluator_sha256,
                "baseline": baseline.ref.model_dump(mode="json"),
                "model": _CV_MODEL.model_dump(mode="json"),
                "cases": 1,
                "model_calls": 0,
                "tool_calls": 0,
                "max_cost_usd": "0",
            },
        ),
        JobOffering(
            kind="optimization",
            scope=normalization_task.scope,
            handler_id=NORMALIZATION_OPTIMIZATION,
            title="Offline normalization",
            configuration={
                "evidence_kind": "synthetic-development",
                "dataset": normalization.plan.task.dataset_id,
                "dataset_sha256": normalization.plan.task.dataset_sha256,
                "evaluator_sha256": normalization.plan.task.evaluator_sha256,
                "development_cases": len(normalization.cases),
                "configurable_optimizer": True,
                "baseline": normalization.plan.baseline_strategy_id,
                "candidates": [
                    item.option.model_dump(mode="json")
                    for item in normalization.registry.configurations
                ],
                "limits": normalization.plan.limits.model_dump(mode="json"),
                "selection": normalization.plan.selection.model_dump(mode="json"),
            },
        ),
    )
    return ExampleService(
        registry=registry,
        ledger=ledger,
        memory=memory,
        gateway=gateway,
        keys=keys,
        jobs=jobs,
        optimization_journal=journal,
        worker=worker,
        authorization=authorization,
        job_offerings=offerings,
        fixture_optimizer=fixture_optimizer,
        now=now,
    )


def _run_experiment(
    submission: JobSubmission,
    cancelled: Callable[[], bool],
    memory: SQLiteExperimentMemory,
    task: TaskDefinition,
    baseline: StrategyDefinition,
    case: BenchmarkCase,
    now: Callable[[], datetime],
) -> JobSummary:
    if submission.scope != task.scope or submission.kind != "experiment":
        raise ValueError("experiment requires its registered fixture scope")
    policy = ControlPolicy(
        version="fictional-cv-experiment-v1",
        scopes=frozenset({task.decision.scope}),
        strategy_ids=frozenset({baseline.ref.strategy_id}),
        allowed_models=(_CV_MODEL,),
        evaluator_sha256=task.decision.evaluator_sha256,
        max_cost_usd=_ZERO,
        max_requests=1,
        max_iterations=1,
        deadline=now() + timedelta(seconds=10),
        call_timeout_seconds=5,
    )
    registration = baseline.registration
    workflow = OfflineWorkflow(
        memory=memory,
        policy=policy,
        strategies=(
            OfflineStrategy(registration.option, registration.config, _CVAdapter()),
        ),
        now=now,
    )
    run_id = f"job-{input_digest(submission.model_dump(mode='json'))}"
    plan = workflow.prepare(case, task.decision, experiment_id=run_id)
    if cancelled() or plan.intent is None:
        return JobSummary(
            outcome="inconclusive", reason_codes=("synthetic-development",)
        )
    approval = ExecutionApproval(
        approval_id=f"fixture-{plan.intent.digest}",
        policy_version=policy.version,
        intent_sha256=plan.intent.digest,
        expires_at=policy.deadline,
    )
    result = workflow.execute(plan, approval)
    evaluation = result.run.evaluation if result.run is not None else None
    record = memory.get(*result.record) if result.record is not None else None
    return JobSummary(
        outcome="inconclusive"
        if evaluation is None
        else "pass"
        if evaluation.passed
        else "fail",
        observations=int(evaluation is not None),
        report_sha256=record.digest if record is not None else None,
        reason_codes=("synthetic-development",),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True, help="local SQLite file")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="issue a new example bearer key")
    init.add_argument(
        "--key-id", default="example-owner", help="unique public key identifier"
    )
    init.add_argument(
        "--role", choices=("owner", "operator", "execute", "research"), default="owner"
    )
    revoke = commands.add_parser("revoke-key", help="revoke a persisted example key")
    revoke.add_argument("--key-id", required=True)
    serve = commands.add_parser(
        "serve", help="start the authenticated demonstration API"
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    commands.add_parser("work-one", help="run one queued offline job and exit")
    commands.add_parser("work", help="poll and run queued offline jobs")
    args = parser.parse_args(argv)
    example = make_example(args.state)
    if args.command == "init":
        try:
            token = example.issue_key(args.key_id, role=args.role)
        except (ApiKeyError, ValidationError):
            print("A new example key could not be issued.", file=sys.stderr)
            return 2
        print(token)
    elif args.command == "revoke-key":
        try:
            revoked = example.keys.revoke(args.key_id)
        except (ApiKeyError, ValidationError):
            revoked = False
        if not revoked:
            print("The example key was not revoked.", file=sys.stderr)
            return 2
    elif args.command == "work":
        run_worker(example.jobs, example.worker)
    elif args.command == "work-one":
        receipt = example.worker.run_one()
        if receipt is not None:
            print(receipt.model_dump_json())
    else:
        import uvicorn

        uvicorn.run(example.app(), host=args.host, port=args.port, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

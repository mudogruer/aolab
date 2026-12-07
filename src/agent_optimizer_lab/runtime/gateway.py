"""Authorized execution of registered production tasks at the host boundary."""

import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from pydantic import AwareDatetime, Field, TypeAdapter

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    ExecutionResult,
    JsonData,
    JsonValue,
)
from agent_optimizer_lab.control import (
    ControlPolicy,
    ModelAccess,
    ProtectedBackend,
    input_digest,
)
from agent_optimizer_lab.decision import recommend
from agent_optimizer_lab.memory import (
    ExperimentMemory,
    ExperimentRecord,
    MemoryIntegrityError,
    Outcome,
    Source,
)
from agent_optimizer_lab.providers.catalog import (
    ProviderIdentity,
    ProviderLimits,
    ProviderStrategy,
)
from agent_optimizer_lab.providers.http_transport import ProviderTransport
from agent_optimizer_lab.providers.inference import (
    ADAPTER_ID,
    INPUT_CONTRACT,
    BoundProvider,
    ProviderPlan,
    output_contract,
    prepare,
)
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel
from agent_optimizer_lab.runtime.ledger import (
    ProviderCapacityError,
    ProviderCapacityIssue,
    RuntimeAttempt,
    RuntimeAuthorization,
    RuntimeBinding,
    RuntimeIntent,
    RuntimeLedgerError,
    RuntimeObservation,
    SQLiteExecutionLedger,
)
from agent_optimizer_lab.runtime.promotion import PromotionService
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    SQLiteRuntimeRegistry,
    StrategyDefinition,
    StrategyRef,
    StrategyState,
    TaskDefinition,
)

type BackendFactory = Callable[[RuntimeIntent], ProtectedBackend]
type ContractCheck = Callable[[JsonValue], bool]
type RuntimeStatus = Literal[
    "executed", "abstained", "replayed", "refused", "uncertain", "failed"
]
type BudgetGuard = Callable[[sqlite3.Connection, RuntimeIntent], None]
_JSON = TypeAdapter[JsonValue](JsonData)
_DISABLED = frozenset({"rejected", "deprecated", "revoked"})
RESEARCH_CANDIDATE_VERSION = "research-candidate"


class ResearchCandidate(ResearchModel):
    """A research-only derivation of one registered, study-eligible strategy.

    The candidate keeps the parent's exact provider binding, credential,
    pricing, model, composition and output contract. It may change only the
    instructions, the output bound and the reasoning setting, and the provider
    plan revalidates those against verified capabilities. It may also narrow
    the parent's object schema (fewer string choices), so every reply it
    accepts still satisfies the parent's contract. It is never registered, so
    runtime selection, promotion and deployment cannot see it.
    """

    parent: StrategyRef
    candidate_id: PublicId
    provider: ProviderStrategy

    @property
    def ref(self) -> StrategyRef:
        return StrategyRef(
            strategy_id=self.candidate_id, version=RESEARCH_CANDIDATE_VERSION
        )


class RuntimeRequest(ResearchModel):
    scope: DeploymentScope
    request_id: PublicId
    input: JsonData
    deadline: AwareDatetime


class RuntimeDecision(ResearchModel):
    action: Literal["execute-baseline", "execute-approved", "abstain"]
    strategy: StrategyRef | None = None
    configuration_sha256: Digest | None = None
    reasons: tuple[PublicId, ...]
    evidence_refs: tuple[tuple[PublicId, int], ...] = ()


class RuntimeStrategyEligibility(ResearchModel):
    """Task-scoped eligibility for runtime review, before grant and request checks."""

    scope: DeploymentScope
    binding: RuntimeBinding
    role: Literal["baseline", "active", "candidate"]
    state: StrategyState
    eligible: bool
    reasons: tuple[PublicId, ...]
    evidence_refs: tuple[tuple[PublicId, int], ...] = ()
    max_model_calls: Count
    max_tool_calls: Count
    estimated_cost_usd: CostUsd


class RuntimeReview(ResearchModel):
    """A decision and the exact reservation a caller may require at execution."""

    decision: RuntimeDecision
    reviewed_decision_sha256: Digest | None = None
    reservation_usd: CostUsd | None = None
    model_calls: Count | None = None
    tool_calls: Count | None = None
    provider: ProviderIdentity | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    provider_request_sha256: Digest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RuntimeResult(ResearchModel):
    status: RuntimeStatus
    decision: RuntimeDecision
    attempt: RuntimeAttempt | None = None
    output: JsonData = None
    error_code: PublicId | None = None


class RuntimeGatewayError(RuntimeError):
    """Stable refusal code for a scoped runtime operation."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class _TaskAccess:
    project: ProjectDefinition
    task: TaskDefinition
    grant: RuntimeAuthorization
    check_output: ContractCheck


@dataclass(frozen=True)
class _DecisionEvidence:
    """An immutable, exact evidence view for the shared recommender."""

    record: ExperimentRecord | None = None

    def insert(self, record: ExperimentRecord) -> bool:
        raise TypeError("decision evidence is read-only")

    def get(self, experiment_id: str, version: int) -> ExperimentRecord | None:
        record = self.record
        if record is not None and (record.experiment_id, record.version) == (
            experiment_id,
            version,
        ):
            return record
        return None

    def find(
        self,
        *,
        task_family: str | None = None,
        model_id: str | None = None,
        outcome: Outcome | None = None,
        source: Source | None = None,
    ) -> tuple[ExperimentRecord, ...]:
        record = self.record
        if (
            record is None
            or (task_family is not None and record.scope.task_family != task_family)
            or (model_id is not None and record.scope.model_id != model_id)
            or (outcome is not None and record.outcome != outcome)
            or (source is not None and record.source != source)
        ):
            return ()
        return (record,)


@dataclass(frozen=True)
class _EligibleStrategy:
    strategy: StrategyDefinition
    evidence: _DecisionEvidence = _DecisionEvidence()


def _abstain(code: str) -> RuntimeDecision:
    return RuntimeDecision(action="abstain", reasons=(code,))


def _binding(scope: DeploymentScope, strategy: StrategyDefinition) -> RuntimeBinding:
    option = strategy.registration.option
    return RuntimeBinding(
        task_id=scope.task_id,
        task_version=scope.task_version,
        strategy_id=option.strategy_id,
        strategy_version=option.version,
        configuration_sha256=option.configuration_sha256,
        model=ModelAccess(
            provider_id=option.profile.provider_id, model_id=option.profile.model_id
        ),
        provider=strategy.provider.identity if strategy.provider is not None else None,
    )


def _ref(binding: RuntimeBinding) -> StrategyRef:
    return StrategyRef(
        strategy_id=binding.strategy_id, version=binding.strategy_version
    )


def _review_digest(authorization_id: str, intent: RuntimeIntent) -> str:
    return input_digest(["runtime-review-v1", authorization_id, intent.digest])


def _check_contract(contract: ContractCheck, data: JsonValue) -> bool:
    try:
        return contract(_JSON.validate_python(data)) is True
    except Exception:
        return False


class RuntimeGateway:
    """Run production requests with a durable grant and host-registered bindings."""

    def __init__(
        self,
        *,
        registry: SQLiteRuntimeRegistry,
        ledger: SQLiteExecutionLedger,
        memory: ExperimentMemory,
        adapters: Mapping[str, BackendFactory],
        contracts: Mapping[str, ContractCheck],
        promotion: PromotionService | None = None,
        provider_registry: ProviderRegistry | None = None,
        provider_transport: ProviderTransport | None = None,
        now: Callable[[], datetime] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if registry.path != ledger.path:
            raise ValueError("runtime registry and ledger must share one database")
        if provider_registry is not None and provider_registry.path != ledger.path:
            raise ValueError("provider registry and ledger must share one database")
        if ADAPTER_ID in adapters:
            raise ValueError("protected provider adapter identifier is reserved")
        self._registry = registry
        self._ledger = ledger
        self._memory = memory
        self._adapters = dict(adapters)
        self._contracts = dict(contracts)
        self._promotion = promotion
        self._providers = provider_registry
        self._provider_transport = provider_transport
        self._now = now if now is not None else lambda: datetime.now(UTC)
        self._clock = clock

    def installed_capabilities(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Names of installed adapter factories and contract validators."""
        adapters = (
            (*self._adapters, ADAPTER_ID)
            if self._providers is not None
            else tuple(self._adapters)
        )
        return tuple(sorted(adapters)), tuple(sorted(self._contracts))

    def validate_strategy_registration(self, strategy: StrategyDefinition) -> None:
        if strategy.provider is None and strategy.adapter_id != ADAPTER_ID:
            return
        option = strategy.registration.option
        if (
            strategy.provider is None
            or strategy.adapter_id != ADAPTER_ID
            or self._providers is None
            or strategy.registration.max_model_calls != 1
            or strategy.registration.max_tool_calls != 0
        ):
            raise RuntimeGatewayError("invalid-provider-strategy")
        configured = self._providers.resolve(
            strategy.provider.identity, strategy.project_id
        )
        if (option.profile.provider_id, option.profile.model_id) != (
            configured[1].provider,
            configured[1].requested_model,
        ):
            raise RuntimeGatewayError("provider-model-binding-mismatch")
        prepare(configured, strategy.provider, {"text": "preflight"})

    def preview(
        self, request: RuntimeRequest, *, authorization_id: str
    ) -> RuntimeDecision:
        """Resolve a strategy without claiming or constructing an adapter."""
        return self.review(request, authorization_id=authorization_id).decision

    def validate_authorization_registration(self, grant: RuntimeAuthorization) -> None:
        """Check a service-issued grant against installed runtime definitions."""
        project = self._registry.get_project(grant.project_id, grant.project_version)
        if project is None:
            raise RuntimeGatewayError("project-not-found")
        self._check_project_quota(project, grant)
        if (
            grant.mode != "runtime"
            or "execute" not in grant.operations
            or not set(grant.operations) <= {"execute", "cancel"}
            or grant.expires_at <= self._now()
        ):
            raise RuntimeGatewayError("invalid-runtime-authorization")
        for binding in grant.bindings:
            scope = DeploymentScope(
                project_id=grant.project_id,
                project_version=grant.project_version,
                task_id=binding.task_id,
                task_version=binding.task_version,
            )
            task = self._registry.get_task(scope)
            strategy = self._registry.get_strategy(
                grant.project_id,
                grant.project_version,
                _ref(binding),
            )
            if (
                task is None
                or strategy is None
                or strategy.adapter_id not in self.installed_capabilities()[0]
                or task.input_contract_id not in self._contracts
                or task.output_contract_id not in self._contracts
                or task.decision.task_family
                not in strategy.registration.option.task_families
                or _binding(scope, strategy) != binding
            ):
                raise RuntimeGatewayError("invalid-authorization-binding")
            registration = strategy.registration
            if strategy.provider is not None:
                self.validate_strategy_registration(strategy)
                if (task.input_contract_id, task.output_contract_id) != (
                    INPUT_CONTRACT,
                    output_contract(strategy.provider),
                ):
                    raise RuntimeGatewayError("provider-task-contract-mismatch")
            if (
                registration.max_model_calls > grant.max_model_calls
                or registration.max_tool_calls > grant.max_tool_calls
                or registration.option.estimated_cost_usd > grant.max_cost_usd
            ):
                raise RuntimeGatewayError("authorization-below-reservation")

    def review(
        self, request: RuntimeRequest, *, authorization_id: str
    ) -> RuntimeReview:
        """Publish the exact decision and intent digest without reserving quota."""
        request = RuntimeRequest.model_validate(request)
        try:
            access = self._access(request, authorization_id)
            self._verify_deadline(request, access.grant)
            decision, selected = self._select(request, access)
            if selected is None:
                return RuntimeReview(decision=decision)
            intent, plan = self._planned_intent(request, access, decision, selected)
        except (RuntimeGatewayError, RuntimeLedgerError, ProviderError) as exc:
            return RuntimeReview(decision=_abstain(exc.code))
        return RuntimeReview(
            decision=decision,
            reviewed_decision_sha256=_review_digest(authorization_id, intent),
            reservation_usd=intent.reservation_usd,
            model_calls=intent.model_calls,
            tool_calls=intent.tool_calls,
            provider=intent.provider,
            provider_request_sha256=plan.digest if plan is not None else None,
        )

    def execute(
        self,
        request: RuntimeRequest,
        *,
        authorization_id: str,
        reviewed_decision_sha256: str | None = None,
        on_capacity_refusal: Callable[[ProviderCapacityError], None] | None = None,
    ) -> RuntimeResult:
        """Claim and dispatch at most one attempt for an immutable request identity."""
        request = RuntimeRequest.model_validate(request)
        try:
            access = self._access(request, authorization_id)
            prior = self._ledger.get(request.scope.project_id, request.request_id)
            if prior is not None:
                return self._replay(request, access, prior, reviewed_decision_sha256)
            self._verify_deadline(request, access.grant)
            decision, selected = self._select(request, access)
            if selected is None:
                if reviewed_decision_sha256 is not None:
                    raise RuntimeGatewayError("reviewed-decision-changed")
                return RuntimeResult(status="abstained", decision=decision)
            return self._dispatch(
                request,
                access,
                decision,
                selected,
                reviewed_decision_sha256,
                on_capacity_refusal=on_capacity_refusal,
            )
        except (RuntimeGatewayError, RuntimeLedgerError, ProviderError) as exc:
            if (
                isinstance(exc, ProviderCapacityError)
                and on_capacity_refusal is not None
            ):
                on_capacity_refusal(exc)
            return RuntimeResult(
                status="refused", decision=_abstain(exc.code), error_code=exc.code
            )

    def get_attempt(
        self, scope: DeploymentScope, request_id: str, *, authorization_id: str
    ) -> RuntimeAttempt | None:
        self._grant(scope, authorization_id, operation="execute", honor_deadline=False)
        attempt = self._ledger.get(scope.project_id, request_id)
        if attempt is None or not self._owns(scope, authorization_id, attempt):
            return None
        return attempt

    def cancel(
        self, scope: DeploymentScope, request_id: str, *, authorization_id: str
    ) -> RuntimeAttempt | None:
        self._grant(scope, authorization_id, operation="cancel")
        attempt = self.get_attempt(scope, request_id, authorization_id=authorization_id)
        if attempt is None:
            return None
        return self._ledger.cancel(scope.project_id, request_id)

    def _grant(
        self,
        scope: DeploymentScope,
        authorization_id: str,
        *,
        operation: str,
        honor_deadline: bool = True,
    ) -> RuntimeAuthorization:
        grant = self._ledger.get_authorization(authorization_id)
        if (
            grant is None
            or grant.mode != "runtime"
            or grant.project_id != scope.project_id
            or grant.project_version != scope.project_version
            or operation not in grant.operations
            or not any(
                row.task_id == scope.task_id and row.task_version == scope.task_version
                for row in grant.bindings
            )
            or (honor_deadline and self._now() >= grant.expires_at)
        ):
            raise RuntimeGatewayError("authorization-refused")
        usage = self._ledger.authorization_usage(authorization_id)
        if usage is None or usage.revoked:
            raise RuntimeGatewayError("authorization-refused")
        return grant

    def _access(self, request: RuntimeRequest, authorization_id: str) -> _TaskAccess:
        grant = self._grant(
            request.scope, authorization_id, operation="execute", honor_deadline=False
        )
        return self._task_access(request, grant)

    def _task_access(
        self, request: RuntimeRequest, grant: RuntimeAuthorization
    ) -> _TaskAccess:
        scope = request.scope
        project = self._registry.get_project(scope.project_id, scope.project_version)
        task = self._registry.get_task(scope)
        if project is None or task is None:
            raise RuntimeGatewayError("unregistered-task")
        self._check_project_quota(project, grant)
        limits = project.limits
        input_check = self._contracts.get(task.input_contract_id)
        output_check = self._contracts.get(task.output_contract_id)
        if input_check is None or output_check is None:
            raise RuntimeGatewayError("unavailable-contract")
        try:
            size = len(json.dumps(request.input, ensure_ascii=False).encode("utf-8"))
        except UnicodeError as exc:
            raise RuntimeGatewayError("invalid-input") from exc
        if size > limits.max_input_bytes:
            raise RuntimeGatewayError("input-limit")
        if not _check_contract(input_check, request.input):
            raise RuntimeGatewayError("invalid-input")
        return _TaskAccess(project, task, grant, output_check)

    @staticmethod
    def _check_project_quota(
        project: ProjectDefinition, grant: RuntimeAuthorization
    ) -> None:
        limits = project.limits
        if (
            grant.max_requests > limits.max_requests
            or grant.max_cost_usd > limits.max_cost_usd
            or grant.max_model_calls > limits.max_model_calls
            or grant.max_tool_calls > limits.max_tool_calls
        ):
            raise RuntimeGatewayError("authorization-exceeds-project-limits")

    def _verify_deadline(
        self, request: RuntimeRequest, grant: RuntimeAuthorization
    ) -> None:
        if request.deadline <= self._now() or grant.expires_at < request.deadline:
            raise RuntimeGatewayError("deadline")

    def _governed_strategies(
        self,
        project: ProjectDefinition,
        scope: DeploymentScope,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[_EligibleStrategy, ...]:
        baseline = self._registry.get_strategy(
            scope.project_id,
            scope.project_version,
            project.baseline,
            connection=connection,
        )
        active = (
            self._promotion.resolve_active_evidence(scope, connection=connection)
            if self._promotion is not None
            else None
        )
        choices = [_EligibleStrategy(baseline)] if baseline is not None else []
        if active is not None and active.strategy != baseline:
            evidence = active.evidence
            try:
                recorded = self._memory.get(evidence.experiment_id, evidence.version)
            except (MemoryIntegrityError, sqlite3.Error):
                recorded = None
            if recorded == evidence:
                choices.append(
                    _EligibleStrategy(active.strategy, _DecisionEvidence(evidence))
                )
        return tuple(choices)

    def _strategy_blockers(
        self,
        project: ProjectDefinition,
        task: TaskDefinition,
        row: StrategyDefinition,
        state: StrategyState,
    ) -> tuple[PublicId, ...]:
        contracts = self._contracts
        registration = row.registration
        return tuple(
            code
            for blocked, code in (
                (
                    row.adapter_id not in self.installed_capabilities()[0],
                    "adapter-unavailable",
                ),
                (
                    task.input_contract_id not in contracts
                    or task.output_contract_id not in contracts,
                    "contract-unavailable",
                ),
                (
                    task.decision.task_family not in registration.option.task_families,
                    "task-family-incompatible",
                ),
                (state in _DISABLED, "lifecycle-blocked"),
                (
                    registration.max_model_calls > project.limits.max_model_calls
                    or registration.max_tool_calls > project.limits.max_tool_calls,
                    "project-call-limit",
                ),
            )
            if blocked
        )

    def runtime_strategies(
        self,
        project: ProjectDefinition,
        task: TaskDefinition,
    ) -> tuple[RuntimeStrategyEligibility, ...]:
        """Inspect the baseline and evidence-backed deployment used in decisions."""
        scope = task.scope
        options = {
            option.strategy.ref: option
            for option in self._governed_strategies(project, scope)
        }
        active = self._registry.active_strategy(scope)
        rows = []
        for strategy in self._registry.list_strategies(
            scope.project_id, scope.project_version
        ):
            registration = strategy.registration
            if task.decision.task_family not in registration.option.task_families:
                continue
            state = self._registry.strategy_state(scope, strategy.ref)
            role: Literal["baseline", "active", "candidate"]
            role = (
                "baseline"
                if strategy.ref == project.baseline
                else "active"
                if strategy.ref == active
                else "candidate"
            )
            option = options.get(strategy.ref)
            evidence = option.evidence.record if option is not None else None
            reasons = self._strategy_blockers(project, task, strategy, state)
            if option is None:
                reasons += (
                    "active-evidence-unavailable"
                    if role == "active"
                    else "candidate-requires-approved-deployment",
                )
            rows.append(
                RuntimeStrategyEligibility(
                    scope=scope,
                    binding=_binding(scope, strategy),
                    role=role,
                    state=state,
                    eligible=not reasons,
                    reasons=reasons,
                    evidence_refs=((evidence.experiment_id, evidence.version),)
                    if evidence is not None
                    else (),
                    max_model_calls=registration.max_model_calls,
                    max_tool_calls=registration.max_tool_calls,
                    estimated_cost_usd=registration.option.estimated_cost_usd,
                )
            )
        return tuple(rows)

    def _eligible(
        self,
        access: _TaskAccess,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[_EligibleStrategy, ...]:
        scope = access.task.scope
        return tuple(
            choice
            for choice in self._governed_strategies(
                access.project, scope, connection=connection
            )
            if access.task.decision.task_family
            in (row := choice.strategy).registration.option.task_families
            and _binding(scope, row) in access.grant.bindings
            and not self._strategy_blockers(
                access.project,
                access.task,
                row,
                self._registry.strategy_state(scope, row.ref, connection=connection),
            )
        )

    def _select(
        self,
        request: RuntimeRequest,
        access: _TaskAccess,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[RuntimeDecision, _EligibleStrategy | None]:
        choices = self._eligible(access, connection=connection)
        if not choices:
            return _abstain("no-permitted-strategy"), None
        task = access.task.decision
        policy = ControlPolicy(
            version=f"runtime-v{access.project.version}",
            scopes=frozenset({task.scope}),
            strategy_ids=frozenset(
                row.strategy.registration.option.strategy_id for row in choices
            ),
            allowed_models=access.project.allowed_models,
            evaluator_sha256=task.evaluator_sha256,
            max_cost_usd=min(
                access.project.limits.max_cost_usd, access.grant.max_cost_usd
            ),
            max_requests=access.grant.max_requests,
            max_iterations=1,
            deadline=request.deadline,
            call_timeout_seconds=access.project.limits.call_timeout_seconds,
        )
        at = self._now()
        decisions = tuple(
            (
                row,
                recommend(
                    task,
                    (row.strategy.registration.option,),
                    memory=row.evidence,
                    policy=policy,
                    at=at,
                ),
            )
            for row in choices
        )
        ranked = [
            (row, recommendation)
            for row, recommendation in decisions
            if recommendation.strategy_id is not None
        ]
        reasons = {
            reason
            for _, recommendation in decisions
            if recommendation.strategy_id is None
            for reason in recommendation.reason_codes
        }
        if not ranked:
            return RuntimeDecision(
                action="abstain", reasons=tuple(sorted(reasons))
            ), None
        selected, decision = min(
            ranked,
            key=lambda pair: (
                pair[0].strategy.registration.option.estimated_cost_usd,
                pair[0].strategy.registration.option.estimated_latency_ms,
                pair[0].strategy.ref != access.project.baseline,
                pair[0].strategy.ref.strategy_id,
                pair[0].strategy.ref.version,
            ),
        )
        binding = _binding(request.scope, selected.strategy)
        ref = _ref(binding)
        return RuntimeDecision(
            action="execute-baseline"
            if ref == access.project.baseline
            else "execute-approved",
            strategy=ref,
            configuration_sha256=binding.configuration_sha256,
            reasons=(
                *decision.reason_codes,
                *sorted(reasons - set(decision.reason_codes)),
            ),
            evidence_refs=decision.evidence,
        ), selected

    @staticmethod
    def _owns(
        scope: DeploymentScope, authorization_id: str, prior: RuntimeAttempt
    ) -> bool:
        intent = prior.intent
        return (
            prior.authorization_id == authorization_id
            and intent.project_id == scope.project_id
            and intent.project_version == scope.project_version
            and intent.task_id == scope.task_id
            and intent.task_version == scope.task_version
        )

    def _replay(
        self,
        request: RuntimeRequest,
        access: _TaskAccess,
        attempt: RuntimeAttempt,
        reviewed_decision_sha256: str | None,
    ) -> RuntimeResult:
        intent = attempt.intent
        if (
            not self._owns(request.scope, access.grant.authorization_id, attempt)
            or intent.input_sha256 != input_digest(request.input)
            or intent.deadline != request.deadline
        ):
            raise RuntimeGatewayError("request-identity-conflict")
        if reviewed_decision_sha256 is not None and reviewed_decision_sha256 != (
            _review_digest(access.grant.authorization_id, intent)
        ):
            raise RuntimeGatewayError("reviewed-decision-changed")
        ref = _ref(intent)
        return RuntimeResult(
            status="replayed",
            decision=RuntimeDecision(
                action="execute-baseline"
                if ref == access.project.baseline
                else "execute-approved",
                strategy=ref,
                configuration_sha256=intent.configuration_sha256,
                reasons=intent.decision_reasons,
                evidence_refs=intent.evidence_refs,
            ),
            attempt=attempt,
        )

    def _planned_intent(
        self,
        request: RuntimeRequest,
        access: _TaskAccess,
        decision: RuntimeDecision,
        selected: _EligibleStrategy,
        *,
        connection: sqlite3.Connection | None = None,
        require_transport: bool = True,
    ) -> tuple[RuntimeIntent, ProviderPlan | None]:
        scope = request.scope
        project_id = scope.project_id
        request_id = request.request_id
        registration = selected.strategy.registration
        binding = _binding(scope, selected.strategy)
        plan = None
        if (
            selected.strategy.provider is not None
            or selected.strategy.adapter_id == ADAPTER_ID
        ):
            if (
                self._providers is None
                or (require_transport and self._provider_transport is None)
                or selected.strategy.provider is None
            ):
                raise RuntimeGatewayError("provider-inference-disabled")
            if (access.task.input_contract_id, access.task.output_contract_id) != (
                INPUT_CONTRACT,
                output_contract(selected.strategy.provider),
            ):
                raise RuntimeGatewayError("provider-task-contract-mismatch")
            plan = prepare(
                self._providers.resolve(
                    selected.strategy.provider.identity, project_id, db=connection
                ),
                selected.strategy.provider,
                request.input,
            )
            requirements = access.task.decision.requirements
            capabilities = plan.model.capabilities
            if (
                requirements.tool_calling
                or not set(requirements.modalities) <= {"text"}
                or (requirements.reasoning and capabilities.reasoning is not True)
                or requirements.min_context_tokens
                > (capabilities.max_context_tokens or 0)
            ):
                raise RuntimeGatewayError("provider-task-capability-mismatch")
            if (
                plan.model.requested_model != binding.model.model_id
                or plan.identity.provider != binding.model.provider_id
            ):
                raise RuntimeGatewayError("provider-model-binding-mismatch")
            if plan.reservation > min(
                access.project.limits.max_cost_usd,
                access.grant.max_cost_usd,
                plan.connection.limits.max_cost_usd,
                access.task.decision.max_cost_usd
                if access.task.decision.max_cost_usd is not None
                else plan.connection.limits.max_cost_usd,
            ):
                raise RuntimeGatewayError("provider-reservation-over-budget")
        return RuntimeIntent(
            **binding.model_dump(),
            project_id=project_id,
            project_version=scope.project_version,
            request_id=request_id,
            mode=access.grant.mode,
            input_sha256=input_digest(request.input),
            reservation_usd=plan.reservation
            if plan is not None
            else registration.option.estimated_cost_usd,
            model_calls=registration.max_model_calls,
            tool_calls=registration.max_tool_calls,
            deadline=request.deadline,
            decision_reasons=decision.reasons,
            evidence_refs=decision.evidence_refs,
            provider_request_sha256=plan.digest if plan is not None else None,
        ), plan

    def _study_choice(
        self,
        access: _TaskAccess,
        ref: StrategyRef,
        *,
        connection: sqlite3.Connection | None = None,
        bound: bool = True,
    ) -> tuple[RuntimeDecision, _EligibleStrategy]:
        scope = access.task.scope
        strategy = self._registry.get_strategy(
            scope.project_id,
            scope.project_version,
            ref,
            connection=connection,
        )
        if (
            strategy is None
            or strategy.provider is None
            or strategy.adapter_id != ADAPTER_ID
            or strategy.registration.max_model_calls != 1
            or strategy.registration.max_tool_calls != 0
            or access.task.decision.task_family
            not in strategy.registration.option.task_families
            or (bound and _binding(scope, strategy) not in access.grant.bindings)
            or self._registry.strategy_state(scope, ref, connection=connection)
            in _DISABLED
        ):
            raise RuntimeGatewayError("study-strategy-unavailable")
        return RuntimeDecision(
            action="execute-baseline"
            if ref == access.project.baseline
            else "execute-approved",
            strategy=ref,
            configuration_sha256=strategy.registration.option.configuration_sha256,
            reasons=("owner-reviewed-study",),
        ), _EligibleStrategy(strategy)

    def _research_choice(
        self,
        access: _TaskAccess,
        ref: StrategyRef,
        candidate: ResearchCandidate | None,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> tuple[RuntimeDecision, _EligibleStrategy]:
        if candidate is None:
            return self._study_choice(access, ref, connection=connection)
        if ref != candidate.ref or candidate.parent == candidate.ref:
            raise RuntimeGatewayError("research-candidate-out-of-scope")
        _, selected = self._study_choice(
            access, candidate.parent, connection=connection, bound=False
        )
        parent = selected.strategy
        assert parent.provider is not None
        mutable = {"system_prompt", "max_output_tokens", "reasoning_effort"}
        schema = candidate.provider.output_schema
        inherited = parent.provider.output_schema
        if candidate.provider.model_dump(
            exclude={*mutable, "output_schema"}
        ) != parent.provider.model_dump(exclude={*mutable, "output_schema"}) or (
            schema != inherited
            and (schema is None or inherited is None or not schema.narrows(inherited))
        ):
            raise RuntimeGatewayError("research-candidate-out-of-scope")
        option = parent.registration.option
        derived = StrategyDefinition.model_validate(
            {
                **parent.model_dump(mode="json"),
                "provider": candidate.provider.model_dump(mode="json"),
                "registration": {
                    **parent.registration.model_dump(mode="json"),
                    "option": {
                        **option.model_dump(mode="json"),
                        "strategy_id": candidate.candidate_id,
                        "version": RESEARCH_CANDIDATE_VERSION,
                    },
                },
            }
        )
        if _binding(access.task.scope, derived) not in access.grant.bindings:
            raise RuntimeGatewayError("study-strategy-unavailable")
        return RuntimeDecision(
            action="execute-approved",
            strategy=candidate.ref,
            configuration_sha256=option.configuration_sha256,
            reasons=("owner-reviewed-research-candidate",),
        ), _EligibleStrategy(derived)

    def research_binding(
        self, scope: DeploymentScope, candidate: ResearchCandidate
    ) -> RuntimeBinding:
        """Return the exact binding a research candidate would be dispatched with."""
        parent = self._registry.get_strategy(
            scope.project_id, scope.project_version, candidate.parent
        )
        if parent is None or parent.provider is None:
            raise RuntimeGatewayError("study-strategy-unavailable")
        return _binding(scope, parent).model_copy(
            update={
                "strategy_id": candidate.candidate_id,
                "strategy_version": RESEARCH_CANDIDATE_VERSION,
            }
        )

    def study_intent(
        self,
        request: RuntimeRequest,
        strategy_ref: StrategyRef,
        *,
        max_cost: Decimal,
        candidate: ResearchCandidate | None = None,
    ) -> RuntimeIntent:
        """Plan one exact research attempt without authority, keys, or dispatch."""
        scope = request.scope
        if candidate is not None:
            binding = self.research_binding(scope, candidate)
        else:
            strategy = self._registry.get_strategy(
                scope.project_id, scope.project_version, strategy_ref
            )
            if strategy is None:
                raise RuntimeGatewayError("study-strategy-unavailable")
            binding = _binding(scope, strategy)
        provisional = RuntimeAuthorization(
            authorization_id="provisional-study",
            project_id=scope.project_id,
            project_version=scope.project_version,
            mode="research",
            bindings=(binding,),
            intent_sha256="0" * 64,
            expires_at=request.deadline,
            max_requests=1,
            max_model_calls=1,
            max_tool_calls=0,
            max_cost_usd=max_cost,
        )
        access = self._task_access(request, provisional)
        self._verify_deadline(request, provisional)
        decision, selected = self._research_choice(access, strategy_ref, candidate)
        return self._planned_intent(
            request,
            access,
            decision,
            selected,
            require_transport=False,
        )[0]

    def check_study_capacity(
        self,
        scope: DeploymentScope,
        intents: tuple[RuntimeIntent, ...],
        *,
        connection: sqlite3.Connection,
    ) -> tuple[ProviderCapacityIssue, ...]:
        """Check the frozen schedule using current bindings and the dispatch ledger."""
        project = self._registry.get_project(
            scope.project_id, scope.project_version, connection=connection
        )
        if project is None or self._providers is None:
            raise RuntimeGatewayError("study-strategy-unavailable")
        limits: dict[str, ProviderLimits] = {}
        for identity in dict.fromkeys(intent.provider for intent in intents):
            if identity is None:
                raise RuntimeGatewayError("study-provider-binding-required")
            record, _, _ = self._providers.resolve(
                identity, scope.project_id, db=connection
            )
            limits[record.ref.identity] = record.limits
        return self._ledger.check_provider_schedule(
            connection,
            scope.project_id,
            intents,
            limits,
            project_max_requests=project.limits.max_requests,
            project_max_cost=project.limits.max_cost_usd,
            project_max_model_calls=project.limits.max_model_calls,
        )

    def execute_study_attempt(
        self,
        request: RuntimeRequest,
        intent: RuntimeIntent,
        *,
        authority_id: str,
        expires_at: datetime,
        cancelled: Callable[[], bool],
        candidate: ResearchCandidate | None = None,
        budget: BudgetGuard | None = None,
    ) -> RuntimeResult:
        """Host-worker entry point for one previously frozen and approved attempt.

        A budget guard runs inside every admission and dispatch transaction, so
        a shared research budget is reserved atomically with the ledger.
        """
        scope = request.scope
        grant = RuntimeAuthorization(
            authorization_id=authority_id,
            project_id=scope.project_id,
            project_version=scope.project_version,
            mode="research",
            bindings=(intent.binding,),
            intent_sha256=intent.digest,
            expires_at=expires_at,
            max_requests=1,
            max_model_calls=1,
            max_tool_calls=0,
            max_cost_usd=intent.reservation_usd,
        )
        access = self._task_access(request, grant)
        ref = _ref(intent)
        decision, selected = self._research_choice(access, ref, candidate)
        expected = _review_digest(authority_id, intent)
        prior = self._ledger.get(scope.project_id, request.request_id)
        if prior is not None:
            return self._replay(request, access, prior, expected)
        if cancelled():
            raise RuntimeGatewayError("study-job-cancelled")
        self._verify_deadline(request, grant)
        current, _ = self._planned_intent(request, access, decision, selected)
        if current.digest != intent.digest:
            raise RuntimeGatewayError("study-intent-changed")
        self._ledger.register_authorization(grant)
        return self._dispatch(
            request,
            access,
            decision,
            selected,
            expected,
            study_choice=lambda connection: self._research_choice(
                access, ref, candidate, connection=connection
            ),
            study_cancelled=cancelled,
            budget=budget,
        )

    def _dispatch(
        self,
        request: RuntimeRequest,
        access: _TaskAccess,
        decision: RuntimeDecision,
        selected: _EligibleStrategy,
        reviewed_decision_sha256: str | None,
        *,
        study_choice: Callable[
            [sqlite3.Connection], tuple[RuntimeDecision, _EligibleStrategy]
        ]
        | None = None,
        study_cancelled: Callable[[], bool] | None = None,
        on_capacity_refusal: Callable[[ProviderCapacityError], None] | None = None,
        budget: BudgetGuard | None = None,
    ) -> RuntimeResult:
        project_id = request.scope.project_id
        request_id = request.request_id
        authorization_id = access.grant.authorization_id
        intent, plan = self._planned_intent(request, access, decision, selected)
        if plan is not None and reviewed_decision_sha256 is None:
            raise RuntimeGatewayError("provider-review-required")
        if reviewed_decision_sha256 is not None and reviewed_decision_sha256 != (
            _review_digest(authorization_id, intent)
        ):
            raise RuntimeGatewayError("reviewed-decision-changed")

        def still_eligible(connection: sqlite3.Connection) -> None:
            if study_cancelled is not None and study_cancelled():
                raise RuntimeGatewayError("study-job-cancelled")
            if reviewed_decision_sha256 is not None:
                current, choice = (
                    self._select(request, access, connection=connection)
                    if study_choice is None
                    else study_choice(connection)
                )
                if choice != selected or current != decision:
                    raise RuntimeGatewayError("reviewed-decision-changed")
                if plan is not None:
                    rebuilt, _ = self._planned_intent(
                        request, access, current, selected, connection=connection
                    )
                    if rebuilt != intent:
                        raise RuntimeGatewayError("reviewed-decision-changed")
                    limits = access.project.limits
                    self._ledger.check_provider_limits(
                        connection,
                        intent,
                        plan.connection.limits,
                        project_max_requests=limits.max_requests,
                        project_max_cost=limits.max_cost_usd,
                        project_max_model_calls=limits.max_model_calls,
                    )
                if budget is not None:
                    budget(connection, intent)
            elif selected not in self._eligible(access, connection=connection):
                raise RuntimeGatewayError("strategy-ineligible")

        try:
            admission = self._ledger.admit(
                authorization_id, intent, validate=still_eligible
            )
        except (RuntimeGatewayError, RuntimeLedgerError, ProviderError):
            prior = self._ledger.get(project_id, request_id)
            if prior is not None:
                return self._replay(request, access, prior, reviewed_decision_sha256)
            raise
        if not admission.created:
            return self._replay(
                request,
                access,
                admission.attempt,
                reviewed_decision_sha256,
            )
        try:
            self._ledger.check_ready(project_id, request_id, validate=still_eligible)
        except (RuntimeGatewayError, RuntimeLedgerError, ProviderError) as exc:
            refusal = self._cancel_refusal(project_id, request_id, decision, exc.code)
            if (
                isinstance(exc, ProviderCapacityError)
                and on_capacity_refusal is not None
            ):
                on_capacity_refusal(exc)
            return refusal
        try:
            backend: ProtectedBackend
            if plan is not None:
                assert (
                    self._providers is not None and self._provider_transport is not None
                )
                backend = BoundProvider(plan, self._providers, self._provider_transport)
            else:
                backend = self._adapters[selected.strategy.adapter_id](intent)
        except Exception:
            return self._cancel_refusal(
                project_id, request_id, decision, "adapter-unavailable"
            )
        try:
            timeout = min(
                access.project.limits.call_timeout_seconds,
                (intent.deadline - self._now()).total_seconds(),
                plan.timeout if plan is not None else float("inf"),
            )
            if timeout <= 0:
                raise RuntimeGatewayError("deadline")
            dispatch = self._ledger.begin_dispatch(
                project_id,
                request_id,
                actual_input_sha256=input_digest(request.input),
                effective_timeout_seconds=timeout,
                validate=still_eligible,
            )
        except (RuntimeGatewayError, RuntimeLedgerError, ProviderError) as exc:
            refusal = self._cancel_refusal(project_id, request_id, decision, exc.code)
            if (
                isinstance(exc, ProviderCapacityError)
                and on_capacity_refusal is not None
            ):
                on_capacity_refusal(exc)
            return refusal
        return self._observe(request, access, decision, backend, dispatch)

    def _observe(
        self,
        request: RuntimeRequest,
        access: _TaskAccess,
        decision: RuntimeDecision,
        backend: ProtectedBackend,
        dispatch: RuntimeAttempt,
    ) -> RuntimeResult:
        intent = dispatch.intent
        project_id = intent.project_id
        request_id = intent.request_id
        assert dispatch.dispatch_sha256 is not None
        assert dispatch.effective_timeout_seconds is not None
        started = self._clock()
        try:
            result = ExecutionResult.model_validate(
                backend.execute(
                    case_id=request_id,
                    input_data=_JSON.validate_python(request.input),
                    timeout_seconds=dispatch.effective_timeout_seconds,
                )
            )
            if result.case_id != request_id:
                raise ValueError("execution case identity mismatch")
        except Exception:
            try:
                attempt = self._ledger.mark_uncertain(project_id, request_id)
            except RuntimeLedgerError:
                attempt = dispatch
            return RuntimeResult(
                status="uncertain",
                decision=decision,
                attempt=attempt,
                error_code="unobserved-dispatch",
            )
        timed_out = (
            result.status == "timeout"
            or self._now() >= intent.deadline
            or self._clock() - started >= dispatch.effective_timeout_seconds
        )
        metrics = result.metrics
        telemetry = backend.telemetry if isinstance(backend, BoundProvider) else None
        breached = (
            (metrics.cost_usd is not None and metrics.cost_usd > intent.reservation_usd)
            or (
                metrics.model_calls is not None
                and metrics.model_calls > intent.model_calls
            )
            or (
                metrics.tool_calls is not None
                and metrics.tool_calls > intent.tool_calls
            )
            or (
                metrics.model_calls == 0
                and bool(metrics.input_tokens or metrics.output_tokens)
            )
        )
        valid_output = (
            result.status == "success"
            and not timed_out
            and not breached
            and result.output is not None
            and _check_contract(access.check_output, result.output)
        )
        receipt = dispatch
        try:
            receipt = self._ledger.note_response(project_id, request_id)
            receipt = self._ledger.record_observation(
                project_id,
                request_id,
                RuntimeObservation(
                    dispatch_sha256=dispatch.dispatch_sha256,
                    status="timeout" if timed_out else result.status,
                    metrics=metrics,
                    output_valid=valid_output,
                    provider=telemetry,
                ),
            )
            receipt = self._ledger.settle(project_id, request_id)
        except RuntimeLedgerError:
            return RuntimeResult(
                status="uncertain",
                decision=decision,
                attempt=receipt,
                error_code="observation-not-settled",
            )
        if timed_out:
            return RuntimeResult(
                status="uncertain",
                decision=decision,
                attempt=receipt,
                error_code=telemetry.error_code
                if telemetry and telemetry.error_code
                else "dispatch-timeout",
            )
        if not valid_output or receipt.cancel_requested:
            code = (
                "invalid-output" if result.status == "success" else "execution-failed"
            )
            if receipt.cancel_requested:
                code = "cancelled"
            elif breached:
                code = "accounting-breach"
            elif telemetry is not None and telemetry.error_code is not None:
                code = telemetry.error_code
            return RuntimeResult(
                status="failed",
                decision=decision,
                attempt=receipt,
                error_code=code,
            )
        return RuntimeResult(
            status="executed", decision=decision, attempt=receipt, output=result.output
        )

    def _cancel_refusal(
        self, project_id: str, request_id: str, decision: RuntimeDecision, code: str
    ) -> RuntimeResult:
        attempt = self._ledger.cancel(project_id, request_id)
        return RuntimeResult(
            status="refused", decision=decision, attempt=attempt, error_code=code
        )

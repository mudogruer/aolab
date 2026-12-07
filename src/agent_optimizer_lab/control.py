"""Owner-operated authorization and execution accounting for one process."""

import hashlib
import json
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Literal, Never, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    ExecutionResult,
    JsonData,
    JsonValue,
    MetricResult,
    NonNegativeFloat,
    RequiredText,
    _money_sum,
)

_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
_JSON = TypeAdapter[JsonValue](JsonData)
_MODEL_CALLS = TypeAdapter[Count | None](Count | None)
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type BackendIdentity = tuple[str, str, str]


class ModelAccess(BaseModel):
    """A provider and model must be authorized as a pair."""

    model_config = _CONFIG

    provider_id: RequiredText
    model_id: RequiredText


class ControlPolicy(BaseModel):
    """Immutable policy and total resource limits for one control plane."""

    model_config = _CONFIG

    version: RequiredText
    scopes: frozenset[RequiredText] = Field(min_length=1)
    strategy_ids: frozenset[RequiredText] = Field(min_length=1)
    allowed_models: tuple[ModelAccess, ...]
    evaluator_sha256: Digest
    max_cost_usd: CostUsd
    max_requests: Count = Field(gt=0)
    max_iterations: Count = Field(gt=0)
    deadline: AwareDatetime
    call_timeout_seconds: NonNegativeFloat = Field(gt=0)


class ExecutionIntent(BaseModel):
    """Owner-reviewed identity, provenance, and reservation of one operation."""

    model_config = _CONFIG

    experiment_id: RequiredText
    experiment_version: Count = Field(default=1, gt=0)
    scope: RequiredText
    strategy_id: RequiredText
    case_id: RequiredText
    model: ModelAccess
    iteration: Count = Field(gt=0)
    input_sha256: Digest
    dataset_sha256: Digest
    configuration_sha256: Digest
    evaluator_sha256: Digest
    reservation_usd: CostUsd

    @property
    def digest(self) -> str:
        return _digest(self.model_dump(mode="json"))


class ExecutionApproval(BaseModel):
    """An explicit owner decision about one intent under one policy version."""

    model_config = _CONFIG

    approval_id: RequiredText
    policy_version: RequiredText
    intent_sha256: Digest
    expires_at: AwareDatetime


class PromotionApplicability(BaseModel):
    """Exact task, dataset, and model to which a promotion applies."""

    model_config = _CONFIG

    task_family: RequiredText
    dataset_id: RequiredText
    dataset_sha256: Digest
    dataset_revision: RequiredText | None = None
    model: ModelAccess | None = None


class CandidateReview(BaseModel):
    """A recorded owner decision to approve or reject one candidate."""

    model_config = _CONFIG

    approval_id: RequiredText | None = None
    policy_version: RequiredText
    scope: RequiredText
    strategy_id: RequiredText
    strategy_version: RequiredText
    applicability: PromotionApplicability
    configuration_sha256: Digest
    evaluator_sha256: Digest
    evidence_experiment_id: RequiredText
    evidence_version: Count = Field(gt=0)
    evidence_sha256: Digest
    evidence_source: Literal["empirical", "synthetic"]
    outcome: Literal["PASS", "FAIL", "INCONCLUSIVE"]
    decision: Literal["approve", "reject"]


class AuditEvent(BaseModel):
    """One ordered control decision. Payloads and credentials are excluded."""

    model_config = _CONFIG

    sequence: Count = Field(gt=0)
    policy_version: RequiredText
    event: RequiredText
    reason: RequiredText
    scope: RequiredText | None = None
    experiment_id: RequiredText | None = None
    configuration_sha256: Digest | None = None
    evidence_sha256: Digest | None = None
    requests_used: Count
    accounted_usd: CostUsd
    model_calls: Count | None = None


class ControlRefusal(RuntimeError):
    """The protected boundary refused an operation before dispatch."""


class ProtectedBackend(Protocol):
    """Host-installed adapter for at most one request, with a transport timeout."""

    def execute(
        self, *, case_id: str, input_data: JsonValue, timeout_seconds: float
    ) -> ExecutionResult: ...


class PromotionEvidenceVerifier(Protocol):
    """Host-installed authority for checking one proposed promotion."""

    def verify(self, review: CandidateReview) -> bool: ...


class AuthorizedAdapter:
    """The optimizer-facing operation. The host retains approval and policy methods."""

    def __init__(
        self, dispatch: Callable[[str, str, JsonValue], ExecutionResult], token: str
    ) -> None:
        self._dispatch = dispatch
        self._token = token

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        return self._dispatch(self._token, case_id, input_data)


class ProtectedControlPlane:
    """Authorize, account, and audit host-installed execution in one process.

    The host keeps this object and passes only a bound AuthorizedAdapter to
    cooperating code. Python introspection is outside this trust boundary.
    """

    def __init__(
        self,
        policy: ControlPolicy,
        backends: Mapping[BackendIdentity, ProtectedBackend],
        *,
        evidence_verifier: PromotionEvidenceVerifier | None = None,
        now: Callable[[], datetime] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = ControlPolicy.model_validate(policy)
        self._backends = dict(backends)
        self._evidence_verifier = evidence_verifier
        self._now = now if now is not None else lambda: datetime.now(UTC)
        self._clock = clock
        self._lock = threading.Lock()
        self._permits: dict[str, tuple[ExecutionIntent, ExecutionApproval]] = {}
        self._used_approvals: set[str] = set()
        self._requests = 0
        self._accounted = Decimal(0)
        self._breach = False
        self._events: list[AuditEvent] = []
        self._promoted: dict[str, list[CandidateReview]] = {}

    @property
    def policy(self) -> ControlPolicy:
        """Return the immutable policy used for admission."""
        return self._policy

    def authorize(
        self, intent: ExecutionIntent, approval: ExecutionApproval | None
    ) -> AuthorizedAdapter:
        """Bind one explicit approval to one future execution."""
        with self._lock:
            try:
                intent = ExecutionIntent.model_validate(intent)
                if approval is not None:
                    approval = ExecutionApproval.model_validate(approval)
            except ValueError:
                self._refuse("invalid authorization contract")
            if approval is None:
                self._refuse("missing execution approval", intent)
            if (
                approval.policy_version != self._policy.version
                or approval.intent_sha256 != intent.digest
                or approval.approval_id in self._used_approvals
            ):
                self._refuse("approval does not match this intent and policy", intent)
            self._check_intent(intent)
            if not self._now() < approval.expires_at <= self._policy.deadline:
                self._refuse("execution approval deadline is invalid", intent)
            token = secrets.token_urlsafe(32)
            self._used_approvals.add(approval.approval_id)
            self._permits[token] = (intent, approval)
            self._audit("approved", "owner approval bound to intent", intent)
        return AuthorizedAdapter(self._execute, token)

    def _check_intent(self, intent: ExecutionIntent) -> None:
        if intent.scope not in self._policy.scopes:
            self._refuse("experiment scope is not allowed", intent)
        if intent.strategy_id not in self._policy.strategy_ids:
            self._refuse("strategy is not allowed", intent)
        if intent.evaluator_sha256 != self._policy.evaluator_sha256:
            self._refuse("evaluation protocol does not match policy", intent)
        if intent.iteration > self._policy.max_iterations:
            self._refuse("iteration limit exceeded", intent)
        if intent.model not in self._policy.allowed_models:
            self._refuse(
                "provider and model pair is not available under policy", intent
            )
        if _backend_identity(intent) not in self._backends:
            self._refuse("execution configuration has no approved backend", intent)

    def _execute(
        self, token: str, case_id: str, input_data: JsonValue
    ) -> ExecutionResult:
        try:
            snapshot = _JSON.validate_python(input_data)
            fingerprint = _digest(snapshot)
        except (ValueError, RecursionError):
            with self._lock:
                self._refuse("execution input is not valid JSON")

        with self._lock:
            permit = self._permits.get(token)
            if permit is None:
                self._refuse("missing, invalid, or consumed authorization")
            intent, approval = permit
            if case_id != intent.case_id or fingerprint != intent.input_sha256:
                self._refuse("execution input differs from the approved intent", intent)
            remaining = (
                min(approval.expires_at, self._policy.deadline) - self._now()
            ).total_seconds()
            if remaining <= 0:
                self._refuse("execution deadline expired", intent)
            if self._breach:
                self._refuse("settlement breach blocks execution", intent)
            if self._requests >= self._policy.max_requests:
                self._refuse("request limit blocks execution", intent)
            reservation = _money_sum((self._accounted, intent.reservation_usd))
            if reservation > self._policy.max_cost_usd:
                self._refuse("resource budget exhausted", intent)
            self._requests += 1
            self._accounted = reservation
            del self._permits[token]
            self._audit("reserved", "one request reserved", intent)

        backend = self._backends[_backend_identity(intent)]
        timeout = min(remaining, self._policy.call_timeout_seconds)
        started = self._clock()
        result, call_breach = self._invoke(backend, case_id, snapshot, timeout)
        calls = result.metrics.model_calls
        if call_breach is None:
            if calls is None:
                call_breach = "missing model-call telemetry"
            elif calls > 1:
                call_breach = "model-call count exceeds dispatch authorization"
            elif calls == 0 and (
                result.metrics.input_tokens or result.metrics.output_tokens
            ):
                call_breach = "zero model calls contradict reported model tokens"
        over_time = self._clock() - started > timeout or self._now() >= min(
            approval.expires_at, self._policy.deadline
        )
        with self._lock:
            reported = result.metrics.cost_usd
            if reported is not None:
                self._accounted = _money_sum(
                    (self._accounted, reported, intent.reservation_usd.copy_negate())
                )
            over_budget = reported is not None and reported > intent.reservation_usd
            if over_budget or call_breach is not None:
                self._breach = True
            self._audit(
                "settled",
                "reservation retained" if reported is None else "reported cost settled",
                intent,
                model_calls=calls,
            )
            if over_budget:
                self._audit(
                    "settlement_breach",
                    "reported cost exceeded reservation",
                    intent,
                    model_calls=calls,
                )
            if call_breach is not None:
                self._audit(
                    "settlement_breach",
                    call_breach,
                    intent,
                    model_calls=calls,
                )
            if over_time:
                self._audit(
                    "timeout",
                    "backend returned after the execution deadline",
                    intent,
                    model_calls=calls,
                )
        if over_budget:
            return _failure(
                case_id, "backend exceeded its reservation", metrics=result.metrics
            )
        if over_time:
            return _failure(
                case_id,
                "backend returned after timeout",
                timeout=True,
                metrics=result.metrics,
            )
        if call_breach is not None and result.status == "success":
            return _failure(case_id, call_breach, metrics=result.metrics)
        return result

    @staticmethod
    def _invoke(
        backend: ProtectedBackend, case_id: str, snapshot: JsonValue, timeout: float
    ) -> tuple[ExecutionResult, str | None]:
        try:
            value = backend.execute(
                case_id=case_id, input_data=snapshot, timeout_seconds=timeout
            )
            if not isinstance(value, ExecutionResult):
                return _failure(case_id, "backend returned an invalid execution"), None
            if value.case_id != case_id:
                return _failure(case_id, "backend returned the wrong case"), None
            call_breach = None
            if isinstance(value.metrics, MetricResult):
                try:
                    _MODEL_CALLS.validate_python(value.metrics.model_calls)
                except ValueError:
                    call_breach = "invalid model-call telemetry"
                    metrics = value.metrics.model_copy(update={"model_calls": None})
                    value = value.model_copy(update={"metrics": metrics})
            result = ExecutionResult.model_validate(value)
            return result, call_breach
        except TimeoutError:
            return _failure(case_id, "backend timed out", timeout=True), None
        except Exception:
            return _failure(case_id, "backend execution failed"), None

    def review_candidate(self, review: CandidateReview) -> None:
        """Apply an owner decision subject to policy and trusted promotion evidence."""
        with self._lock:
            try:
                review = CandidateReview.model_validate(review)
            except ValueError:
                self._refuse("invalid candidate review")
            if review.approval_id is None:
                self._refuse(
                    "missing owner approval for candidate review", review=review
                )
            if (
                review.approval_id in self._used_approvals
                or review.policy_version != self._policy.version
                or review.scope not in self._policy.scopes
                or review.strategy_id not in self._policy.strategy_ids
                or review.evaluator_sha256 != self._policy.evaluator_sha256
                or (
                    review.decision == "approve"
                    and review.applicability.model is not None
                    and review.applicability.model not in self._policy.allowed_models
                )
                or self._now() >= self._policy.deadline
            ):
                self._refuse("candidate review conflicts with policy", review=review)
            if review.decision == "approve":
                if review.outcome != "PASS" or review.evidence_source != "empirical":
                    self._refuse(
                        "promotion requires a verified empirical pass", review=review
                    )
                if self._evidence_verifier is None:
                    self._refuse(
                        "promotion evidence verifier is unavailable", review=review
                    )
                try:
                    verified = self._evidence_verifier.verify(review)
                except Exception:
                    verified = False
                if verified is not True:
                    self._refuse(
                        "promotion evidence could not be verified", review=review
                    )
                if self._now() >= self._policy.deadline:
                    self._refuse("candidate review deadline expired", review=review)
            self._used_approvals.add(review.approval_id)
            if review.decision == "reject":
                self._audit("rejected", "owner rejected candidate", review=review)
                return
            self._promoted.setdefault(review.scope, []).append(review)
            self._audit("promoted", "owner approved candidate", review=review)

    def rollback(self, *, scope: str, current_sha256: str) -> CandidateReview | None:
        """Restore the preceding promotion, or the unconfigured state."""
        with self._lock:
            history = self._promoted.get(scope)
            if not history or history[-1].configuration_sha256 != current_sha256:
                self._refuse("rollback target differs from the active promotion")
            removed = history.pop()
            self._audit(
                "rolled_back", "owner reverted active promotion", review=removed
            )
            return history[-1] if history else None

    def active_candidate(self, scope: str) -> CandidateReview | None:
        with self._lock:
            history = self._promoted.get(scope)
            return history[-1] if history else None

    def audit_events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def _refuse(
        self,
        message: str,
        intent: ExecutionIntent | None = None,
        *,
        review: CandidateReview | None = None,
    ) -> Never:
        self._audit("refused", message, intent, review=review)
        raise ControlRefusal(message)

    def _audit(
        self,
        event: str,
        reason: str,
        intent: ExecutionIntent | None = None,
        *,
        review: CandidateReview | None = None,
        model_calls: int | None = None,
    ) -> None:
        subject = intent if intent is not None else review
        self._events.append(
            AuditEvent(
                sequence=len(self._events) + 1,
                policy_version=self._policy.version,
                event=event,
                reason=reason,
                scope=subject.scope if subject else None,
                experiment_id=(
                    intent.experiment_id
                    if intent
                    else review.evidence_experiment_id
                    if review
                    else None
                ),
                configuration_sha256=subject.configuration_sha256 if subject else None,
                evidence_sha256=review.evidence_sha256 if review else None,
                requests_used=self._requests,
                accounted_usd=self._accounted,
                model_calls=model_calls,
            )
        )


def input_digest(input_data: JsonValue) -> str:
    """Return the canonical digest used to bind one visible execution input."""
    return _digest(_JSON.validate_python(input_data))


def _backend_identity(intent: ExecutionIntent) -> BackendIdentity:
    return intent.model.provider_id, intent.model.model_id, intent.configuration_sha256


def _digest(value: JsonValue) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _failure(
    case_id: str,
    reason: str,
    *,
    timeout: bool = False,
    metrics: MetricResult | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        case_id=case_id,
        status="timeout" if timeout else "error",
        error_message=reason,
        metrics=metrics if metrics is not None else MetricResult(),
    )

"""Typed HTTP client for the AOLAB v1 service."""

import json
import math
import re
from collections.abc import Mapping
from http.client import HTTPException, HTTPMessage
from typing import IO, Literal
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import BaseModel, TypeAdapter, ValidationError

from agent_optimizer_lab.contracts import Count
from agent_optimizer_lab.memory import EvidenceSignal, ExperimentRecord
from agent_optimizer_lab.optimization.workflow import (
    OptimizationPlan,
    OptimizationReport,
)
from agent_optimizer_lab.providers.catalog import (
    ConnectionDefinition,
    ConnectionDiagnostic,
    ConnectionRecord,
    CredentialStatus,
    PricingProfile,
    ProviderModel,
    RecordRef,
)
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel
from agent_optimizer_lab.runtime.gateway import (
    RuntimeDecision,
    RuntimeRequest,
    RuntimeResult,
    RuntimeReview,
)
from agent_optimizer_lab.runtime.ledger import (
    RuntimeAttempt,
    RuntimeAuditEvent,
    RuntimeAuthorization,
    RuntimeUsage,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    StrategyDefinition,
    TaskDefinition,
)
from agent_optimizer_lab.service.comparative import (
    ComparisonApproval,
    ComparisonHistoryEntry,
    ComparisonProgress,
    ComparisonSubmission,
    FreezeComparison,
)
from agent_optimizer_lab.service.comparative_metrics import ComparisonReport
from agent_optimizer_lab.service.fixture_optimization import (
    FixtureOptimizationRequest,
    HeldOutReview,
    HeldOutReviewOptions,
    HeldOutReviewRequest,
)
from agent_optimizer_lab.service.jobs import JobReceipt, JobSubmission
from agent_optimizer_lab.service.provider_studies import (
    FreezeStudy,
    StudyAnalysisView,
    StudyApproval,
    StudyDraft,
    StudyPreflight,
    StudyReport,
    StudyReportView,
    SuiteAvailability,
)
from agent_optimizer_lab.service.research_assets import (
    AssetDraft,
    AssetRevision,
    PromptPreview,
    PromptStrategyRegistration,
    PublishAsset,
    ResolvedPrompt,
    WritePromptDraft,
)
from agent_optimizer_lab.service.workspace import (
    BenchmarkCatalogEntry,
    ServiceSession,
    StrategyConfigurationDigest,
    StrategyConfigurationInput,
    WorkspaceCapabilities,
    WorkstationStatus,
)

type JobKind = Literal["experiment", "optimization"]
type Query = Mapping[str, str | int | None]
_ID = TypeAdapter(PublicId)
_COUNT = TypeAdapter(Count)
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_SAFE_PATH = re.compile(r"(?:/[A-Za-z0-9_~-][A-Za-z0-9_.~-]*)*/?")


class Page[T](ResearchModel):
    """One validated page of a versioned discovery or audit endpoint."""

    items: tuple[T, ...]
    next_offset: Count | None


class ServiceStatus(ResearchModel):
    status: Literal["ok", "ready"]


class _APIError(ResearchModel):
    code: PublicId
    request_id: PublicId | None = None


class _RuntimeSubmission(ResearchModel):
    request: RuntimeRequest
    authorization_id: PublicId | None = None


class _ReviewedRuntimeSubmission(_RuntimeSubmission):
    reviewed_decision_sha256: Digest


class AOLABError(RuntimeError):
    """A sanitized server, transport, or response-validation failure."""

    def __init__(
        self,
        code: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        self.code = code
        self.status_code = status_code
        self.request_id = request_id
        super().__init__(code)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> None:
        return None


def _base_url(value: str) -> str:
    invalid = ValueError("base URL must be an absolute HTTP(S) service URL")
    if not value.isascii() or any(
        character.isspace() or ord(character) < 32 or character in "\\?#"
        for character in value
    ):
        raise invalid
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise invalid from None
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or "%" in parsed.netloc
        or port == 0
        or _SAFE_PATH.fullmatch(parsed.path) is None
    ):
        raise invalid
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


def _page_query(
    project_id: str | None,
    limit: int,
    offset: int,
    *,
    project_version: int | None = None,
) -> Query:
    return {
        "project_id": project_id,
        "project_version": project_version,
        "limit": _COUNT.validate_python(limit),
        "offset": _COUNT.validate_python(offset),
    }


def _scope_query(scope: DeploymentScope, authorization_id: str | None) -> Query:
    scope = DeploymentScope.model_validate(scope)
    return {
        "project_id": scope.project_id,
        "project_version": scope.project_version,
        "task_id": scope.task_id,
        "task_version": scope.task_version,
        "authorization_id": authorization_id,
    }


def _jobs(kind: JobKind) -> str:
    if kind == "experiment":
        return "/v1/experiments"
    if kind == "optimization":
        return "/v1/optimization-jobs"
    raise ValueError("job kind must be experiment or optimization")


def _connection_path(connection: RecordRef) -> str:
    value = RecordRef.model_validate(connection)
    return f"/v1/provider-connections/{value.identity}/revisions/{value.revision}"


class AOLAB:
    """Client for a private AOLAB service with per-call socket timeouts.

    Pass an API key for protected endpoints. Use HTTPS outside a trusted
    network. Every method sends at most one request. Repeat an execution or
    job ID with the same request to inspect its existing receipt.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        timeout: float = 30.0,
    ) -> None:
        self._base_url = _base_url(base_url)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
            or not math.isfinite(timeout)
        ):
            raise ValueError("timeout must be a positive finite number")
        if api_key is not None and (
            not api_key or any(not 33 <= ord(char) <= 126 for char in api_key)
        ):
            raise ValueError("API key must be a nonempty bearer token")
        self._api_key = api_key
        self._timeout = timeout
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _request[T](
        self,
        method: Literal["GET", "POST", "PUT"],
        path: str,
        schema: type[T] | TypeAdapter[T],
        *,
        query: Query | None = None,
        body: BaseModel | None = None,
        wire_body: bytes | None = None,
        public: bool = False,
    ) -> T:
        headers = {"Accept": "application/json"}
        if not public:
            if self._api_key is None:
                raise AOLABError("missing-api-key")
            headers["Authorization"] = f"Bearer {self._api_key}"
        if body is not None or wire_body is not None:
            headers["Content-Type"] = "application/json"
        parameters = urlencode(
            {key: value for key, value in (query or {}).items() if value is not None}
        )
        target = f"{self._base_url}{path}" + (f"?{parameters}" if parameters else "")
        request = Request(
            target,
            data=body.model_dump_json().encode("utf-8")
            if body is not None
            else wire_body,
            method=method,
            headers=headers,
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                status = response.status
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            raise self._error(exc) from None
        except (OSError, HTTPException):
            raise AOLABError("transport-error") from None
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise AOLABError("response-too-large", status_code=status)
        try:
            if isinstance(schema, TypeAdapter):
                return schema.validate_json(raw)
            return TypeAdapter(schema).validate_json(raw)
        except ValidationError:
            raise AOLABError("invalid-response", status_code=status) from None

    @staticmethod
    def _error(response: HTTPError) -> AOLABError:
        try:
            with response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw) <= _MAX_RESPONSE_BYTES:
                    payload = _APIError.model_validate_json(raw)
                    return AOLABError(
                        payload.code,
                        status_code=response.code,
                        request_id=payload.request_id,
                    )
        except (OSError, HTTPException, ValidationError):
            pass
        return AOLABError("http-error", status_code=response.code)

    def health(self) -> ServiceStatus:
        return self._request("GET", "/health", ServiceStatus, public=True)

    def ready(self) -> ServiceStatus:
        return self._request("GET", "/ready", ServiceStatus, public=True)

    def provider_connections(self) -> tuple[ConnectionRecord, ...]:
        return self._request(
            "GET",
            "/v1/provider-connections",
            TypeAdapter(tuple[ConnectionRecord, ...]),
        )

    def register_provider_connection(
        self, definition: ConnectionDefinition
    ) -> ConnectionRecord:
        return self._request(
            "POST", "/v1/provider-connections", ConnectionRecord, body=definition
        )

    def put_provider_key(
        self, connection: RecordRef, *, credential_revision: int, api_key: str
    ) -> CredentialStatus:
        base = urlsplit(self._base_url)
        if base.scheme != "https" and base.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise AOLABError("provider-management-requires-https")
        return self._request(
            "PUT",
            f"{_connection_path(connection)}/credential",
            CredentialStatus,
            query={"credential_revision": credential_revision},
            wire_body=json.dumps({"api_key": api_key}).encode("utf-8"),
        )

    def discover_provider_models(self, connection: RecordRef) -> ConnectionDiagnostic:
        return self._request(
            "POST", f"{_connection_path(connection)}/diagnostic", ConnectionDiagnostic
        )

    def provider_models(self, connection_id: str) -> tuple[ProviderModel, ...]:
        return self._request(
            "GET",
            "/v1/provider-models",
            TypeAdapter(tuple[ProviderModel, ...]),
            query={"connection_id": connection_id},
        )

    def register_provider_model(self, profile: ProviderModel) -> ProviderModel:
        return self._request("POST", "/v1/provider-models", ProviderModel, body=profile)

    def provider_prices(self, connection_id: str) -> tuple[PricingProfile, ...]:
        return self._request(
            "GET",
            "/v1/provider-prices",
            TypeAdapter(tuple[PricingProfile, ...]),
            query={"connection_id": connection_id},
        )

    def register_provider_price(self, price: PricingProfile) -> PricingProfile:
        return self._request("POST", "/v1/provider-prices", PricingProfile, body=price)

    def comparison_history(self, project_id: str) -> tuple[ComparisonHistoryEntry, ...]:
        return self._request(
            "GET",
            "/v1/comparisons",
            TypeAdapter(tuple[ComparisonHistoryEntry, ...]),
            query={"project_id": project_id},
        )

    def preflight_comparison(
        self, submission: ComparisonSubmission
    ) -> ComparisonProgress:
        return self._request(
            "POST", "/v1/comparisons/preflight", ComparisonProgress, body=submission
        )

    def freeze_comparison(self, submission: FreezeComparison) -> ComparisonProgress:
        return self._request(
            "POST", "/v1/comparisons/freeze", ComparisonProgress, body=submission
        )

    def approve_comparison(
        self, project_id: str, comparison_id: str, approval: ComparisonApproval
    ) -> JobReceipt:
        return self._request(
            "POST",
            f"/v1/comparisons/{_ID.validate_python(comparison_id)}/approve",
            JobReceipt,
            query={"project_id": project_id},
            body=approval,
        )

    def comparison_progress(
        self, project_id: str, comparison_id: str
    ) -> ComparisonProgress:
        return self._request(
            "GET",
            f"/v1/comparisons/{_ID.validate_python(comparison_id)}/progress",
            ComparisonProgress,
            query={"project_id": project_id},
        )

    def comparison_report(
        self, project_id: str, comparison_id: str
    ) -> ComparisonReport:
        return self._request(
            "GET",
            f"/v1/comparisons/{_ID.validate_python(comparison_id)}/report",
            ComparisonReport,
            query={"project_id": project_id},
        )

    def provider_study_suites(self, project_id: str) -> tuple[SuiteAvailability, ...]:
        return self._request(
            "GET",
            "/v1/provider-studies/suites",
            TypeAdapter(tuple[SuiteAvailability, ...]),
            query={"project_id": project_id},
        )

    def preflight_study(self, draft: StudyDraft) -> StudyPreflight:
        return self._request(
            "POST", "/v1/provider-studies/preflight", StudyPreflight, body=draft
        )

    def freeze_study(self, freeze: FreezeStudy) -> StudyPreflight:
        return self._request(
            "POST", "/v1/provider-studies/freeze", StudyPreflight, body=freeze
        )

    def approve_study(
        self, project_id: str, study_id: str, approval: StudyApproval
    ) -> JobReceipt:
        return self._request(
            "POST",
            f"/v1/provider-studies/{_ID.validate_python(study_id)}/approve",
            JobReceipt,
            query={"project_id": project_id},
            body=approval,
        )

    def provider_study_report(self, project_id: str, study_id: str) -> StudyReport:
        return self._request(
            "GET",
            f"/v1/provider-studies/{_ID.validate_python(study_id)}/report",
            StudyReport,
            query={"project_id": project_id},
        )

    def provider_study_report_view(
        self, project_id: str, study_id: str
    ) -> StudyReportView:
        return self._request(
            "GET",
            f"/v1/provider-studies/{_ID.validate_python(study_id)}/report-view",
            StudyReportView,
            query={"project_id": project_id},
        )

    def provider_study_analysis(
        self, project_id: str, study_id: str
    ) -> StudyAnalysisView:
        return self._request(
            "GET",
            f"/v1/provider-studies/{quote(study_id, safe='')}/analysis",
            StudyAnalysisView,
            query={"project_id": project_id},
        )

    def recover_provider_study_view(
        self, project_id: str, study_id: str
    ) -> StudyReportView:
        return self._request(
            "POST",
            f"/v1/provider-studies/{_ID.validate_python(study_id)}/recover-view",
            StudyReportView,
            query={"project_id": project_id},
        )

    def session(self) -> ServiceSession:
        return self._request("GET", "/v1/session", ServiceSession)

    def workstation(self) -> WorkstationStatus:
        return self._request("GET", "/v1/workstation", WorkstationStatus)

    def prompt_drafts(
        self, project_id: str, *, project_version: int = 1
    ) -> tuple[AssetDraft, ...]:
        return self._request(
            "GET",
            "/v1/research-assets/prompts",
            TypeAdapter(tuple[AssetDraft, ...]),
            query={"project_id": project_id, "project_version": project_version},
        )

    def save_prompt(
        self,
        project_id: str,
        prompt_id: str,
        draft: WritePromptDraft,
        *,
        project_version: int = 1,
    ) -> AssetDraft:
        return self._request(
            "PUT",
            f"/v1/research-assets/prompts/{quote(prompt_id, safe='')}/draft",
            AssetDraft,
            query={"project_id": project_id, "project_version": project_version},
            body=draft,
        )

    def publish_prompt(
        self,
        project_id: str,
        prompt_id: str,
        publication: PublishAsset,
        *,
        project_version: int = 1,
    ) -> AssetRevision:
        return self._request(
            "POST",
            f"/v1/research-assets/prompts/{quote(prompt_id, safe='')}/publish",
            AssetRevision,
            query={"project_id": project_id, "project_version": project_version},
            body=publication,
        )

    def prompt_revisions(
        self, project_id: str, prompt_id: str, *, project_version: int = 1
    ) -> tuple[AssetRevision, ...]:
        return self._request(
            "GET",
            f"/v1/research-assets/prompts/{quote(prompt_id, safe='')}/revisions",
            TypeAdapter(tuple[AssetRevision, ...]),
            query={"project_id": project_id, "project_version": project_version},
        )

    def preview_prompt(
        self,
        project_id: str,
        prompt_id: str,
        preview: PromptPreview,
        *,
        project_version: int = 1,
    ) -> ResolvedPrompt:
        return self._request(
            "POST",
            f"/v1/research-assets/prompts/{quote(prompt_id, safe='')}/preview",
            ResolvedPrompt,
            query={"project_id": project_id, "project_version": project_version},
            body=preview,
        )

    def register_prompt_strategy(
        self, submission: PromptStrategyRegistration
    ) -> StrategyDefinition:
        return self._request(
            "POST", "/v1/strategies/from-prompt", StrategyDefinition, body=submission
        )

    def workspace(
        self, *, project_id: str | None = None, project_version: int | None = None
    ) -> WorkspaceCapabilities:
        return self._request(
            "GET",
            "/v1/workspace",
            WorkspaceCapabilities,
            query={"project_id": project_id, "project_version": project_version},
        )

    def benchmark_catalog(self) -> tuple[BenchmarkCatalogEntry, ...]:
        return self._request(
            "GET", "/v1/benchmarks", TypeAdapter(tuple[BenchmarkCatalogEntry, ...])
        )

    def list_projects(
        self, *, project_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> Page[ProjectDefinition]:
        return self._request(
            "GET",
            "/v1/projects",
            Page[ProjectDefinition],
            query=_page_query(project_id, limit, offset),
        )

    def register_project(self, project: ProjectDefinition) -> ProjectDefinition:
        return self._request(
            "POST",
            "/v1/projects",
            ProjectDefinition,
            body=ProjectDefinition.model_validate(project),
        )

    def list_tasks(
        self,
        *,
        project_id: str,
        project_version: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[TaskDefinition]:
        return self._request(
            "GET",
            "/v1/tasks",
            Page[TaskDefinition],
            query=_page_query(
                project_id, limit, offset, project_version=project_version
            ),
        )

    def register_task(self, task: TaskDefinition) -> TaskDefinition:
        return self._request(
            "POST",
            "/v1/tasks",
            TaskDefinition,
            body=TaskDefinition.model_validate(task),
        )

    def list_strategies(
        self,
        *,
        project_id: str,
        project_version: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[StrategyDefinition]:
        return self._request(
            "GET",
            "/v1/strategies",
            Page[StrategyDefinition],
            query=_page_query(
                project_id, limit, offset, project_version=project_version
            ),
        )

    def register_strategy(self, strategy: StrategyDefinition) -> StrategyDefinition:
        return self._request(
            "POST",
            "/v1/strategies",
            StrategyDefinition,
            body=StrategyDefinition.model_validate(strategy),
        )

    def strategy_configuration_digest(
        self,
        project_id: str,
        draft: StrategyConfigurationInput,
        *,
        project_version: int | None = None,
    ) -> StrategyConfigurationDigest:
        return self._request(
            "POST",
            "/v1/strategy-configurations/digest",
            StrategyConfigurationDigest,
            query={"project_id": project_id, "project_version": project_version},
            body=draft,
        )

    def list_evidence(
        self,
        *,
        project_id: str,
        project_version: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[EvidenceSignal]:
        return self._request(
            "GET",
            "/v1/evidence",
            Page[EvidenceSignal],
            query=_page_query(
                project_id, limit, offset, project_version=project_version
            ),
        )

    def preview(
        self, request: RuntimeRequest, *, authorization_id: str | None = None
    ) -> RuntimeDecision:
        return self._request(
            "POST",
            "/v1/decisions",
            RuntimeDecision,
            body=_RuntimeSubmission(request=request, authorization_id=authorization_id),
        )

    def review(
        self, request: RuntimeRequest, *, authorization_id: str | None = None
    ) -> RuntimeReview:
        return self._request(
            "POST",
            "/v1/decisions/review",
            RuntimeReview,
            body=_RuntimeSubmission(request=request, authorization_id=authorization_id),
        )

    def execute(
        self,
        request: RuntimeRequest,
        *,
        authorization_id: str | None = None,
        reviewed_decision_sha256: str | None = None,
    ) -> RuntimeResult:
        """Use the caller-provided request ID as the durable idempotency key."""
        body = (
            _RuntimeSubmission(request=request, authorization_id=authorization_id)
            if reviewed_decision_sha256 is None
            else _ReviewedRuntimeSubmission(
                request=request,
                authorization_id=authorization_id,
                reviewed_decision_sha256=reviewed_decision_sha256,
            )
        )
        return self._request(
            "POST",
            "/v1/executions",
            RuntimeResult,
            body=body,
        )

    def execution_status(
        self,
        scope: DeploymentScope,
        request_id: str,
        *,
        authorization_id: str | None = None,
    ) -> RuntimeAttempt:
        return self._request(
            "GET",
            f"/v1/executions/{_ID.validate_python(request_id)}",
            RuntimeAttempt,
            query=_scope_query(scope, authorization_id),
        )

    def cancel_execution(
        self,
        scope: DeploymentScope,
        request_id: str,
        *,
        authorization_id: str | None = None,
    ) -> RuntimeAttempt:
        return self._request(
            "POST",
            f"/v1/executions/{_ID.validate_python(request_id)}/cancel",
            RuntimeAttempt,
            query=_scope_query(scope, authorization_id),
        )

    def submit_job(self, submission: JobSubmission) -> JobReceipt:
        """Use the caller-provided job ID as the durable idempotency key."""
        submission = JobSubmission.model_validate(submission)
        return self._request(
            "POST", _jobs(submission.kind), JobReceipt, body=submission
        )

    def list_jobs(
        self,
        kind: JobKind,
        *,
        project_id: str,
        project_version: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[JobReceipt]:
        return self._request(
            "GET",
            _jobs(kind),
            Page[JobReceipt],
            query=_page_query(
                project_id, limit, offset, project_version=project_version
            ),
        )

    def experiment_job_evidence(self, project_id: str, job_id: str) -> ExperimentRecord:
        return self._request(
            "GET",
            f"/v1/experiments/{_ID.validate_python(job_id)}/evidence",
            ExperimentRecord,
            query={"project_id": project_id},
        )

    def submit_fixture_optimization(
        self, payload: FixtureOptimizationRequest
    ) -> JobReceipt:
        return self._request(
            "POST", "/v1/fixture-optimizations", JobReceipt, body=payload
        )

    def fixture_optimization_plan(
        self, project_id: str, job_id: str
    ) -> OptimizationPlan:
        return self._request(
            "GET",
            f"/v1/fixture-optimizations/{_ID.validate_python(job_id)}",
            OptimizationPlan,
            query={"project_id": project_id},
        )

    def held_out_options(self, project_id: str) -> HeldOutReviewOptions:
        return self._request(
            "GET",
            "/v1/fixture-optimizations/held-out-options",
            HeldOutReviewOptions,
            query={"project_id": project_id},
        )

    def prepare_held_out_review(
        self, project_id: str, job_id: str, payload: HeldOutReviewRequest
    ) -> HeldOutReview:
        return self._request(
            "POST",
            f"/v1/fixture-optimizations/{_ID.validate_python(job_id)}/held-out-review",
            HeldOutReview,
            query={"project_id": project_id},
            body=payload,
        )

    def held_out_review(self, project_id: str, job_id: str) -> HeldOutReview | None:
        return self._request(
            "GET",
            f"/v1/fixture-optimizations/{_ID.validate_python(job_id)}/held-out-review",
            TypeAdapter(HeldOutReview | None),
            query={"project_id": project_id},
        )

    def optimization_job_report(
        self, project_id: str, job_id: str
    ) -> OptimizationReport:
        return self._request(
            "GET",
            f"/v1/optimization-jobs/{_ID.validate_python(job_id)}/report",
            OptimizationReport,
            query={"project_id": project_id},
        )

    def job_status(self, kind: JobKind, project_id: str, job_id: str) -> JobReceipt:
        return self._request(
            "GET",
            f"{_jobs(kind)}/{_ID.validate_python(job_id)}",
            JobReceipt,
            query={"project_id": project_id},
        )

    def cancel_job(self, kind: JobKind, project_id: str, job_id: str) -> JobReceipt:
        return self._request(
            "POST",
            f"{_jobs(kind)}/{_ID.validate_python(job_id)}/cancel",
            JobReceipt,
            query={"project_id": project_id},
        )

    def list_authorizations(
        self,
        *,
        project_id: str,
        project_version: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[RuntimeAuthorization]:
        return self._request(
            "GET",
            "/v1/authorizations",
            Page[RuntimeAuthorization],
            query=_page_query(
                project_id, limit, offset, project_version=project_version
            ),
        )

    def register_authorization(
        self, authorization: RuntimeAuthorization
    ) -> RuntimeAuthorization:
        return self._request(
            "POST",
            "/v1/authorizations",
            RuntimeAuthorization,
            body=RuntimeAuthorization.model_validate(authorization),
        )

    def metrics(
        self, project_id: str, authorization_id: str | None = None
    ) -> RuntimeUsage:
        return self._request(
            "GET",
            "/v1/metrics",
            RuntimeUsage,
            query={"project_id": project_id, "authorization_id": authorization_id},
        )

    def audit(
        self,
        project_id: str,
        *,
        request_id: str | None = None,
        limit: int = 100,
        after_sequence: int = 0,
    ) -> Page[RuntimeAuditEvent]:
        return self._request(
            "GET",
            "/v1/audit",
            Page[RuntimeAuditEvent],
            query={
                "project_id": project_id,
                "request_id": request_id,
                "limit": _COUNT.validate_python(limit),
                "after_sequence": _COUNT.validate_python(after_sequence),
            },
        )

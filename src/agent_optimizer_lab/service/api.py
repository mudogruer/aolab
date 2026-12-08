"""Versioned HTTP API over the registered AOLAB runtime."""

import json
import math
import re
import sqlite3
from collections.abc import Mapping
from contextlib import suppress
from decimal import Decimal
from ipaddress import ip_address
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request
from fastapi import Path as ApiPath
from fastapi.exceptions import RequestValidationError
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agent_optimizer_lab import __version__
from agent_optimizer_lab.contracts import CostUsd, Count, _money_sum
from agent_optimizer_lab.control import ModelAccess, input_digest
from agent_optimizer_lab.datasets.catalog import default_benchmark_registry
from agent_optimizer_lab.decision import configuration_digest
from agent_optimizer_lab.memory import (
    EvidenceSignal,
    ExperimentMemory,
    ExperimentRecord,
    MemoryIntegrityError,
)
from agent_optimizer_lab.optimization.journal import SQLiteOptimizationJournal
from agent_optimizer_lab.optimization.workflow import (
    OptimizationPlan,
    OptimizationReport,
)
from agent_optimizer_lab.providers.catalog import (
    ConnectionDefinition,
    ConnectionDiagnostic,
    ConnectionRecord,
    CredentialStatus,
    CredentialWrite,
    PricingProfile,
    ProviderModel,
    RecordRef,
)
from agent_optimizer_lab.providers.discovery import diagnose_connection
from agent_optimizer_lab.providers.http_transport import ProviderTransport
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import CredentialIdentity, ProviderError
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.gateway import (
    RuntimeDecision,
    RuntimeGateway,
    RuntimeGatewayError,
    RuntimeRequest,
    RuntimeResult,
    RuntimeReview,
    RuntimeStrategyEligibility,
)
from agent_optimizer_lab.runtime.ledger import (
    ProviderCapacityError,
    ProviderCapacityIssue,
    RuntimeAttempt,
    RuntimeAuditEvent,
    RuntimeAuthorization,
    RuntimeLedgerError,
    RuntimeUsage,
    SQLiteExecutionLedger,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    RegistryConflict,
    SQLiteRuntimeRegistry,
    StrategyDefinition,
    StrategyRef,
    StrategyState,
    TaskDefinition,
)
from agent_optimizer_lab.service.auth import ApiGrant, ApiRole, SQLiteApiKeys
from agent_optimizer_lab.service.comparative import (
    ComparativeEvaluations,
    ComparisonApproval,
    ComparisonHistoryEntry,
    ComparisonProgress,
    ComparisonSubmission,
    FreezeComparison,
)
from agent_optimizer_lab.service.comparative_metrics import ComparisonReport
from agent_optimizer_lab.service.dashboard import mount_dashboard
from agent_optimizer_lab.service.fixture_optimization import (
    FIXTURE_OPTIMIZATION_HANDLER,
    FixtureOptimization,
    FixtureOptimizationRequest,
    HeldOutReview,
    HeldOutReviewOptions,
    HeldOutReviewRequest,
    optimization_run_id,
)
from agent_optimizer_lab.service.jobs import (
    JobError,
    JobReceipt,
    JobStore,
    JobSubmission,
    WorkerStatus,
)
from agent_optimizer_lab.service.optimization_diagnostics import (
    OptimizationDiagnosis,
    diagnose,
)
from agent_optimizer_lab.service.provider_holdout import (
    FreezeHoldout,
    HoldoutApproval,
    HoldoutDraft,
    HoldoutEvaluations,
    HoldoutPlan,
    HoldoutPreflight,
    HoldoutProgress,
    HoldoutReport,
)
from agent_optimizer_lab.service.provider_optimization import (
    PROPOSAL_SCHEMA,
    FreezeProviderOptimization,
    ProviderOptimizationApproval,
    ProviderOptimizationDraft,
    ProviderOptimizationPlan,
    ProviderOptimizationPreflight,
    ProviderOptimizationProgress,
    ProviderOptimizationReport,
    ProviderOptimizations,
)
from agent_optimizer_lab.service.provider_studies import (
    FreezeStudy,
    ProviderStudies,
    StudyAnalysisView,
    StudyApproval,
    StudyComparisonView,
    StudyDraft,
    StudyPreflight,
    StudyPreflightView,
    StudyProgress,
    StudyProgressView,
    StudyReport,
    StudyReportView,
    SuiteAvailability,
)
from agent_optimizer_lab.service.research_assets import (
    AssetDraft,
    AssetError,
    AssetRevision,
    DatasetDefinition,
    EvaluatorDefinition,
    EvaluatorPreview,
    EvaluatorPreviewResult,
    ImportDataset,
    ManagedSuiteView,
    PromptBinding,
    PromptDefinition,
    PromptPreview,
    PromptStrategyRegistration,
    PublishAsset,
    RegisterManagedSuite,
    ResearchAssets,
    ResolvedPrompt,
    WriteEvidenceAsset,
    WritePromptDraft,
    request_issues,
)
from agent_optimizer_lab.service.research_history import (
    ResearchHistory,
    held_out_references,
    research_history,
)
from agent_optimizer_lab.service.research_playground import (
    PlaygroundDraft,
    PlaygroundExecution,
    PlaygroundPreview,
    PlaygroundReceipt,
    PlaygroundResult,
    ResearchPlayground,
)
from agent_optimizer_lab.service.workspace import (
    ApplicationActivity,
    BenchmarkCatalogEntry,
    DecisionReceiptSummary,
    ExecutionAuthorizationOption,
    JobOffering,
    ServiceSession,
    StrategyConfigurationDigest,
    StrategyConfigurationInput,
    WorkspaceCapabilities,
    WorkstationStatus,
)
from agent_optimizer_lab.structured import ObjectSchema

_READ: frozenset[ApiRole] = frozenset({"owner", "operator", "execute", "research"})
_EXECUTE: frozenset[ApiRole] = frozenset({"owner", "operator", "execute"})
_OPERATE: frozenset[ApiRole] = frozenset({"owner", "operator"})
_OWNER: frozenset[ApiRole] = frozenset({"owner"})
type JobKind = Literal["experiment", "optimization"]
_JOB_KINDS: tuple[JobKind, ...] = ("experiment", "optimization")
type JobAllowlist = Mapping[tuple[str, str, str], tuple[str, ...]]
type Limit = Annotated[int, Query(ge=1, le=100)]
type Offset = Annotated[int, Query(ge=0, le=100_000)]
type Version = Annotated[int, Query(ge=1, le=2**63 - 1)]
type ProviderRevisionPath = Annotated[int, ApiPath(ge=1, le=2**31 - 1)]
type ProviderRevisionQuery = Annotated[int, Query(ge=1, le=2**31 - 1)]


class Page[T](ResearchModel):
    items: tuple[T, ...]
    next_offset: int | None = None


class ExecutionSubmission(ResearchModel):
    request: RuntimeRequest
    authorization_id: PublicId | None = None


class ReviewedExecutionSubmission(ExecutionSubmission):
    reviewed_decision_sha256: Digest | None = None


class Overview(ResearchModel):
    active_strategies: Count
    provider_requests: Count
    measured_cost_usd: CostUsd
    uncertain_reservations_usd: CostUsd
    requests: Count
    outcomes: dict[Literal["PASS", "FAIL", "INCONCLUSIVE"], int]
    active_jobs: Count
    interrupted_jobs: Count
    requests_with_unknown_model_calls: Count
    requests_with_unknown_cost: Count
    can_revoke: bool
    can_cancel_jobs: bool


class ScopedStrategyState(ResearchModel):
    scope: DeploymentScope
    strategy: StrategyRef
    state: StrategyState


class _ApiError(RuntimeError):
    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(code)


def _error(
    request_id: str, status: int, code: str, *, details: dict[str, Any] | None = None
) -> JSONResponse:
    headers = {"X-Request-ID": request_id, "Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        {"code": code, "request_id": request_id, **(details or {})},
        status_code=status,
        headers=headers,
    )


# Dataset write routes whose refused requests are explained with sanitized issues.
_DATASET_ROUTES: tuple[
    tuple[str, re.Pattern[str], Literal["dataset-draft", "dataset-import"]], ...
] = (
    (
        "PUT",
        re.compile(r"/v1/research-assets/evidence/datasets/[^/]+/draft"),
        "dataset-draft",
    ),
    (
        "POST",
        re.compile(r"/v1/research-assets/evidence/datasets/[^/]+/import"),
        "dataset-import",
    ),
)


def _object(entries: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(entries)
    if len(value) != len(entries):
        raise ValueError("duplicate JSON key")
    return value


def _constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _finite(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("invalid JSON number")
    return parsed


class _RequestBoundary:
    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_body_bytes:
                await _error(request_id, 413, "body-too-large")(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        if body:
            content_type = Request(scope).headers.get("content-type", "")
            if content_type.split(";", 1)[0].strip().lower() != "application/json":
                await _error(request_id, 415, "json-required")(scope, receive, send)
                return
            try:
                json.loads(
                    body.decode("utf-8"),
                    object_pairs_hook=_object,
                    parse_constant=_constant,
                    parse_float=_finite,
                )
            except (ValueError, RecursionError):
                await _error(request_id, 400, "invalid-json")(scope, receive, send)
                return
        delivered = False

        async def bounded_receive() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        async def correlated_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (key, value)
                    for key, value in message.get("headers", ())
                    if key.lower() not in {b"x-request-id", b"cache-control"}
                ]
                headers.extend(
                    [
                        (b"x-request-id", request_id.encode("ascii")),
                        (b"cache-control", b"no-store"),
                    ]
                )
                message["headers"] = headers
            await send(message)

        await self.app(scope, bounded_receive, correlated_send)


def _page[T](rows: tuple[T, ...], limit: int, offset: int) -> Page[T]:
    end = offset + limit
    return Page(items=rows[offset:end], next_offset=end if end < len(rows) else None)


def _permit(key: ApiGrant, project_id: str, roles: frozenset[ApiRole]) -> None:
    if not key.allows(project_id, roles):
        raise _ApiError(403, "project-forbidden")


def _uncertain_reservation(row: RuntimeAttempt) -> Decimal:
    reserve = row.intent.reservation_usd
    if row.state in {"potentially_dispatched", "response_observed", "uncertain"}:
        return reserve
    observation = row.observation
    if observation is None:
        return Decimal(0)
    cost = observation.metrics.cost_usd
    if cost is None:
        return reserve
    if observation.status == "timeout":
        return max(Decimal(0), _money_sum((reserve, cost.copy_negate())))
    return Decimal(0)


def _application_activity(
    rows: tuple[RuntimeAttempt, ...],
) -> tuple[ApplicationActivity, ...]:
    groups: dict[tuple[str, str, str], list[RuntimeAttempt]] = {}
    for row in sorted(rows, key=lambda item: item.updated_at, reverse=True):
        if row.intent.mode != "runtime":
            continue
        model = row.intent.model
        connection = (
            row.intent.provider.connection.identity if row.intent.provider else ""
        )
        groups.setdefault((model.provider_id, model.model_id, connection), []).append(
            row
        )
    activity = []
    for (provider_id, model_id, connection_id), group in sorted(groups.items()):
        metrics = [
            row.observation.metrics for row in group if row.observation is not None
        ]
        calls = [item.model_calls for item in metrics if item.model_calls is not None]
        costs = [item.cost_usd for item in metrics if item.cost_usd is not None]
        activity.append(
            ApplicationActivity(
                provider_id=provider_id,
                model_id=model_id,
                connection_id=connection_id or None,
                requests=len(group),
                model_calls=sum(calls),
                cost_usd=_money_sum(tuple(costs)),
                unknown_calls=len(group) - len(calls),
                unknown_cost=len(group) - len(costs),
                open_reservations_usd=_money_sum(
                    row.intent.reservation_usd
                    for row in group
                    if row.state == "admitted"
                ),
                uncertain_reservations_usd=_money_sum(
                    _uncertain_reservation(row) for row in group
                ),
                recent_measurements=tuple(metrics[:20]),
            )
        )
    return tuple(activity)


def create_app(
    *,
    registry: SQLiteRuntimeRegistry,
    ledger: SQLiteExecutionLedger,
    memory: ExperimentMemory,
    gateway: RuntimeGateway,
    keys: SQLiteApiKeys,
    jobs: JobStore,
    allowed_jobs: JobAllowlist,
    job_offerings: tuple[JobOffering, ...] | None = None,
    optimization_journal: SQLiteOptimizationJournal | None = None,
    fixture_optimizer: FixtureOptimization | None = None,
    providers: ProviderRegistry | None = None,
    discovery_transport: ProviderTransport | None = None,
    studies: ProviderStudies | None = None,
    max_body_bytes: int = 1_048_576,
    workstation: WorkstationStatus | None = None,
    optimizations: ProviderOptimizations | None = None,
    holdouts: HoldoutEvaluations | None = None,
    comparisons: ComparativeEvaluations | None = None,
    playground: ResearchPlayground | None = None,
) -> FastAPI:
    """Create the private HTTP interface around host-installed dependencies."""
    if max_body_bytes < 1:
        raise ValueError("request limit must be positive")
    if providers is not None and providers.path != ledger.path:
        raise ValueError("provider registry and runtime ledger must share SQLite")
    app = FastAPI(title="AOLAB", version="1")
    app.add_middleware(_RequestBoundary, max_body_bytes=max_body_bytes)
    mount_dashboard(app)
    bearer = HTTPBearer(auto_error=False)
    research_assets = ResearchAssets(registry.path)
    handlers = dict(allowed_jobs)
    catalog = default_benchmark_registry()
    if job_offerings is not None and any(
        offering.handler_id
        not in handlers.get(
            (offering.scope.project_id, offering.scope.task_id, offering.kind), ()
        )
        for offering in job_offerings
    ):
        raise ValueError("job offering must be allowed by the host")

    def principal(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> ApiGrant:
        key, status = (
            keys.check(credentials.credentials)
            if credentials
            else (None, "authentication-required")
        )
        if key is None:
            raise _ApiError(401, status)
        request.state.shared_capacity_access = key.allows(None, _OWNER)
        return key

    def provider_owner(
        request: Request,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ProviderRegistry:
        if not key.allows(None, _OWNER):
            raise _ApiError(403, "provider-owner-required")
        loopback = False
        if request.client and request.url.hostname in {"localhost", "127.0.0.1", "::1"}:
            with suppress(ValueError):
                loopback = ip_address(request.client.host).is_loopback
        if request.url.scheme != "https" and not loopback:
            raise _ApiError(403, "provider-management-requires-https")
        if providers is None:
            raise _ApiError(503, "provider-registry-unavailable")
        return providers

    def study_service() -> ProviderStudies:
        if studies is None:
            raise _ApiError(503, "provider-studies-unavailable")
        return studies

    def optimization_service() -> ProviderOptimizations:
        if optimizations is None:
            raise _ApiError(503, "provider-optimizations-unavailable")
        return optimizations

    def holdout_service() -> HoldoutEvaluations:
        if holdouts is None:
            raise _ApiError(503, "provider-holdouts-unavailable")
        return holdouts

    def playground_service() -> ResearchPlayground:
        if playground is None:
            raise _ApiError(503, "research-playground-unavailable")
        return playground

    @app.exception_handler(_ApiError)
    async def api_error(request: Request, exc: _ApiError) -> JSONResponse:
        return _error(request.state.request_id, exc.status, exc.code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = None
        for method, pattern, route in _DATASET_ROUTES:
            if request.method == method and pattern.fullmatch(request.url.path):
                issues = request_issues(exc.errors(), exc.body, route=route)
                details = {"issues": [row.model_dump(mode="json") for row in issues]}
        return _error(request.state.request_id, 422, "invalid-request", details=details)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return _error(request.state.request_id, exc.status_code, "http-request-refused")

    @app.exception_handler(AssetError)
    async def asset_error(request: Request, error: AssetError) -> JSONResponse:
        details = (
            {"issues": [row.model_dump(mode="json") for row in error.issues]}
            if error.issues
            else None
        )
        return _error(
            request.state.request_id, error.status, error.code, details=details
        )

    @app.exception_handler(RegistryConflict)
    async def registry_error(request: Request, exc: RegistryConflict) -> JSONResponse:
        return _error(request.state.request_id, 409, "registry-conflict")

    def capacity_details(
        request: Request, exc: ProviderCapacityError
    ) -> dict[str, Any]:
        if request.headers.get("X-AOLAB-Capacity-Details") != "1":
            return {}
        shared_access = getattr(request.state, "shared_capacity_access", False)
        issues = [
            issue.model_dump(mode="json")
            for issue in exc.issues
            if issue.scope == "project" or shared_access
        ]
        return {"capacity": issues} if issues else {}

    @app.exception_handler(RuntimeLedgerError)
    async def ledger_error(request: Request, exc: RuntimeLedgerError) -> JSONResponse:
        status = 503 if exc.code.startswith("ledger-") else 409
        details = (
            capacity_details(request, exc)
            if isinstance(exc, ProviderCapacityError)
            else None
        )
        return _error(request.state.request_id, status, exc.code, details=details)

    @app.exception_handler(RuntimeGatewayError)
    async def gateway_error(request: Request, exc: RuntimeGatewayError) -> JSONResponse:
        return _error(request.state.request_id, 403, exc.code)

    @app.exception_handler(JobError)
    async def job_error(request: Request, exc: JobError) -> JSONResponse:
        status = 503 if exc.code.endswith("unavailable") else 409
        return _error(request.state.request_id, status, exc.code)

    @app.exception_handler(ProviderError)
    async def provider_error(request: Request, exc: ProviderError) -> JSONResponse:
        status = (
            503
            if exc.code
            in {
                "provider-store-unavailable",
                "vault-unavailable",
                "vault-dependency-unavailable",
            }
            else 409
        )
        return _error(request.state.request_id, status, exc.code)

    @app.exception_handler(sqlite3.DatabaseError)
    @app.exception_handler(MemoryIntegrityError)
    async def storage_error(request: Request, exc: Exception) -> JSONResponse:
        return _error(request.state.request_id, 503, "storage-unavailable")

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        return _error(request.state.request_id, 500, "internal-error")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        registry.list_projects()
        return {"status": "ready"}

    @app.get("/v1/worker-status")
    def worker_status(key: Annotated[ApiGrant, Depends(principal)]) -> WorkerStatus:
        return jobs.worker_status()

    @app.get("/v1/session")
    def session(key: Annotated[ApiGrant, Depends(principal)]) -> ServiceSession:
        return ServiceSession(
            role=key.role,
            project_ids=key.project_ids,
            expires_at=key.expires_at,
            application_version=__version__,
            queue_schema_version=jobs.schema_version,
        )

    @app.get("/v1/workstation")
    def workstation_status(
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> WorkstationStatus:
        return workstation or WorkstationStatus()

    @app.get("/v1/provider-connections")
    def provider_connections(
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> tuple[ConnectionRecord, ...]:
        return store.connections()

    @app.post("/v1/provider-connections")
    def register_provider_connection(
        payload: ConnectionDefinition,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> ConnectionRecord:
        if not set(payload.projects) <= {
            project.project_id for project in registry.list_projects()
        }:
            raise _ApiError(422, "provider-project-not-registered")
        return store.register_connection(payload)

    @app.get("/v1/provider-connections/{connection_id}/credentials")
    def provider_credentials(
        connection_id: PublicId,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> tuple[CredentialStatus, ...]:
        return store.credential_status(connection_id)

    @app.put("/v1/provider-connections/{connection_id}/revisions/{revision}/credential")
    def set_provider_credential(
        connection_id: PublicId,
        revision: ProviderRevisionPath,
        payload: CredentialWrite,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
        credential_revision: ProviderRevisionQuery = 1,
    ) -> CredentialStatus:
        connection = store.connection(
            RecordRef(identity=connection_id, revision=revision)
        )
        credential = CredentialIdentity(
            connection_id,
            connection.provider,
            RecordRef(
                identity=connection.credential.identity, revision=credential_revision
            ),
        )
        return store.put_credential(credential, payload.api_key.get_secret_value())

    @app.post("/v1/provider-connections/{connection_id}/credentials/revoke")
    def revoke_provider_credential(
        connection_id: PublicId,
        payload: RecordRef,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> dict[str, bool]:
        store.revoke_credential(connection_id, payload)
        return {"revoked": True}

    @app.get("/v1/provider-connections/{connection_id}/diagnostic-history")
    def provider_diagnostic_history(
        connection_id: PublicId,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> tuple[ConnectionDiagnostic, ...]:
        """Discovery provenance across revisions; display only, never admission."""
        return store.diagnostic_history(connection_id)

    @app.get("/v1/provider-connections/{connection_id}/revisions/{revision}/diagnostic")
    def provider_diagnostic(
        connection_id: PublicId,
        revision: ProviderRevisionPath,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> ConnectionDiagnostic | None:
        return store.diagnostic(RecordRef(identity=connection_id, revision=revision))

    @app.post(
        "/v1/provider-connections/{connection_id}/revisions/{revision}/diagnostic"
    )
    def run_provider_diagnostic(
        connection_id: PublicId,
        revision: ProviderRevisionPath,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> ConnectionDiagnostic:
        if discovery_transport is None:
            raise _ApiError(503, "provider-discovery-disabled")
        return diagnose_connection(
            store,
            RecordRef(identity=connection_id, revision=revision),
            discovery_transport,
        )

    @app.get(
        "/v1/provider-connections/{connection_id}/revisions/{revision}/inference-status"
    )
    def provider_inference_status(
        connection_id: PublicId,
        revision: ProviderRevisionPath,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> Timestamp | None:
        record = store.connection(RecordRef(identity=connection_id, revision=revision))
        return ledger.last_verified_inference(record.ref)

    @app.get("/v1/provider-models")
    def provider_models(
        connection_id: PublicId,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> tuple[ProviderModel, ...]:
        return store.models(connection_id)

    @app.post("/v1/provider-models")
    def register_provider_model(
        payload: ProviderModel,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> ProviderModel:
        return store.register_model(payload)

    @app.get("/v1/provider-prices")
    def provider_prices(
        connection_id: PublicId,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> tuple[PricingProfile, ...]:
        return store.prices(connection_id)

    @app.post("/v1/provider-prices")
    def register_provider_price(
        payload: PricingProfile,
        store: Annotated[ProviderRegistry, Depends(provider_owner)],
    ) -> PricingProfile:
        return store.register_price(payload)

    @app.get("/v1/provider-studies/suites")
    def study_suites(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> tuple[SuiteAvailability, ...]:
        _permit(key, project_id, _READ)
        return () if studies is None else studies.suites(project_id)

    @app.post("/v1/provider-studies/preflight")
    def study_preflight(
        draft: StudyDraft,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyPreflight:
        _permit(key, draft.scope.project_id, _OPERATE)
        return study_service().preflight(draft)

    @app.post("/v1/provider-studies/preflight-view")
    def study_preflight_view(
        draft: StudyDraft,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyPreflightView:
        _permit(key, draft.scope.project_id, _OPERATE)
        result = study_service().preflight_view(draft)
        if key.allows(None, _OWNER):
            return result
        return StudyPreflightView(
            plan=result.plan,
            plan_sha256=result.plan_sha256,
            capacity=tuple(row for row in result.capacity if row.scope == "project"),
        )

    @app.post("/v1/provider-studies/freeze")
    def freeze_study(
        payload: FreezeStudy,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyPreflight:
        _permit(key, payload.draft.scope.project_id, _OWNER)
        return study_service().freeze(payload.draft, payload.plan_sha256)

    @app.post("/v1/provider-studies/{study_id}/approve", status_code=202)
    def approve_study(
        project_id: PublicId,
        study_id: PublicId,
        approval: StudyApproval,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> JobReceipt:
        _permit(key, project_id, _OWNER)
        return study_service().enqueue(project_id, study_id, approval)

    @app.get("/v1/provider-studies/{study_id}/report")
    def provider_study_report(
        project_id: PublicId,
        study_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyReport:
        _permit(key, project_id, _READ)
        return study_service().report(project_id, study_id).view().v1_report()

    @app.get("/v1/provider-studies/{study_id}/report-view")
    def provider_study_report_view(
        project_id: PublicId,
        study_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        include_comparison: bool = False,
    ) -> StudyComparisonView | StudyReportView:
        _permit(key, project_id, _READ)
        studies = study_service()
        if include_comparison:
            return studies.comparison_view(project_id, study_id)
        return studies.report(project_id, study_id).view()

    @app.get("/v1/provider-studies/{study_id}/analysis")
    def provider_study_analysis(
        project_id: PublicId,
        study_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyAnalysisView:
        _permit(key, project_id, _READ)
        return study_service().analysis(project_id, study_id)

    @app.get("/v1/provider-studies/{study_id}/progress")
    def provider_study_progress(
        project_id: PublicId,
        study_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyProgress:
        _permit(key, project_id, _READ)
        return study_service().progress(project_id, study_id).v1_progress()

    @app.get("/v1/provider-studies/{study_id}/progress-view")
    def provider_study_progress_view(
        project_id: PublicId,
        study_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyProgressView:
        _permit(key, project_id, _READ)
        return study_service().progress(project_id, study_id)

    @app.post("/v1/provider-studies/{study_id}/recover")
    def recover_provider_study(
        project_id: PublicId,
        study_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyReport:
        _permit(key, project_id, _OWNER)
        return study_service().recover(project_id, study_id).view().v1_report()

    @app.post("/v1/provider-studies/{study_id}/recover-view")
    def recover_provider_study_view(
        project_id: PublicId,
        study_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StudyReportView:
        _permit(key, project_id, _OWNER)
        return study_service().recover(project_id, study_id).view()

    @app.post("/v1/provider-optimizations/preflight")
    def optimization_preflight(
        draft: ProviderOptimizationDraft,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ProviderOptimizationPreflight:
        _permit(key, draft.scope.project_id, _OPERATE)
        return optimization_service().preflight(draft)

    @app.post("/v1/provider-optimizations/freeze")
    def freeze_optimization(
        payload: FreezeProviderOptimization,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ProviderOptimizationPreflight:
        _permit(key, payload.draft.scope.project_id, _OWNER)
        return optimization_service().freeze(payload.draft, payload.plan_sha256)

    @app.post("/v1/provider-optimizations/{optimization_id}/approve", status_code=202)
    def approve_optimization(
        project_id: PublicId,
        optimization_id: PublicId,
        approval: ProviderOptimizationApproval,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> JobReceipt:
        _permit(key, project_id, _OWNER)
        return optimization_service().enqueue(project_id, optimization_id, approval)

    @app.get("/v1/provider-optimizations/{optimization_id}/plan")
    def optimization_plan(
        project_id: PublicId,
        optimization_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ProviderOptimizationPlan:
        _permit(key, project_id, _READ)
        return optimization_service().plan(project_id, optimization_id)

    @app.get("/v1/provider-optimizations/{optimization_id}/progress")
    def optimization_progress(
        project_id: PublicId,
        optimization_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ProviderOptimizationProgress:
        _permit(key, project_id, _READ)
        return optimization_service().progress(project_id, optimization_id)

    @app.get("/v1/provider-optimizations/{optimization_id}/report")
    def optimization_report(
        project_id: PublicId,
        optimization_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ProviderOptimizationReport:
        _permit(key, project_id, _READ)
        return optimization_service().report(project_id, optimization_id)

    @app.get("/v1/optimization-proposal-schema")
    def optimization_proposal_schema(
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ObjectSchema:
        """The canonical proposal schema a generator strategy must register."""
        return PROPOSAL_SCHEMA

    @app.get("/v1/provider-optimizations/{optimization_id}/diagnosis")
    def optimization_diagnosis(
        project_id: PublicId,
        optimization_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> OptimizationDiagnosis:
        """Explain a verified report; derived on request, never stored."""
        _permit(key, project_id, _READ)
        service = optimization_service()
        report = service.report(project_id, optimization_id)
        held_out = held_out_references(holdouts, project_id, optimization_id)
        return diagnose(service.plan(project_id, optimization_id), report, held_out)

    @app.get("/v1/research-history")
    def research_history_view(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> ResearchHistory:
        """A derived, never-stored projection over verified research records."""
        research_scope(key, project_id, project_version, _READ)
        return research_history(
            registry=registry,
            ledger=ledger,
            jobs=jobs,
            project_id=project_id,
            project_version=project_version,
            studies=studies,
            optimizations=optimizations,
            holdouts=holdouts,
        )

    @app.post("/v1/provider-optimizations/{optimization_id}/recover")
    def recover_optimization(
        project_id: PublicId,
        optimization_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ProviderOptimizationReport:
        _permit(key, project_id, _OWNER)
        return optimization_service().recover(project_id, optimization_id)

    def comparison_service() -> ComparativeEvaluations:
        if comparisons is None:
            raise ProviderError("comparison-unavailable", status=404)
        return comparisons

    @app.get("/v1/comparisons")
    def comparison_history(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> tuple[ComparisonHistoryEntry, ...]:
        _permit(key, project_id, _OWNER)
        return comparison_service().history(project_id)

    @app.post("/v1/comparisons/preflight")
    def preflight_comparison(
        payload: ComparisonSubmission,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ComparisonProgress:
        _permit(key, payload.draft.scope.project_id, _OWNER)
        return comparison_service().preflight(payload)

    @app.post("/v1/comparisons/freeze")
    def freeze_comparison(
        payload: FreezeComparison,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ComparisonProgress:
        _permit(key, payload.draft.scope.project_id, _OWNER)
        return comparison_service().freeze(payload)

    @app.post("/v1/comparisons/{comparison_id}/approve", status_code=202)
    def approve_comparison(
        comparison_id: PublicId,
        project_id: PublicId,
        approval: ComparisonApproval,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> JobReceipt:
        _permit(key, project_id, _OWNER)
        return comparison_service().enqueue(project_id, comparison_id, approval)

    @app.get("/v1/comparisons/{comparison_id}/progress")
    def comparison_progress(
        comparison_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ComparisonProgress:
        _permit(key, project_id, _OWNER)
        return comparison_service().progress(project_id, comparison_id)

    @app.get("/v1/comparisons/{comparison_id}/report")
    def comparison_report(
        comparison_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ComparisonReport:
        _permit(key, project_id, _OWNER)
        return comparison_service().report(project_id, comparison_id)

    @app.post("/v1/provider-holdouts/preflight")
    def holdout_preflight(
        draft: HoldoutDraft,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HoldoutPreflight:
        _permit(key, draft.project_id, _OPERATE)
        return holdout_service().preflight(draft)

    @app.post("/v1/provider-holdouts/freeze")
    def freeze_holdout(
        payload: FreezeHoldout,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HoldoutPreflight:
        _permit(key, payload.draft.project_id, _OWNER)
        return holdout_service().freeze(payload.draft, payload.plan_sha256)

    @app.post("/v1/provider-holdouts/{evaluation_id}/approve", status_code=202)
    def approve_holdout(
        project_id: PublicId,
        evaluation_id: PublicId,
        approval: HoldoutApproval,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> JobReceipt:
        _permit(key, project_id, _OWNER)
        return holdout_service().enqueue(project_id, evaluation_id, approval)

    @app.get("/v1/provider-holdouts/{evaluation_id}/plan")
    def holdout_plan(
        project_id: PublicId,
        evaluation_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HoldoutPlan:
        _permit(key, project_id, _READ)
        return holdout_service().plan(project_id, evaluation_id)

    @app.get("/v1/provider-holdouts/{evaluation_id}/progress")
    def holdout_progress(
        project_id: PublicId,
        evaluation_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HoldoutProgress:
        _permit(key, project_id, _READ)
        return holdout_service().progress(project_id, evaluation_id)

    @app.get("/v1/provider-holdouts/{evaluation_id}/report")
    def holdout_report(
        project_id: PublicId,
        evaluation_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HoldoutReport:
        _permit(key, project_id, _READ)
        return holdout_service().report(project_id, evaluation_id)

    @app.post("/v1/provider-holdouts/{evaluation_id}/recover")
    def recover_holdout(
        project_id: PublicId,
        evaluation_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HoldoutReport:
        _permit(key, project_id, _OWNER)
        return holdout_service().recover(project_id, evaluation_id)

    @app.post("/v1/research-playground/preview")
    def playground_preview(
        draft: PlaygroundDraft,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> PlaygroundPreview:
        _permit(key, draft.project_id, _OPERATE)
        return playground_service().preview(draft)

    @app.post("/v1/research-playground/execute")
    def playground_execute(
        payload: PlaygroundExecution,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> PlaygroundResult:
        _permit(key, payload.draft.project_id, _OWNER)
        return playground_service().execute(payload)

    @app.get("/v1/research-playground/receipts")
    def playground_receipts(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> tuple[PlaygroundReceipt, ...]:
        _permit(key, project_id, _READ)
        return playground_service().receipts(project_id)

    @app.get("/v1/benchmarks")
    def benchmarks(
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> tuple[BenchmarkCatalogEntry, ...]:
        return tuple(
            BenchmarkCatalogEntry(
                manifest=manifest,
                verification=catalog.verify(manifest.dataset_id, manifest.version, {}),
            )
            for manifest in catalog.list()
        )

    @app.get("/v1/workspace")
    def workspace(
        key: Annotated[ApiGrant, Depends(principal)],
        project_id: PublicId | None = None,
        project_version: Version = 1,
    ) -> WorkspaceCapabilities:
        adapters, contracts = gateway.installed_capabilities()
        if project_id is None:
            return WorkspaceCapabilities(
                adapter_ids=adapters,
                contract_ids=contracts,
                jobs=(),
                execution_authorizations=(),
                queue={},
                recent_jobs=(),
            )
        _permit(key, project_id, _READ)
        if registry.get_project(project_id, project_version) is None:
            raise _ApiError(404, "project-not-found")
        tasks = registry.list_tasks(project_id, project_version)
        scopes = {task.scope for task in tasks}
        offerings = (
            tuple(
                JobOffering(
                    kind=kind, scope=task.scope, handler_id=handler, title=handler
                )
                for task in tasks
                for kind in _JOB_KINDS
                for handler in handlers.get((project_id, task.scope.task_id, kind), ())
            )
            if job_offerings is None
            else tuple(
                offering for offering in job_offerings if offering.scope in scopes
            )
        )
        choices = []
        if key.role in _EXECUTE:
            for grant in ledger.list_authorizations(project_id):
                if (
                    grant.project_version != project_version
                    or grant.mode != "runtime"
                    or "execute" not in grant.operations
                    or key.runtime_authorization_id
                    not in {None, grant.authorization_id}
                    or (key.role == "execute" and key.runtime_authorization_id is None)
                ):
                    continue
                usage = ledger.authorization_usage(grant.authorization_id)
                if usage is not None:
                    choices.append(
                        ExecutionAuthorizationOption(authorization=grant, usage=usage)
                    )
        return WorkspaceCapabilities(
            adapter_ids=adapters,
            contract_ids=contracts,
            jobs=offerings,
            execution_authorizations=tuple(choices),
            queue=jobs.status_counts(project_id, project_version),
            recent_jobs=jobs.recent(project_id, project_version),
            last_worker_activity=jobs.last_worker_activity(project_id, project_version),
            application=_application_activity(
                ledger.project_attempts(project_id, project_version)
            ),
        )

    @app.get("/v1/projects")
    def projects(
        key: Annotated[ApiGrant, Depends(principal)],
        project_id: PublicId | None = None,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> Page[ProjectDefinition]:
        if project_id is not None:
            _permit(key, project_id, _READ)
        rows = tuple(
            row
            for row in registry.list_projects(project_id=project_id)
            if key.allows(row.project_id, _READ)
        )
        return _page(rows, limit, offset)

    @app.post("/v1/projects")
    def add_project(
        project: ProjectDefinition, key: Annotated[ApiGrant, Depends(principal)]
    ) -> ProjectDefinition:
        _permit(key, project.project_id, _OWNER)
        adapters, _ = gateway.installed_capabilities()
        if not set(project.adapter_ids).issubset(adapters):
            raise _ApiError(422, "unsupported-adapter")
        registry.register_project(project)
        return project

    @app.get("/v1/tasks")
    def tasks(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> Page[TaskDefinition]:
        _permit(key, project_id, _READ)
        return _page(registry.list_tasks(project_id, project_version), limit, offset)

    @app.post("/v1/tasks")
    def add_task(
        task: TaskDefinition, key: Annotated[ApiGrant, Depends(principal)]
    ) -> TaskDefinition:
        _permit(key, task.scope.project_id, _OWNER)
        _, contracts = gateway.installed_capabilities()
        if not {task.input_contract_id, task.output_contract_id}.issubset(contracts):
            raise _ApiError(422, "unsupported-contract")
        registry.register_task(task)
        return task

    def research_scope(
        key: ApiGrant,
        project_id: PublicId,
        revision: int,
        roles: frozenset[ApiRole],
    ) -> None:
        _permit(key, project_id, roles)
        if registry.get_project(project_id, revision) is None:
            raise _ApiError(404, "project-not-found")

    @app.get("/v1/research-assets/prompts")
    def prompt_drafts(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> tuple[AssetDraft, ...]:
        research_scope(key, project_id, project_version, _READ)
        return research_assets.drafts(project_id, "prompt")

    @app.put("/v1/research-assets/prompts/{prompt_id}/draft")
    def save_prompt(
        prompt_id: PublicId,
        project_id: PublicId,
        payload: WritePromptDraft,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> AssetDraft:
        research_scope(key, project_id, project_version, _OPERATE)
        if payload.definition.based_on:
            research_assets.revision(project_id, "prompt", payload.definition.based_on)
        return research_assets.save(
            project_id, "prompt", prompt_id, payload.expected_edit, payload.definition
        )

    @app.post("/v1/research-assets/prompts/{prompt_id}/publish")
    def publish_prompt(
        prompt_id: PublicId,
        project_id: PublicId,
        payload: PublishAsset,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> AssetRevision:
        research_scope(key, project_id, project_version, _OWNER)
        return research_assets.publish(
            project_id, "prompt", prompt_id, payload.expected_edit
        )

    @app.get("/v1/research-assets/prompts/{prompt_id}/revisions")
    def prompt_revisions(
        prompt_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> tuple[AssetRevision, ...]:
        research_scope(key, project_id, project_version, _READ)
        return research_assets.revisions(project_id, "prompt", prompt_id)

    @app.post("/v1/research-assets/prompts/{prompt_id}/preview")
    def preview_prompt(
        prompt_id: PublicId,
        project_id: PublicId,
        payload: PromptPreview,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> ResolvedPrompt:
        research_scope(key, project_id, project_version, _READ)
        if payload.revision is None:
            definition = research_assets.draft(
                project_id, "prompt", prompt_id
            ).definition
        else:
            definition = research_assets.revision(
                project_id,
                "prompt",
                RecordRef(identity=prompt_id, revision=payload.revision),
            ).definition
        content = PromptDefinition.model_validate(definition).resolve(payload.variables)
        return ResolvedPrompt(
            content=content,
            character_count=len(content),
            content_sha256=input_digest(content),
        )

    @app.get("/v1/research-assets/prompt-bindings")
    def prompt_bindings(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> tuple[PromptBinding, ...]:
        research_scope(key, project_id, project_version, _READ)
        return research_assets.prompt_bindings(project_id, project_version)

    @app.post("/v1/strategies/from-prompt")
    def strategy_from_prompt(
        payload: PromptStrategyRegistration,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> StrategyDefinition:
        strategy = payload.strategy
        research_scope(key, strategy.project_id, strategy.project_version, _OWNER)
        if strategy.provider is None:
            raise _ApiError(422, "prompt-provider-strategy-required")
        revision = research_assets.revision(
            strategy.project_id, "prompt", payload.prompt
        )
        content = PromptDefinition.model_validate(revision.definition).resolve(
            payload.variables
        )
        provider = strategy.provider.model_copy(update={"system_prompt": content})
        strategy = strategy.model_copy(update={"provider": provider})
        gateway.validate_strategy_registration(strategy)
        bound = PromptBinding(
            strategy=strategy.ref,
            prompt=revision.ref,
            prompt_sha256=revision.definition_sha256,
            resolved_sha256=input_digest(content),
        )
        with research_assets.transaction(write=True) as connection:
            registered = registry.register_strategy(strategy, connection=connection)
            research_assets.bind_prompt(
                connection,
                strategy.project_id,
                strategy.project_version,
                bound,
                registered=registered,
            )
        return strategy

    @app.get("/v1/research-assets/evidence/{kind}")
    def evidence_drafts(
        kind: Literal["datasets", "evaluators"],
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> tuple[AssetDraft, ...]:
        research_scope(key, project_id, project_version, _OWNER)
        return research_assets.drafts(project_id, kind)

    @app.put("/v1/research-assets/evidence/{kind}/{asset_id}/draft")
    def save_evidence_draft(
        kind: Literal["datasets", "evaluators"],
        asset_id: PublicId,
        project_id: PublicId,
        payload: WriteEvidenceAsset,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> AssetDraft:
        research_scope(key, project_id, project_version, _OWNER)
        expected = DatasetDefinition if kind == "datasets" else EvaluatorDefinition
        if not isinstance(payload.definition, expected):
            raise _ApiError(422, "asset-definition-mismatch")
        return research_assets.save(
            project_id, kind, asset_id, payload.expected_edit, payload.definition
        )

    @app.post("/v1/research-assets/evidence/datasets/{asset_id}/import")
    def import_dataset(
        asset_id: PublicId,
        project_id: PublicId,
        payload: ImportDataset,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> AssetDraft:
        research_scope(key, project_id, project_version, _OWNER)
        return research_assets.save(
            project_id,
            "datasets",
            asset_id,
            payload.expected_edit,
            payload.definition(),
        )

    @app.post("/v1/research-assets/evidence/{kind}/{asset_id}/publish")
    def publish_evidence(
        kind: Literal["datasets", "evaluators"],
        asset_id: PublicId,
        project_id: PublicId,
        payload: PublishAsset,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> AssetRevision:
        research_scope(key, project_id, project_version, _OWNER)
        return research_assets.publish(
            project_id, kind, asset_id, payload.expected_edit
        )

    @app.get("/v1/research-assets/evidence/{kind}/{asset_id}/revisions")
    def evidence_revisions(
        kind: Literal["datasets", "evaluators"],
        asset_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> tuple[AssetRevision, ...]:
        research_scope(key, project_id, project_version, _OWNER)
        return research_assets.revisions(project_id, kind, asset_id)

    @app.post("/v1/research-assets/evaluator-preview")
    def evaluator_preview(
        project_id: PublicId,
        payload: EvaluatorPreview,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> EvaluatorPreviewResult:
        research_scope(key, project_id, project_version, _OWNER)
        return payload.definition.preview(payload.actual, payload.expected)

    @app.get("/v1/research-assets/study-suites")
    def managed_suites(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> tuple[ManagedSuiteView, ...]:
        research_scope(key, project_id, project_version, _READ)
        return tuple(
            ManagedSuiteView(
                ref=row.ref,
                scope=row.scope,
                dataset=row.dataset,
                evaluator=row.evaluator,
            )
            for row in research_assets.managed_suites(project_id)
            if row.scope.project_version == project_version
        )

    @app.post("/v1/research-assets/study-suites")
    def register_managed_suite(
        payload: RegisterManagedSuite, key: Annotated[ApiGrant, Depends(principal)]
    ) -> ManagedSuiteView:
        scope = payload.source_task
        research_scope(key, scope.project_id, scope.project_version, _OWNER)
        linked = study_service().link_assets(payload)
        return ManagedSuiteView(
            ref=linked.ref,
            scope=linked.scope,
            dataset=linked.dataset,
            evaluator=linked.evaluator,
        )

    @app.get("/v1/strategies")
    def strategies(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> Page[StrategyDefinition]:
        _permit(key, project_id, _READ)
        return _page(
            registry.list_strategies(project_id, project_version), limit, offset
        )

    @app.post("/v1/strategies")
    def add_strategy(
        strategy: StrategyDefinition, key: Annotated[ApiGrant, Depends(principal)]
    ) -> StrategyDefinition:
        _permit(key, strategy.project_id, _OWNER)
        adapters, _ = gateway.installed_capabilities()
        if strategy.adapter_id not in adapters:
            raise _ApiError(422, "unsupported-adapter")
        gateway.validate_strategy_registration(strategy)
        registry.register_strategy(strategy)
        return strategy

    @app.post("/v1/strategy-configurations/digest")
    def strategy_configuration_digest(
        project_id: PublicId,
        payload: StrategyConfigurationInput,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> StrategyConfigurationDigest:
        _permit(key, project_id, _OWNER)
        project = registry.get_project(project_id, project_version)
        if project is None:
            raise _ApiError(404, "project-not-found")
        profile = payload.profile
        model = ModelAccess(provider_id=profile.provider_id, model_id=profile.model_id)
        if model not in project.allowed_models:
            raise _ApiError(403, "model-not-permitted")
        return StrategyConfigurationDigest(
            configuration_sha256=configuration_digest(payload.config, profile)
        )

    def scoped_records(
        project_id: str, project_version: int
    ) -> tuple[ExperimentRecord, ...]:
        definitions = registry.list_tasks(project_id, project_version)
        allowed = {
            (
                row.ref.strategy_id,
                row.ref.version,
                row.registration.option.configuration_sha256,
            )
            for row in registry.list_strategies(project_id, project_version)
        }
        rows = {}
        for definition in definitions:
            task = definition.decision
            for row in memory.find(task_family=task.task_family):
                scope = row.scope
                if (
                    (row.strategy_id, row.strategy_version, scope.configuration_sha256)
                    in allowed
                    and scope.scope == task.scope
                    and scope.dataset_id == task.dataset_id
                    and scope.dataset_revision == task.dataset_revision
                    and scope.dataset_sha256 == task.dataset_sha256
                    and row.evaluation_protocol_sha256 == task.evaluator_sha256
                ):
                    rows[row.experiment_id, row.version] = row
        return tuple(rows[k] for k in sorted(rows))

    @app.get("/v1/evidence")
    def evidence(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> Page[EvidenceSignal]:
        _permit(key, project_id, _READ)
        rows = tuple(
            EvidenceSignal.from_record(row)
            for row in scoped_records(project_id, project_version)
        )
        return _page(rows, limit, offset)

    @app.get("/v1/evidence-detail")
    @app.get("/v1/evidence/{experiment_id}")
    def experiment_detail(
        experiment_id: str,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
        experiment_version: Version = 1,
    ) -> ExperimentRecord:
        _permit(key, project_id, _READ)
        for record in scoped_records(project_id, project_version):
            if (record.experiment_id, record.version) == (
                experiment_id,
                experiment_version,
            ):
                return record
        raise _ApiError(404, "evidence-not-found")

    @app.get("/v1/strategy-states")
    def strategy_states(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> Page[ScopedStrategyState]:
        _permit(key, project_id, _READ)
        tasks = registry.list_tasks(project_id, project_version)
        definitions = registry.list_strategies(project_id, project_version)
        rows = tuple(
            ScopedStrategyState(
                scope=task.scope,
                strategy=strategy.ref,
                state=registry.strategy_state(task.scope, strategy.ref),
            )
            for task in tasks
            for strategy in definitions
            if task.decision.task_family in strategy.registration.option.task_families
        )
        return _page(rows, limit, offset)

    @app.get("/v1/runtime-capacity")
    def runtime_capacity(
        project_id: PublicId,
        request: Request,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
        connection_id: PublicId | None = None,
    ) -> tuple[ProviderCapacityIssue, ...]:
        _permit(key, project_id, _READ)
        project = registry.get_project(project_id, project_version)
        if project is None:
            raise _ApiError(404, "project-not-found")
        connection_limits = {}
        if connection_id is not None:
            store = provider_owner(request, key)
            matches = tuple(
                record
                for record in store.connections()
                if record.ref.identity == connection_id
            )
            if not matches:
                raise _ApiError(404, "provider-connection-unavailable")
            latest = max(matches, key=lambda record: record.ref.revision)
            if project_id not in latest.projects:
                raise _ApiError(404, "provider-connection-unavailable")
            connection_limits[connection_id] = latest.limits
        return ledger.provider_capacity_snapshot(
            project_id,
            connection_limits,
            project_max_requests=project.limits.max_requests,
            project_max_cost=project.limits.max_cost_usd,
            project_max_model_calls=project.limits.max_model_calls,
        )

    @app.get("/v1/runtime-strategies")
    def runtime_strategies(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> Page[RuntimeStrategyEligibility]:
        _permit(key, project_id, _READ)
        project = registry.get_project(project_id, project_version)
        if project is None:
            raise _ApiError(404, "project-not-found")
        rows = tuple(
            row
            for task in registry.list_tasks(project_id, project_version)
            for row in gateway.runtime_strategies(project, task)
        )
        return _page(rows, limit, offset)

    @app.get("/v1/overview")
    def overview(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> Overview:
        _permit(key, project_id, _READ)
        if registry.get_project(project_id, project_version) is None:
            raise _ApiError(404, "project-not-found")
        rows = ledger.project_attempts(project_id, project_version)
        jobs_by_status = jobs.status_counts(project_id, project_version)
        records = scoped_records(project_id, project_version)
        tasks = registry.list_tasks(project_id, project_version)
        measurements = tuple(
            row.observation.metrics for row in rows if row.observation is not None
        )
        costs = tuple(m.cost_usd for m in measurements if m.cost_usd is not None)
        calls = tuple(m.model_calls for m in measurements if m.model_calls is not None)
        return Overview(
            active_strategies=sum(
                registry.active_strategy(row.scope) is not None for row in tasks
            ),
            provider_requests=sum(calls),
            measured_cost_usd=_money_sum(costs),
            uncertain_reservations_usd=_money_sum(
                _uncertain_reservation(row) for row in rows
            ),
            requests=len(rows),
            outcomes={
                "PASS": sum(row.outcome == "PASS" for row in records),
                "FAIL": sum(row.outcome == "FAIL" for row in records),
                "INCONCLUSIVE": sum(row.outcome == "INCONCLUSIVE" for row in records),
            },
            active_jobs=jobs_by_status.get("queued", 0)
            + jobs_by_status.get("running", 0),
            interrupted_jobs=jobs_by_status.get("interrupted", 0),
            requests_with_unknown_model_calls=len(rows) - len(calls),
            requests_with_unknown_cost=len(rows) - len(costs),
            can_revoke=key.allows(project_id, _OWNER),
            can_cancel_jobs=key.allows(project_id, _OPERATE),
        )

    def execution_authority(
        key: ApiGrant,
        project_id: str,
        supplied: str | None,
        *,
        roles: frozenset[ApiRole] = _EXECUTE,
    ) -> str:
        _permit(key, project_id, roles)
        bound = key.runtime_authorization_id
        if bound is not None and supplied not in {None, bound}:
            raise _ApiError(403, "authorization-forbidden")
        identity = bound or supplied
        if identity is None or (bound is None and key.role in {"execute", "research"}):
            raise _ApiError(403, "authorization-required")
        return identity

    @app.post("/v1/decisions")
    def decision(
        payload: ExecutionSubmission, key: Annotated[ApiGrant, Depends(principal)]
    ) -> RuntimeDecision:
        authorization = execution_authority(
            key, payload.request.scope.project_id, payload.authorization_id, roles=_READ
        )
        return gateway.preview(payload.request, authorization_id=authorization)

    @app.post("/v1/executions", response_model=RuntimeResult)
    def execute(
        request: Request,
        payload: ReviewedExecutionSubmission,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> RuntimeResult | JSONResponse:
        authorization = execution_authority(
            key, payload.request.scope.project_id, payload.authorization_id
        )
        details: dict[str, Any] = {}
        result = gateway.execute(
            payload.request,
            authorization_id=authorization,
            reviewed_decision_sha256=payload.reviewed_decision_sha256,
            on_capacity_refusal=lambda exc: details.update(
                capacity_details(request, exc)
            ),
        )
        if details:
            return JSONResponse({**result.model_dump(mode="json"), **details})
        return result

    @app.post("/v1/decisions/review")
    def reviewed_decision(
        payload: ExecutionSubmission, key: Annotated[ApiGrant, Depends(principal)]
    ) -> RuntimeReview:
        authorization = execution_authority(
            key, payload.request.scope.project_id, payload.authorization_id, roles=_READ
        )
        return gateway.review(payload.request, authorization_id=authorization)

    def execution_scope(
        project_id: PublicId,
        task_id: PublicId,
        project_version: Version = 1,
        task_version: Version = 1,
    ) -> DeploymentScope:
        return DeploymentScope(
            project_id=project_id,
            project_version=project_version,
            task_id=task_id,
            task_version=task_version,
        )

    @app.get("/v1/decision-receipts")
    def decision_receipts(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version = 1,
    ) -> tuple[DecisionReceiptSummary, ...]:
        _permit(key, project_id, _EXECUTE)
        if key.role == "execute" and key.runtime_authorization_id is None:
            raise _ApiError(403, "authorization-required")
        if registry.get_project(project_id, project_version) is None:
            raise _ApiError(404, "project-not-found")
        visible = sorted(
            (
                attempt
                for attempt in ledger.project_attempts(project_id, project_version)
                if attempt.intent.mode == "runtime"
                and key.runtime_authorization_id in {None, attempt.authorization_id}
            ),
            key=lambda attempt: (attempt.updated_at, attempt.intent.request_id),
            reverse=True,
        )
        return tuple(
            DecisionReceiptSummary(
                request_id=row.intent.request_id,
                scope=DeploymentScope(
                    project_id=project_id,
                    project_version=project_version,
                    task_id=row.intent.task_id,
                    task_version=row.intent.task_version,
                ),
                authorization_id=row.authorization_id,
                state=row.state,
                updated_at=row.updated_at,
            )
            for row in visible[:12]
        )

    @app.get("/v1/executions/{request_id}")
    def execution(
        request_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        scope: Annotated[DeploymentScope, Depends(execution_scope)],
        authorization_id: PublicId | None = None,
    ) -> RuntimeAttempt:
        authorization = execution_authority(key, scope.project_id, authorization_id)
        attempt = gateway.get_attempt(scope, request_id, authorization_id=authorization)
        if attempt is None:
            raise _ApiError(404, "execution-not-found")
        return attempt

    @app.post("/v1/executions/{request_id}/cancel")
    def cancel_execution(
        request_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        scope: Annotated[DeploymentScope, Depends(execution_scope)],
        authorization_id: PublicId | None = None,
    ) -> RuntimeAttempt:
        authorization = execution_authority(key, scope.project_id, authorization_id)
        attempt = gateway.cancel(scope, request_id, authorization_id=authorization)
        if attempt is None:
            raise _ApiError(404, "execution-not-found")
        return attempt

    def register_jobs(path: str, kind: JobKind) -> None:
        @app.get(path)
        def list_jobs(
            project_id: PublicId,
            key: Annotated[ApiGrant, Depends(principal)],
            project_version: Version | None = None,
            limit: Limit = 50,
            offset: Offset = 0,
        ) -> Page[JobReceipt]:
            _permit(key, project_id, _READ)
            rows = jobs.list(
                project_id,
                kind=kind,
                project_version=project_version,
                limit=limit + 1,
                offset=offset,
            )
            return Page(
                items=rows[:limit],
                next_offset=offset + limit if len(rows) > limit else None,
            )

        @app.post(path, status_code=202)
        def submit(
            payload: JobSubmission, key: Annotated[ApiGrant, Depends(principal)]
        ) -> JobReceipt:
            scope = payload.scope
            _permit(key, scope.project_id, _OPERATE)
            if (
                payload.kind != kind
                or payload.handler_id
                not in handlers.get((scope.project_id, scope.task_id, kind), ())
                or registry.get_task(scope) is None
                or (
                    job_offerings is not None
                    and not any(
                        offering.scope == scope
                        and offering.kind == kind
                        and offering.handler_id == payload.handler_id
                        for offering in job_offerings
                    )
                )
            ):
                raise _ApiError(403, "job-not-permitted")
            return jobs.enqueue(payload)

        @app.get(path + "/{job_id}")
        def job(
            job_id: PublicId,
            project_id: PublicId,
            key: Annotated[ApiGrant, Depends(principal)],
        ) -> JobReceipt:
            _permit(key, project_id, _READ)
            receipt = jobs.get(project_id, job_id)
            if receipt is None or receipt.submission.kind != kind:
                raise _ApiError(404, "job-not-found")
            return receipt

        @app.post(path + "/{job_id}/cancel")
        def cancel_job(
            job_id: PublicId,
            project_id: PublicId,
            key: Annotated[ApiGrant, Depends(principal)],
        ) -> JobReceipt:
            _permit(key, project_id, _OPERATE)
            job(job_id, project_id, key)
            receipt = jobs.cancel(project_id, job_id)
            if receipt is None:
                raise _ApiError(404, "job-not-found")
            return receipt

    register_jobs("/v1/experiments", "experiment")
    register_jobs("/v1/optimization-jobs", "optimization")

    @app.get("/v1/experiments/{job_id}/evidence")
    def experiment_job_evidence(
        job_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> ExperimentRecord:
        _permit(key, project_id, _READ)
        job = jobs.get(project_id, job_id)
        if (
            job is None
            or job.submission.kind != "experiment"
            or job.summary is None
            or job.summary.report_sha256 is None
        ):
            raise _ApiError(404, "evidence-not-found")
        run_id = "job-" + input_digest(job.submission.model_dump(mode="json"))
        record = experiment_detail(
            run_id,
            project_id,
            key,
            project_version=job.scope.project_version,
        )
        if record.digest != job.summary.report_sha256:
            raise _ApiError(503, "report-integrity-failed")
        return record

    def configured_optimizer() -> FixtureOptimization:
        if fixture_optimizer is None:
            raise _ApiError(404, "fixture-optimizer-unavailable")
        return fixture_optimizer

    @app.post("/v1/fixture-optimizations", status_code=202)
    def submit_fixture_optimization(
        payload: FixtureOptimizationRequest,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> JobReceipt:
        _permit(key, payload.scope.project_id, _OPERATE)
        if registry.get_task(payload.scope) is None:
            raise _ApiError(404, "fixture-optimizer-scope-unavailable")
        return configured_optimizer().submit(payload)

    @app.get("/v1/fixture-optimizations/held-out-options")
    def fixture_held_out_options(
        project_id: PublicId, key: Annotated[ApiGrant, Depends(principal)]
    ) -> HeldOutReviewOptions:
        _permit(key, project_id, _OWNER)
        optimizer = configured_optimizer()
        if optimizer.scope.project_id != project_id:
            raise _ApiError(404, "fixture-optimizer-scope-unavailable")
        return optimizer.held_out_options(project_id)

    @app.get("/v1/fixture-optimizations/{job_id}")
    def fixture_optimization_plan(
        job_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> OptimizationPlan:
        _permit(key, project_id, _READ)
        plan = configured_optimizer().plan(project_id, job_id)
        if plan is None:
            raise _ApiError(404, "fixture-optimization-plan-not-found")
        return plan

    def recorded_optimization_report(job: JobReceipt) -> OptimizationReport:
        if optimization_journal is None or job.submission.kind != "optimization":
            raise _ApiError(404, "report-unavailable")
        expected = job.summary.report_sha256 if job.summary is not None else None
        if expected is None and (
            job.submission.handler_id != FIXTURE_OPTIMIZATION_HANDLER
            or job.status != "interrupted"
        ):
            raise _ApiError(404, "report-unavailable")
        saved = optimization_journal.get(optimization_run_id(job.submission))
        if saved is None or saved.status != "finished" or saved.report is None:
            raise _ApiError(404, "report-unavailable")
        if expected is not None and input_digest(saved.report) != expected:
            raise _ApiError(503, "report-integrity-failed")
        return OptimizationReport.model_validate(saved.report)

    @app.get("/v1/optimization-jobs/{job_id}/report")
    def optimizer_report(
        job_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> OptimizationReport:
        _permit(key, project_id, _READ)
        job = jobs.get(project_id, job_id)
        if job is None:
            raise _ApiError(404, "report-unavailable")
        return recorded_optimization_report(job)

    @app.post("/v1/fixture-optimizations/{job_id}/held-out-review")
    def prepare_held_out_review(
        job_id: PublicId,
        project_id: PublicId,
        payload: HeldOutReviewRequest,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HeldOutReview:
        _permit(key, project_id, _OWNER)
        optimizer = configured_optimizer()
        job = jobs.get(project_id, job_id)
        if job is None or job.submission.handler_id != FIXTURE_OPTIMIZATION_HANDLER:
            raise _ApiError(404, "fixture-optimization-plan-not-found")
        return optimizer.prepare_held_out(
            job, recorded_optimization_report(job), payload
        )

    @app.get("/v1/fixture-optimizations/{job_id}/held-out-review")
    def retrieve_held_out_review(
        job_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> HeldOutReview | None:
        _permit(key, project_id, _OWNER)
        optimizer = configured_optimizer()
        if optimizer.plan(project_id, job_id) is None:
            raise _ApiError(404, "fixture-optimization-plan-not-found")
        return optimizer.held_out_review(project_id, job_id)

    @app.get("/v1/authorizations")
    def authorizations(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        project_version: Version | None = None,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> Page[RuntimeAuthorization]:
        _permit(key, project_id, _OPERATE)
        rows = ledger.list_authorizations(project_id)
        if project_version is not None:
            rows = tuple(row for row in rows if row.project_version == project_version)
        return _page(rows, limit, offset)

    @app.post("/v1/authorizations")
    def add_authorization(
        payload: RuntimeAuthorization, key: Annotated[ApiGrant, Depends(principal)]
    ) -> RuntimeAuthorization:
        _permit(key, payload.project_id, _OWNER)
        try:
            gateway.validate_authorization_registration(payload)
        except RuntimeGatewayError as exc:
            status = 404 if exc.code == "project-not-found" else 422
            raise _ApiError(status, exc.code) from exc
        ledger.register_authorization(payload)
        return payload

    @app.post("/v1/authorizations/{authorization_id}/revoke")
    def revoke(
        authorization_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> dict[str, bool]:
        _permit(key, project_id, _OWNER)
        grant = ledger.get_authorization(authorization_id)
        if grant is None or grant.project_id != project_id:
            raise _ApiError(404, "authorization-not-found")
        ledger.revoke_authorization(authorization_id)
        return {"revoked": True}

    @app.get("/v1/authorizations/{authorization_id}/state")
    def authorization_state(
        authorization_id: PublicId,
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
    ) -> RuntimeUsage:
        _permit(key, project_id, _OPERATE)
        grant = ledger.get_authorization(authorization_id)
        if grant is None or grant.project_id != project_id:
            raise _ApiError(404, "authorization-not-found")
        usage = ledger.authorization_usage(authorization_id)
        if usage is None:
            raise _ApiError(404, "authorization-not-found")
        return usage

    @app.get("/v1/metrics")
    def metrics(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        authorization_id: PublicId | None = None,
    ) -> RuntimeUsage:
        authorization = execution_authority(key, project_id, authorization_id)
        grant = ledger.get_authorization(authorization)
        if grant is None or grant.project_id != project_id:
            raise _ApiError(404, "authorization-not-found")
        usage = ledger.authorization_usage(authorization)
        if usage is None:
            raise _ApiError(404, "authorization-not-found")
        return usage

    @app.get("/v1/audit")
    def audit(
        project_id: PublicId,
        key: Annotated[ApiGrant, Depends(principal)],
        request_id: PublicId | None = None,
        after_sequence: Offset = 0,
        limit: Limit = 50,
    ) -> Page[RuntimeAuditEvent]:
        _permit(key, project_id, _OPERATE)
        rows = ledger.audit(
            project_id, request_id, after_sequence=after_sequence, limit=limit
        )
        return Page(
            items=rows, next_offset=rows[-1].sequence if len(rows) == limit else None
        )

    return app

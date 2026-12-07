"""Read models for protected control-center discovery."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from agent_optimizer_lab.composition.contract import CompositionConfig
from agent_optimizer_lab.contracts import (
    CostUsd,
    Count,
    JsonData,
    MetricResult,
    RequiredText,
)
from agent_optimizer_lab.datasets.catalog import (
    BenchmarkManifest,
    BenchmarkVerification,
)
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.runtime.ledger import (
    AttemptState,
    RuntimeAuthorization,
    RuntimeUsage,
)
from agent_optimizer_lab.runtime.registry import DeploymentScope
from agent_optimizer_lab.service.auth import ApiRole
from agent_optimizer_lab.service.jobs import JobKind, JobReceipt


class ServiceSession(ResearchModel):
    role: ApiRole
    project_ids: tuple[PublicId, ...]
    expires_at: Timestamp
    application_version: str
    queue_schema_version: Count


type WorkstationMode = Literal["fixture", "live", "offline", "unknown"]


class WorkstationStatus(ResearchModel):
    mode: WorkstationMode = "unknown"
    discovery_configured: bool = False
    inference_configured: bool = False


class DecisionReceiptSummary(ResearchModel):
    request_id: PublicId
    scope: DeploymentScope
    authorization_id: PublicId
    state: AttemptState
    updated_at: Timestamp


class JobOffering(ResearchModel):
    """Host-declared submission scope and safe, read-only configuration."""

    kind: JobKind
    scope: DeploymentScope
    handler_id: PublicId
    title: RequiredText
    configuration: JsonData = None


class ExecutionAuthorizationOption(ResearchModel):
    authorization: RuntimeAuthorization
    usage: RuntimeUsage


class WorkspaceCapabilities(ResearchModel):
    adapter_ids: tuple[str, ...]
    contract_ids: tuple[str, ...]
    jobs: tuple[JobOffering, ...]
    execution_authorizations: tuple[ExecutionAuthorizationOption, ...]
    queue: dict[str, int]
    recent_jobs: tuple[JobReceipt, ...]
    last_worker_activity: Timestamp | None = None
    application: tuple[ApplicationActivity, ...] = ()


class ApplicationActivity(ResearchModel):
    provider_id: str
    model_id: str
    connection_id: PublicId | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    requests: Count
    model_calls: Count
    cost_usd: CostUsd
    unknown_calls: Count
    unknown_cost: Count
    open_reservations_usd: CostUsd
    uncertain_reservations_usd: CostUsd
    recent_measurements: tuple[MetricResult, ...]


class BenchmarkCatalogEntry(ResearchModel):
    manifest: BenchmarkManifest
    verification: BenchmarkVerification


class StrategyConfigurationInput(ResearchModel):
    config: CompositionConfig
    profile: ModelProfile


class StrategyConfigurationDigest(ResearchModel):
    configuration_sha256: Digest

"""Read-only AOLAB tools over the official local MCP stdio transport."""

import asyncio
import os
from collections import Counter
from collections.abc import Callable
from typing import Annotated, Literal
from urllib.parse import urlsplit

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from agent_optimizer_lab.memory import EvidenceSignal
from agent_optimizer_lab.optimization.candidates import VariantFamily
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel
from agent_optimizer_lab.runtime.gateway import RuntimeDecision, RuntimeRequest
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    PositiveCount,
    ProjectDefinition,
    StrategyRef,
    TaskDefinition,
)
from agent_optimizer_lab.sdk import AOLAB, AOLABError, JobKind, Page
from agent_optimizer_lab.service.jobs import JobReceipt

_PAGE_LIMIT = 100
_DEFAULT_BASE_URL = "http://127.0.0.1:8080"
_READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_SERVICE_ERRORS = {
    401: "AOLAB API authentication failed.",
    403: "The AOLAB API key cannot access this operation or project.",
    404: "The requested AOLAB record was not found.",
    422: "The AOLAB API rejected the request fields.",
}
type PageLimit = Annotated[int, Field(strict=True, ge=1, le=_PAGE_LIMIT)]
type PageOffset = Annotated[int, Field(strict=True, ge=0, le=100_000)]
type CaseCount = Annotated[int, Field(strict=True, ge=1, le=(2**63 - 1) // 2)]


class StrategyDiscovery(ResearchModel):
    project_id: str
    project_version: int
    strategy: StrategyRef
    variant: VariantFamily
    configuration_sha256: Digest
    task_families: tuple[str, ...]


class ExperimentPlan(ResearchModel):
    scope: DeploymentScope
    baseline: StrategyRef
    candidate: StrategyRef
    baseline_configuration_sha256: Digest
    candidate_configuration_sha256: Digest
    dataset_sha256: Digest
    evaluator_sha256: Digest
    case_count: int
    planned_attempts: int
    state: Literal["draft"] = "draft"


class ResearchSummary(ResearchModel):
    project_id: PublicId
    project_version: PositiveCount
    offset: int
    next_offset: int | None
    evidence_records: int
    by_outcome: dict[str, int]
    by_source: dict[str, int]
    by_strength: dict[str, int]


async def _call[**P, T](
    operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> T:
    try:
        return await asyncio.to_thread(operation, *args, **kwargs)
    except AOLABError as exc:
        message = _SERVICE_ERRORS.get(exc.status_code) if exc.status_code else None
        raise ToolError(message or "The AOLAB API request failed.") from None


def create_server(client: AOLAB) -> MCPServer[None]:
    """Expose only read-only calls on the caller's authenticated SDK client."""
    server: MCPServer[None] = MCPServer(
        "AOLAB",
        instructions="Inspect registered AOLAB projects and research metadata.",
        log_level="WARNING",
        subscriptions=False,
    )

    @server.tool(annotations=_READ_ONLY)
    async def list_projects(
        project_id: PublicId | None = None,
        limit: PageLimit = 50,
        offset: PageOffset = 0,
    ) -> Page[ProjectDefinition]:
        """List visible registered projects and revisions."""
        return await _call(
            client.list_projects, project_id=project_id, limit=limit, offset=offset
        )

    @server.tool(annotations=_READ_ONLY)
    async def list_tasks(
        project_id: PublicId,
        project_version: PositiveCount = 1,
        limit: PageLimit = 50,
        offset: PageOffset = 0,
    ) -> Page[TaskDefinition]:
        """List registered task revisions for one project."""
        return await _call(
            client.list_tasks,
            project_id=project_id,
            project_version=project_version,
            limit=limit,
            offset=offset,
        )

    @server.tool(annotations=_READ_ONLY)
    async def list_strategies(
        project_id: PublicId,
        project_version: PositiveCount = 1,
        limit: PageLimit = 50,
        offset: PageOffset = 0,
    ) -> Page[StrategyDiscovery]:
        """List registered strategy identities, variants, and task families."""
        page = await _call(
            client.list_strategies,
            project_id=project_id,
            project_version=project_version,
            limit=limit,
            offset=offset,
        )
        return Page[StrategyDiscovery](
            items=tuple(
                StrategyDiscovery(
                    project_id=item.project_id,
                    project_version=item.project_version,
                    strategy=item.ref,
                    variant=item.registration.variant,
                    configuration_sha256=item.registration.option.configuration_sha256,
                    task_families=tuple(sorted(item.registration.option.task_families)),
                )
                for item in page.items
            ),
            next_offset=page.next_offset,
        )

    @server.tool(annotations=_READ_ONLY)
    async def list_evidence(
        project_id: PublicId,
        project_version: PositiveCount = 1,
        limit: PageLimit = 50,
        offset: PageOffset = 0,
    ) -> Page[EvidenceSignal]:
        """List allowlisted evidence signals and their recorded applicability."""
        return await _call(
            client.list_evidence,
            project_id=project_id,
            project_version=project_version,
            limit=limit,
            offset=offset,
        )

    @server.tool(annotations=_READ_ONLY)
    async def preview_decision(
        request: RuntimeRequest, authorization_id: PublicId | None = None
    ) -> RuntimeDecision:
        """Preview the authenticated runtime decision for a supplied task input."""
        return await _call(client.preview, request, authorization_id=authorization_id)

    @server.tool(annotations=_READ_ONLY)
    async def plan_experiment(
        scope: DeploymentScope,
        candidate: StrategyRef,
        case_count: CaseCount,
        project_offset: PageOffset = 0,
        task_offset: PageOffset = 0,
        candidate_offset: PageOffset = 0,
        baseline_offset: PageOffset | None = None,
    ) -> ExperimentPlan:
        """Draft a paired comparison of a candidate and the project baseline."""
        projects = await list_projects(scope.project_id, _PAGE_LIMIT, project_offset)
        project = next(
            (
                row
                for row in projects.items
                if row.project_id == scope.project_id
                and row.version == scope.project_version
            ),
            None,
        )
        if project is None:
            raise ToolError(
                "The project revision is absent from the selected project page."
            )
        if candidate == project.baseline or candidate not in project.allowed_strategies:
            raise ToolError(
                "Choose a distinct candidate allowed by the project revision."
            )
        tasks = await list_tasks(
            scope.project_id, scope.project_version, _PAGE_LIMIT, task_offset
        )
        task = next((row for row in tasks.items if row.scope == scope), None)
        if task is None:
            raise ToolError("The task revision is absent from the selected task page.")
        strategies = await list_strategies(
            scope.project_id, scope.project_version, _PAGE_LIMIT, candidate_offset
        )
        strategy_rows = strategies.items
        if baseline_offset is not None and baseline_offset != candidate_offset:
            baseline_page = await list_strategies(
                scope.project_id, scope.project_version, _PAGE_LIMIT, baseline_offset
            )
            strategy_rows += baseline_page.items
        eligible = {
            row.strategy: row
            for row in strategy_rows
            if row.project_id == scope.project_id
            and row.project_version == scope.project_version
            and task.decision.task_family in row.task_families
        }
        if project.baseline not in eligible or candidate not in eligible:
            raise ToolError(
                "The selected pages must contain both applicable strategies."
            )
        return ExperimentPlan(
            scope=scope,
            baseline=project.baseline,
            candidate=candidate,
            baseline_configuration_sha256=eligible[
                project.baseline
            ].configuration_sha256,
            candidate_configuration_sha256=eligible[candidate].configuration_sha256,
            dataset_sha256=task.decision.dataset_sha256,
            evaluator_sha256=task.decision.evaluator_sha256,
            case_count=case_count,
            planned_attempts=2 * case_count,
        )

    @server.tool(annotations=_READ_ONLY)
    async def get_job_status(
        kind: JobKind, project_id: PublicId, job_id: PublicId
    ) -> JobReceipt:
        """Inspect the status and allowlisted summary of an existing job."""
        return await _call(client.job_status, kind, project_id, job_id)

    @server.tool(annotations=_READ_ONLY)
    async def research_summary(
        project_id: PublicId,
        project_version: PositiveCount = 1,
        limit: PageLimit = 50,
        offset: PageOffset = 0,
    ) -> ResearchSummary:
        """Count outcomes, sources, and strengths on one page of project evidence."""
        page = await list_evidence(project_id, project_version, limit, offset)
        return ResearchSummary(
            project_id=project_id,
            project_version=project_version,
            offset=offset,
            next_offset=page.next_offset,
            evidence_records=len(page.items),
            by_outcome=dict(Counter(item.outcome for item in page.items)),
            by_source=dict(Counter(item.source for item in page.items)),
            by_strength=dict(Counter(item.strength for item in page.items)),
        )

    return server


def _local_base_url(value: str) -> str:
    invalid = ValueError("AOLAB_BASE_URL must be a loopback HTTP origin.")
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise invalid from None
    if (
        url.scheme != "http"
        or url.hostname not in {"localhost", "127.0.0.1", "::1"}
        or url.username is not None
        or url.password is not None
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
        or port == 0
    ):
        raise invalid
    return value


def main() -> None:
    """Run the MCP server using stdin and stdout for protocol messages."""
    try:
        base_url = _local_base_url(os.environ.get("AOLAB_BASE_URL", _DEFAULT_BASE_URL))
        api_key = os.environ.get("AOLAB_API_KEY")
        if not api_key:
            raise ValueError("AOLAB_API_KEY is required.")
        client = AOLAB(base_url=base_url, api_key=api_key)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    create_server(client).run(transport="stdio")


if __name__ == "__main__":
    main()

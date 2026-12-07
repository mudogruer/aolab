import asyncio
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("mcp.server.mcpserver")

from mcp import Client, StdioServerParameters  # noqa: E402

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec  # noqa: E402
from agent_optimizer_lab.control import ModelAccess  # noqa: E402
from agent_optimizer_lab.decision import (  # noqa: E402
    DecisionTask,
    StrategyOption,
    configuration_digest,
)
from agent_optimizer_lab.memory import EvidenceScope, EvidenceSignal, ObservedMetrics  # noqa: E402
from agent_optimizer_lab.optimization.candidates import RegisteredConfiguration  # noqa: E402
from agent_optimizer_lab.routing.contract import ModelProfile  # noqa: E402
from agent_optimizer_lab.runtime.gateway import RuntimeDecision, RuntimeRequest  # noqa: E402
from agent_optimizer_lab.runtime.registry import (  # noqa: E402
    DeploymentScope,
    ProjectDefinition,
    ProjectLimits,
    StrategyDefinition,
    StrategyRef,
    TaskDefinition,
)
from agent_optimizer_lab.sdk import AOLAB, AOLABError, Page  # noqa: E402
from agent_optimizer_lab.service.jobs import JobReceipt, JobSubmission  # noqa: E402
from agent_optimizer_lab.service.mcp import create_server, main  # noqa: E402

_TOOL_NAMES = {
    "list_projects",
    "list_tasks",
    "list_strategies",
    "list_evidence",
    "preview_decision",
    "plan_experiment",
    "get_job_status",
    "research_summary",
}
_SCOPE = DeploymentScope(
    project_id="sample", project_version=2, task_id="classify", task_version=1
)
_BASELINE = StrategyRef(strategy_id="baseline", version="v1")
_CANDIDATE = StrategyRef(strategy_id="candidate", version="v1")
_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _strategy(strategy: StrategyRef) -> StrategyDefinition:
    config = CompositionConfig(
        composition_id=strategy.strategy_id,
        stages=(StageSpec(kind="execute", stage_id="execute"),),
    )
    profile = ModelProfile.model_validate(
        {
            "provider_id": "offline",
            "model_id": "deterministic",
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": False,
                "tool_calling": False,
                "reasoning": False,
                "max_context_tokens": 100,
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
    return StrategyDefinition(
        project_id=_SCOPE.project_id,
        project_version=_SCOPE.project_version,
        adapter_id="fixture",
        registration=RegisteredConfiguration(
            config=config,
            option=StrategyOption(
                strategy_id=strategy.strategy_id,
                version=strategy.version,
                kind="standard" if strategy == _BASELINE else "prompt",
                configuration_sha256=configuration_digest(config, profile),
                task_families=frozenset({"classification"}),
                profile=profile,
                estimated_cost_usd=Decimal(0),
                estimated_latency_ms=0,
            ),
        ),
    )


def test_protocol_registry_discovery_and_experiment_draft() -> None:
    client = Mock(spec_set=AOLAB)
    project = ProjectDefinition(
        project_id=_SCOPE.project_id,
        version=_SCOPE.project_version,
        task_families=("classification",),
        adapter_ids=("fixture",),
        baseline=_BASELINE,
        allowed_strategies=(_BASELINE, _CANDIDATE),
        allowed_models=(ModelAccess(provider_id="offline", model_id="deterministic"),),
        limits=ProjectLimits(max_requests=10, max_cost_usd=Decimal(0)),
    )
    task = TaskDefinition(
        scope=_SCOPE,
        input_contract_id="input",
        output_contract_id="output",
        decision=DecisionTask(
            task_family="classification",
            scope="fixture",
            dataset_id="offline-test",
            dataset_sha256="a" * 64,
            evaluator_sha256="b" * 64,
        ),
    )
    client.list_projects.return_value = Page[ProjectDefinition](
        items=(project,), next_offset=None
    )
    client.list_tasks.return_value = Page[TaskDefinition](
        items=(task,), next_offset=None
    )
    baseline = Page[StrategyDefinition](items=(_strategy(_BASELINE),), next_offset=100)
    candidate = Page[StrategyDefinition](
        items=(_strategy(_CANDIDATE),), next_offset=None
    )
    client.list_strategies.side_effect = lambda **query: (
        candidate if query["offset"] == 100 else baseline
    )

    async def scenario() -> None:
        async with Client(create_server(client)) as session:
            tools = (await session.list_tools()).tools
            assert {item.name for item in tools} == _TOOL_NAMES
            assert all(
                item.annotations and item.annotations.read_only_hint for item in tools
            )
            strategies = await session.call_tool(
                "list_strategies", {"project_id": "sample", "project_version": 2}
            )
            assert not strategies.is_error
            rows = strategies.structured_content["items"]
            assert rows[0]["strategy"] == _BASELINE.model_dump()
            assert "registration" not in rows[0]
            result = await session.call_tool(
                "plan_experiment",
                {
                    "scope": _SCOPE.model_dump(),
                    "candidate": _CANDIDATE.model_dump(),
                    "case_count": 3,
                    "candidate_offset": 100,
                    "baseline_offset": 0,
                },
            )
            assert not result.is_error
            assert result.structured_content["state"] == "draft"
            assert result.structured_content["planned_attempts"] == 6
            assert result.structured_content["dataset_sha256"] == "a" * 64
            denied = await session.call_tool(
                "plan_experiment",
                {
                    "scope": _SCOPE.model_dump(),
                    "candidate": _BASELINE.model_dump(),
                    "case_count": 3,
                },
            )
            assert denied.is_error

    asyncio.run(scenario())
    client.list_projects.assert_called_with(project_id="sample", limit=100, offset=0)
    client.list_tasks.assert_called_once_with(
        project_id="sample", project_version=2, limit=100, offset=0
    )
    client.list_strategies.assert_any_call(
        project_id="sample", project_version=2, limit=100, offset=100
    )
    client.submit_job.assert_not_called()
    client.execute.assert_not_called()


def test_protocol_preview_status_evidence_and_safe_errors() -> None:
    client = Mock(spec_set=AOLAB)
    evidence = EvidenceSignal(
        experiment_id="h001",
        version=1,
        observed_on=None,
        scope=EvidenceScope(
            task_family="classification", dataset_id="test", scope="test"
        ),
        strategy_id="candidate",
        strategy_version="v1",
        evaluation_protocol_sha256=None,
        outcome="FAIL",
        source="historical-report",
        strength="report-only",
        owner_approval="unreviewed",
        limitations=(),
        metrics=ObservedMetrics(),
    )
    client.list_evidence.return_value = Page[EvidenceSignal](
        items=(evidence,), next_offset=2
    )
    request = RuntimeRequest(
        scope=_SCOPE, request_id="request", input={"test": True}, deadline=_NOW
    )
    client.preview.return_value = RuntimeDecision(
        action="abstain", reasons=("fixture",)
    )
    client.job_status.return_value = JobReceipt(
        submission=JobSubmission(
            scope=_SCOPE, job_id="job", kind="experiment", handler_id="fixture"
        ),
        status="queued",
        cancel_requested=False,
        created_at=_NOW,
        updated_at=_NOW,
    )

    async def scenario() -> None:
        async with Client(create_server(client)) as session:
            bad_limit = await session.call_tool(
                "list_evidence", {"project_id": "sample", "limit": 101}
            )
            assert bad_limit.is_error
            client.list_evidence.assert_not_called()
            summary = await session.call_tool(
                "research_summary",
                {"project_id": "sample", "project_version": 2, "limit": 1, "offset": 1},
            )
            assert summary.structured_content == {
                "project_id": "sample",
                "project_version": 2,
                "offset": 1,
                "next_offset": 2,
                "evidence_records": 1,
                "by_outcome": {"FAIL": 1},
                "by_source": {"historical-report": 1},
                "by_strength": {"report-only": 1},
            }
            decision = await session.call_tool(
                "preview_decision",
                {
                    "request": request.model_dump(mode="json"),
                    "authorization_id": "scope-grant",
                },
            )
            assert decision.structured_content["action"] == "abstain"
            job = await session.call_tool(
                "get_job_status",
                {"kind": "experiment", "project_id": "sample", "job_id": "job"},
            )
            assert job.structured_content["status"] == "queued"
            client.list_evidence.side_effect = AOLABError(
                "private-upstream-string", status_code=403
            )
            refused = await session.call_tool("list_evidence", {"project_id": "sample"})
            assert refused.is_error
            assert "cannot access" in refused.content[0].text
            assert "private-upstream-string" not in refused.model_dump_json()

    asyncio.run(scenario())
    client.preview.assert_called_once_with(request, authorization_id="scope-grant")
    client.job_status.assert_called_once_with("experiment", "sample", "job")
    client.execute.assert_not_called()


def test_module_launches_a_stdio_server() -> None:
    repository = Path(__file__).resolve().parents[1]
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agent_optimizer_lab.service.mcp"],
        cwd=repository,
        env={
            "PYTHONPATH": str(repository / "src"),
            "AOLAB_BASE_URL": "http://127.0.0.1:8080",
            "AOLAB_API_KEY": "fixture-key",
        },
    )

    async def scenario() -> None:
        async with Client(params, read_timeout_seconds=10.0) as session:
            assert {
                item.name for item in (await session.list_tools()).tools
            } == _TOOL_NAMES

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "url",
    ["https://outside.invalid", "http://user:value@localhost", "http://localhost:0"],
)
def test_launcher_rejects_nonlocal_or_unsafe_origin(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setenv("AOLAB_BASE_URL", url)
    monkeypatch.setenv("AOLAB_API_KEY", "fixture-key")
    with pytest.raises(SystemExit, match="loopback HTTP origin"):
        main()


def test_launcher_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AOLAB_API_KEY", raising=False)
    monkeypatch.delenv("AOLAB_BASE_URL", raising=False)
    with pytest.raises(SystemExit, match="AOLAB_API_KEY is required"):
        main()

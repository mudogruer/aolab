"""Synthetic provider records and transports for the local fixture workstation."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec
from agent_optimizer_lab.control import ModelAccess
from agent_optimizer_lab.decision import (
    DecisionTask,
    StrategyOption,
    configuration_digest,
)
from agent_optimizer_lab.optimization.candidates import RegisteredConfiguration
from agent_optimizer_lab.providers.catalog import (
    CONTEXT_REQUEST_CONTRACTS,
    ConnectionDefinition,
    ContextBoundVerification,
    ModelCapabilities,
    PriceTier,
    PricingProfile,
    ProviderIdentity,
    ProviderKind,
    ProviderLimits,
    ProviderModel,
    ProviderStrategy,
    RecordRef,
    VerifiedSource,
)
from agent_optimizer_lab.providers.http_transport import HttpMethod
from agent_optimizer_lab.providers.inference import (
    ADAPTER_ID,
    INPUT_CONTRACT,
    OBJECT_OUTPUT_CONTRACT,
    OUTPUT_CONTRACT,
)
from agent_optimizer_lab.providers.vault import (
    CredentialIdentity,
    CredentialVault,
    ProviderError,
)
from agent_optimizer_lab.routing.contract import ModelProfile
from agent_optimizer_lab.runtime.gateway import RuntimeRequest
from agent_optimizer_lab.runtime.ledger import (
    RuntimeAuthorization,
    RuntimeBinding,
)
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    ProjectDefinition,
    ProjectLimits,
    StrategyDefinition,
    StrategyRef,
    TaskDefinition,
)
from agent_optimizer_lab.service.host import RuntimeHost, make_host
from agent_optimizer_lab.service.provider_studies import (
    DevelopmentSuite,
)
from agent_optimizer_lab.structured import ObjectSchema


def configure_provider(
    host: RuntimeHost,
    kind: ProviderKind,
    *,
    suite: DevelopmentSuite | None = None,
    additional_projects: tuple[str, ...] = (),
    additional_strategies: tuple[StrategyDefinition, ...] = (),
    connection_request_limit: int = 1,
    context_derived: bool = False,
    output_schema: ObjectSchema | None = None,
    register_runtime_grant: bool = True,
) -> tuple[RuntimeRequest, RuntimeAuthorization]:
    now = datetime.now(UTC)
    project = "fixture-" + kind
    scope = DeploymentScope(
        project_id=project, project_version=1, task_id="answer", task_version=1
    )
    ref = StrategyRef(strategy_id="standard", version="v1")
    access = ModelAccess(provider_id=kind, model_id="sample-001")
    context_limit = 400_000 if context_derived else 288
    output_limit = 64 if context_derived else 32
    budget = Decimal("0.50") if context_derived else Decimal("0.01")
    host.registry.register_project(
        ProjectDefinition(
            project_id=project,
            version=1,
            allowed_models=(
                access,
                *(
                    ModelAccess(
                        provider_id=item.registration.option.profile.provider_id,
                        model_id=item.registration.option.profile.model_id,
                    )
                    for item in additional_strategies
                ),
            ),
            allowed_strategies=(ref, *(item.ref for item in additional_strategies)),
            baseline=ref,
            adapter_ids=(ADAPTER_ID,),
            task_families=("answer",),
            limits=ProjectLimits(
                max_requests=5,
                max_model_calls=5,
                max_cost_usd=budget if context_derived else Decimal("0.1"),
            ),
        )
    )
    host.registry.register_task(
        TaskDefinition(
            scope=scope,
            input_contract_id=INPUT_CONTRACT,
            output_contract_id=OBJECT_OUTPUT_CONTRACT
            if output_schema
            else OUTPUT_CONTRACT,
            decision=DecisionTask(
                task_family="answer",
                scope=project,
                dataset_id=suite.ref.identity if suite else "fixture",
                dataset_sha256=suite.digest if suite else "0" * 64,
                evaluator_sha256=suite.evaluator_digest if suite else "1" * 64,
            ),
        )
    )
    credential = RecordRef(identity=project + "-key", revision=1)
    connection = ConnectionDefinition(
        ref=RecordRef(identity=project, revision=1),
        display_name="Fixture",
        provider=kind,
        credential=credential,
        projects=(project, *additional_projects),
        allowed_models=("sample-001",),
        limits=ProviderLimits(
            max_requests=connection_request_limit,
            max_cost_usd=budget,
            max_input_tokens=context_limit if context_derived else 256,
            max_output_tokens=output_limit,
        ),
    )
    host.providers.register_connection(connection)
    host.providers.put_credential(
        CredentialIdentity(project, kind, credential), "fake-key-provider-fixture"
    )
    active = RecordRef(identity=project, revision=2)
    host.providers.register_connection(
        connection.model_copy(update={"ref": active, "enabled": True})
    )
    source = VerifiedSource(
        source_url=(
            (
                "https://developers.openai.com/api/docs/models/sample-001"
                if kind == "openai"
                else "https://docs.mistral.ai/models/sample-001"
            )
            if context_derived
            else "https://example.invalid/rates"
        ),
        verified_at=now,
    )
    pricing = PricingProfile(
        **source.model_dump(),
        ref=RecordRef(identity=project + "-rate", revision=1),
        connection_id=project,
        provider=kind,
        requested_model="sample-001",
        expires_at=now + timedelta(days=1),
        reasoning_billing="included-in-output",
        tiers=(
            PriceTier(
                up_to_input_tokens=None,
                input=Decimal("0.75") if context_derived else Decimal("2"),
                output=Decimal("4.50") if context_derived else Decimal("4"),
                cached_read=Decimal("0.075") if context_derived else Decimal("1"),
            ),
        ),
        assumptions="Fictional rates for an offline fixture",
    )
    host.providers.register_price(pricing)
    model = ProviderModel(
        ref=RecordRef(identity=project + "-model", revision=1),
        connection_id=project,
        provider=kind,
        requested_model="sample-001",
        returned_models=("sample-001",),
        identity_type="snapshot",
        enabled=True,
        pricing=pricing.ref,
        verification=source,
        context_bound=ContextBoundVerification(
            source_url="https://example.invalid/fixture-context-contract",
            verified_at=now,
            model="sample-001",
            max_context_tokens=context_limit,
            request_contract=CONTEXT_REQUEST_CONTRACTS[kind][1 if output_schema else 0],
            includes_input_and_output=True,
            includes_reasoning_output=True,
        )
        if context_derived
        else None,
        capabilities=ModelCapabilities(
            max_context_tokens=context_limit,
            max_input_tokens=None if context_derived else 256,
            max_output_tokens=output_limit,
            modalities=("text",),
            structured_output=True,
            reasoning=kind == "openai",
            reasoning_configuration=(
                ("none",) if context_derived and kind == "openai" else None
            ),
            cache_write_billing="none",
        ),
    )
    host.providers.register_model(model)
    binding = ProviderIdentity(
        provider=kind,
        connection=active,
        credential=credential,
        model=model.ref,
        pricing=pricing.ref,
    )
    config = CompositionConfig(
        composition_id="standard",
        stages=(StageSpec(stage_id="execute", kind="execute"),),
    )
    profile = ModelProfile.model_validate(
        {
            **access.model_dump(),
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "max_context_tokens": context_limit,
                "tool_calling": False,
                "reasoning": False,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "2",
                "output_per_million": "4",
                "cached_input_per_million": "1",
                "cache_write_per_million": "2",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )
    digest = configuration_digest(config, profile)
    definition = StrategyDefinition(
        project_id=project,
        project_version=1,
        adapter_id=ADAPTER_ID,
        provider=ProviderStrategy(
            identity=binding,
            system_prompt="Answer as JSON.",
            max_output_tokens=output_limit,
            reasoning_effort="none" if context_derived and kind == "openai" else None,
            output_schema=output_schema,
        ),
        registration=RegisteredConfiguration(
            config=config,
            option=StrategyOption(
                strategy_id=ref.strategy_id,
                version=ref.version,
                kind="standard",
                configuration_sha256=digest,
                task_families=frozenset({"answer"}),
                profile=profile,
                estimated_cost_usd=Decimal("0"),
                estimated_latency_ms=0,
            ),
        ),
    )
    host.gateway.validate_strategy_registration(definition)
    host.registry.register_strategy(definition)
    for alternative in additional_strategies:
        host.gateway.validate_strategy_registration(alternative)
        host.registry.register_strategy(alternative)
    grant = RuntimeAuthorization(
        authorization_id="authorize-" + kind,
        project_id=project,
        project_version=1,
        bindings=(
            RuntimeBinding(
                task_id=scope.task_id,
                task_version=1,
                model=access,
                provider=binding,
                strategy_id=ref.strategy_id,
                strategy_version=ref.version,
                configuration_sha256=digest,
            ),
        ),
        expires_at=now + timedelta(minutes=10),
        max_requests=5,
        max_model_calls=5,
        max_tool_calls=0,
        max_cost_usd=budget,
    )
    host.gateway.validate_authorization_registration(grant)
    if register_runtime_grant:
        host.ledger.register_authorization(grant)
    return RuntimeRequest(
        scope=scope,
        request_id="wire-fixture",
        input={"text": "Fictional content"},
        deadline=now + timedelta(minutes=5),
    ), grant


def fixture_reply(kind: ProviderKind) -> dict[str, Any]:
    answer = '{"answer":"fixture"}'
    if kind == "openai":
        return {
            "id": "reply-id",
            "model": "sample-001",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": answer}],
                }
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 5,
                "total_tokens": 25,
                "input_tokens_details": {"cached_tokens": 2},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        }
    if kind == "anthropic":
        return {
            "id": "reply-id",
            "model": "sample-001",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": answer}],
            "usage": {
                "input_tokens": 18,
                "output_tokens": 5,
                "cache_read_input_tokens": 2,
                "cache_creation_input_tokens": 0,
            },
        }
    if kind == "gemini":
        return {
            "responseId": "reply-id",
            "modelVersion": "sample-001",
            "candidates": [
                {"content": {"parts": [{"text": answer}]}, "finishReason": "STOP"}
            ],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 5,
                "cachedContentTokenCount": 2,
                "totalTokenCount": 25,
            },
        }
    return {
        "id": "reply-id",
        "model": "sample-001",
        "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "total_tokens": 25,
            "prompt_tokens_details": {"cached_tokens": 2},
        },
    }


def study_suite() -> DevelopmentSuite:
    return DevelopmentSuite.model_validate(
        {
            "ref": {"identity": "synthetic-suite", "revision": 1},
            "scope": {
                "project_id": "fixture-openai",
                "project_version": 1,
                "task_id": "answer",
                "task_version": 1,
            },
            "cases": [
                {
                    "case_id": "fictional-case",
                    "text": "Synthetic prompt",
                    "expected_answer": "fixture",
                }
            ],
        }
    )


def configure_study(
    host: RuntimeHost,
    suite: DevelopmentSuite,
    *,
    register_runtime_grant: bool = True,
    output_schema: ObjectSchema | None = None,
) -> RuntimeAuthorization:
    configure_provider(
        host,
        "gemini",
        additional_projects=("fixture-openai",),
        output_schema=output_schema,
        connection_request_limit=5,
    )
    source = host.registry.get_strategy(
        "fixture-gemini", 1, StrategyRef(strategy_id="standard", version="v1")
    )
    assert source is not None
    alternative = StrategyDefinition.model_validate(
        {
            **source.model_dump(mode="json"),
            "project_id": "fixture-openai",
            "registration": {
                **source.registration.model_dump(mode="json"),
                "option": {
                    **source.registration.option.model_dump(mode="json"),
                    "strategy_id": "gemini-candidate",
                },
            },
        }
    )
    return configure_provider(
        host,
        "openai",
        suite=suite,
        output_schema=output_schema,
        additional_strategies=(alternative,),
        connection_request_limit=5,
        register_runtime_grant=register_runtime_grant,
    )[1]


# Fictional stand-ins for the dashboard's verified presets, so the shipped
# provider-fixture profile can follow the same guided journey. Replies echo the
# requested model and answer the marker only when the instructions name it.
PRESET_FIXTURE_MODELS: dict[str, tuple[str, ...]] = {
    "mistral": ("ministral-3b-2512",),
    "openai": ("gpt-5.4-nano-2026-03-17",),
}
FIXTURE_KEY_PREFIX = "fake-"


def preset_reply(provider: ProviderKind, fields: dict[str, Any]) -> dict[str, Any]:
    """Deterministic fictional reply for a preset model request."""
    import json

    if provider == "openai":
        system = str(fields.get("instructions", ""))
        user = str(fields["input"])
        schema = fields["text"]["format"]["schema"]
    else:
        system = str(fields["messages"][0]["content"])
        user = str(fields["messages"][1]["content"])
        schema = fields["response_format"]["json_schema"]["schema"]
    if "operation" in schema.get("properties", {}):
        output: dict[str, Any] = default_proposals(json.loads(user))
    else:
        marker = FIXTURE_ANSWER_MARKER in system.casefold()
        output = {"answer": FIXTURE_ANSWER_MARKER if marker else "unknown"}
    prompt = 20 + len(system) // 4
    if provider == "openai":
        reply = fixture_reply("openai")
        reply["model"] = fields["model"]
        reply["output"][0]["content"][0]["text"] = json.dumps(output)
        reply["usage"] = {
            "input_tokens": prompt,
            "output_tokens": 5,
            "total_tokens": prompt + 5,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        return reply
    return {
        "id": "fixture-reply",
        "model": fields["model"],
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(output)}}
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": 5,
            "total_tokens": prompt + 5,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    }


def fixture_transport(
    provider: ProviderKind,
    method: HttpMethod,
    route: str,
    body: bytes | None,
    key: str,
    timeout: float,
    *,
    slow_discovery: bool = False,
    slow_study: bool = False,
) -> dict[str, Any]:
    """Fictional provider: keys must start with ``fake-``; nothing leaves the host."""
    import json
    from time import sleep

    if not key.startswith(FIXTURE_KEY_PREFIX) or timeout <= 0:
        raise ProviderError("provider-authentication-failed", status=401)
    if method == "GET":
        if slow_discovery:
            sleep(1.2)
        assert body is None and route in {"/v1/models", "/v1beta/models"}
        if provider == "gemini":
            return {"models": [{"name": "models/sample-001"}]}
        models = ("sample-001", *PRESET_FIXTURE_MODELS.get(provider, ()))
        return {"data": [{"id": model} for model in models]}
    if slow_study:
        sleep(2)
    assert method == "POST" and body is not None and b"expected_answer" not in body
    if key == OPTIMIZATION_FIXTURE_KEY:
        return optimization_reply(body)
    fields = json.loads(body)
    if fields.get("model") in PRESET_FIXTURE_MODELS.get(provider, ()):
        return preset_reply(provider, fields)
    return fixture_reply(provider)


def make_provider_fixture(
    path: Path,
    vault: CredentialVault,
    *,
    slow_discovery: bool = False,
    slow_study: bool = False,
) -> RuntimeHost:
    """Build the provider fixture without an external transport."""
    from functools import partial

    transport = partial(
        fixture_transport, slow_discovery=slow_discovery, slow_study=slow_study
    )
    return make_host(
        path,
        vault=vault,
        discovery_transport=transport,
        inference_transport=transport,
        suites=(study_suite(), optimization_suite()),
        allow_research=True,
        fixture=True,
    )


def seed_provider_fixture(host: RuntimeHost) -> None:
    if not host.registry.list_projects():
        configure_study(host, study_suite())
        configure_provider(host, "anthropic")
        configure_provider(host, "mistral")
        configure_optimization(host)
        seed_optimization_assets(host)


def seed_optimization_assets(host: RuntimeHost) -> None:
    """Publish a fictional independent held-out dataset and exact evaluator."""
    from agent_optimizer_lab.service.research_assets import (
        DatasetDefinition,
        EvaluatorDefinition,
        ResearchAssets,
    )

    assets = ResearchAssets(host.registry.path)
    dataset = DatasetDefinition.model_validate(
        {
            "title": "Fictional held-out questions",
            "cases": [
                {
                    "case_id": f"held-out-{number}",
                    "split": "evaluation",
                    "input": f"Fictional held-out question {number}",
                    "expected": {"answer": FIXTURE_ANSWER_MARKER},
                }
                for number in (1, 2)
            ],
        }
    )
    edit = assets.save(OPTIMIZATION_PROJECT, "datasets", "held-out", 0, dataset)
    assets.publish(OPTIMIZATION_PROJECT, "datasets", "held-out", edit.edit)
    evaluator = EvaluatorDefinition(title="Exact answer", method="exact-match")
    edit = assets.save(OPTIMIZATION_PROJECT, "evaluators", "exact", 0, evaluator)
    assets.publish(OPTIMIZATION_PROJECT, "evaluators", "exact", edit.edit)


OPTIMIZATION_PROJECT = "fixture-optimization"
OPTIMIZATION_SCOPE = DeploymentScope(
    project_id=OPTIMIZATION_PROJECT, project_version=1, task_id="answer", task_version=1
)
GENERATION_SCOPE = DeploymentScope(
    project_id=OPTIMIZATION_PROJECT,
    project_version=1,
    task_id="candidate-generation",
    task_version=1,
)
FIXTURE_ANSWER_MARKER = "fixture"
OPTIMIZATION_FIXTURE_KEY = "fake-key-optimization-fixture"


def optimization_suite() -> DevelopmentSuite:
    """Three fictional development cases whose expected answer is a marker."""
    return DevelopmentSuite.model_validate(
        {
            "ref": {"identity": "synthetic-optimization-suite", "revision": 1},
            "scope": OPTIMIZATION_SCOPE.model_dump(mode="json"),
            "cases": [
                {
                    "case_id": f"dev-{number}",
                    "text": f"Fictional development question {number}",
                    "expected_answer": FIXTURE_ANSWER_MARKER,
                }
                for number in (1, 2, 3)
            ],
        }
    )


def configure_optimization(
    host: RuntimeHost,
    suite: DevelopmentSuite | None = None,
    *,
    project_cost: Decimal = Decimal("5"),
    connection_cost: Decimal = Decimal("5"),
    reasoning: bool = False,
    request_limit: int = 500,
) -> None:
    """Register an offline project with an evaluated task and a generation task.

    The baseline, one registered alternative and the generator use one
    fictional OpenAI-shaped connection. Rates are fictional.
    """
    from agent_optimizer_lab.service.provider_optimization import PROPOSAL_SCHEMA

    suite = suite or optimization_suite()
    now = datetime.now(UTC)
    project = OPTIMIZATION_PROJECT
    kind: ProviderKind = "openai"
    access = ModelAccess(provider_id=kind, model_id="sample-001")
    baseline = StrategyRef(strategy_id="standard", version="v1")
    alternative = StrategyRef(strategy_id="concise", version="v1")
    generator = StrategyRef(strategy_id="generator", version="v1")
    host.registry.register_project(
        ProjectDefinition(
            project_id=project,
            version=1,
            allowed_models=(access,),
            allowed_strategies=(baseline, alternative, generator),
            baseline=baseline,
            adapter_ids=(ADAPTER_ID,),
            task_families=("answer", "candidate-generation"),
            limits=ProjectLimits(
                max_requests=request_limit,
                max_model_calls=request_limit,
                max_cost_usd=project_cost,
            ),
        )
    )
    host.registry.register_task(
        TaskDefinition(
            scope=OPTIMIZATION_SCOPE,
            input_contract_id=INPUT_CONTRACT,
            output_contract_id=OUTPUT_CONTRACT,
            decision=DecisionTask(
                task_family="answer",
                scope=project,
                dataset_id=suite.ref.identity,
                dataset_sha256=suite.digest,
                evaluator_sha256=suite.evaluator_digest,
            ),
        )
    )
    host.registry.register_task(
        TaskDefinition(
            scope=GENERATION_SCOPE,
            input_contract_id=INPUT_CONTRACT,
            output_contract_id=OBJECT_OUTPUT_CONTRACT,
            decision=DecisionTask(
                task_family="candidate-generation",
                scope=project,
                dataset_id="candidate-generation-protocol",
                dataset_sha256="0" * 64,
                evaluator_sha256="0" * 64,
            ),
        )
    )
    credential = RecordRef(identity=project + "-key", revision=1)
    connection = ConnectionDefinition(
        ref=RecordRef(identity=project, revision=1),
        display_name="Fictional optimization fixture",
        provider=kind,
        credential=credential,
        projects=(project,),
        allowed_models=("sample-001",),
        limits=ProviderLimits(
            max_requests=request_limit,
            max_cost_usd=connection_cost,
            max_input_tokens=8192,
            max_output_tokens=512,
        ),
    )
    host.providers.register_connection(connection)
    host.providers.put_credential(
        CredentialIdentity(project, kind, credential), OPTIMIZATION_FIXTURE_KEY
    )
    active = RecordRef(identity=project, revision=2)
    host.providers.register_connection(
        connection.model_copy(update={"ref": active, "enabled": True})
    )
    source = VerifiedSource(source_url="https://example.invalid/rates", verified_at=now)
    pricing = PricingProfile(
        **source.model_dump(),
        ref=RecordRef(identity=project + "-rate", revision=1),
        connection_id=project,
        provider=kind,
        requested_model="sample-001",
        expires_at=now + timedelta(days=1),
        reasoning_billing="included-in-output",
        tiers=(
            PriceTier(
                up_to_input_tokens=None,
                input=Decimal("2"),
                output=Decimal("4"),
                cached_read=Decimal("1"),
            ),
        ),
        assumptions="Fictional rates for an offline fixture",
    )
    host.providers.register_price(pricing)
    model = ProviderModel(
        ref=RecordRef(identity=project + "-model", revision=1),
        connection_id=project,
        provider=kind,
        requested_model="sample-001",
        returned_models=("sample-001",),
        identity_type="snapshot",
        enabled=True,
        pricing=pricing.ref,
        verification=source,
        capabilities=ModelCapabilities(
            max_context_tokens=16384,
            max_input_tokens=8192,
            max_output_tokens=512,
            modalities=("text",),
            structured_output=True,
            reasoning=reasoning,
            reasoning_configuration=("low", "medium") if reasoning else None,
            cache_write_billing="none",
        ),
    )
    host.providers.register_model(model)
    binding = ProviderIdentity(
        provider=kind,
        connection=active,
        credential=credential,
        model=model.ref,
        pricing=pricing.ref,
    )
    config = CompositionConfig(
        composition_id="standard",
        stages=(StageSpec(stage_id="execute", kind="execute"),),
    )
    profile = ModelProfile.model_validate(
        {
            **access.model_dump(),
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "max_context_tokens": 16384,
                "tool_calling": False,
                "reasoning": False,
                "modalities": ["text"],
            },
            "pricing": {
                "input_per_million": "2",
                "output_per_million": "4",
                "cached_input_per_million": "1",
                "cache_write_per_million": "2",
                "price_origin": "offline-fixture",
            },
            "availability": {"eligible": True},
        }
    )
    digest = configuration_digest(config, profile)
    for ref, prompt, limit, family, schema in (
        (baseline, "Answer as JSON.", 64, "answer", None),
        (alternative, "Answer briefly as JSON.", 32, "answer", None),
        (
            generator,
            "Propose one bounded configuration change for the stated objective.",
            512,
            "candidate-generation",
            PROPOSAL_SCHEMA,
        ),
    ):
        definition = StrategyDefinition(
            project_id=project,
            project_version=1,
            adapter_id=ADAPTER_ID,
            provider=ProviderStrategy(
                identity=binding,
                system_prompt=prompt,
                max_output_tokens=limit,
                output_schema=schema,
            ),
            registration=RegisteredConfiguration(
                config=config,
                option=StrategyOption(
                    strategy_id=ref.strategy_id,
                    version=ref.version,
                    kind="standard",
                    configuration_sha256=digest,
                    task_families=frozenset({family}),
                    profile=profile,
                    estimated_cost_usd=Decimal("0"),
                    estimated_latency_ms=0,
                ),
            ),
        )
        host.gateway.validate_strategy_registration(definition)
        host.registry.register_strategy(definition)


def default_proposals(document: dict[str, Any]) -> dict[str, Any]:
    """Deterministic fictional generator: improve, then send one invalid change."""
    count = len(document.get("development_evidence", ()))
    blank: dict[str, Any] = {
        "system_prompt": "",
        "max_output_tokens": 0,
        "reasoning_effort": "unchanged",
        "strategy": "",
    }
    if count <= 1:
        return {
            **blank,
            "operation": "revise-instructions",
            "system_prompt": "Answer as JSON with the word fixture.",
            "rationale": "State the expected answer format explicitly.",
        }
    if count == 2:
        return {
            **blank,
            "operation": "adjust-output-limit",
            "system_prompt": "Unrequested change.",
            "max_output_tokens": 16,
            "rationale": "Mixes two operations and must be rejected.",
        }
    if count == 3:
        return {
            **blank,
            "operation": "compress-prompt",
            "system_prompt": "Reply fixture as JSON.",
            "rationale": "A shorter instruction reduces input tokens.",
        }
    return {
        **blank,
        "operation": "adjust-output-limit",
        "max_output_tokens": 16,
        "rationale": "A smaller output bound reduces the reservation.",
    }


def optimization_reply(
    body: bytes,
    proposals: Any = default_proposals,
) -> dict[str, Any]:
    """Answer an OpenAI-shaped request with deterministic fictional content.

    Evaluated prompts that mention the marker answer it. Usage grows with the
    instruction length, so shorter prompts measurably use fewer tokens.
    """
    import json

    fields = json.loads(body)
    schema = fields["text"]["format"]["schema"]
    instructions = str(fields.get("instructions", ""))
    if "operation" in schema["properties"]:
        output: dict[str, Any] = proposals(json.loads(fields["input"]))
    else:
        marker = FIXTURE_ANSWER_MARKER in instructions.casefold()
        output = {"answer": FIXTURE_ANSWER_MARKER if marker else "unknown"}
    reply = fixture_reply("openai")
    reply["output"][0]["content"][0]["text"] = json.dumps(output)
    input_tokens = 20 + len(instructions) // 4
    reply["usage"] = {
        "input_tokens": input_tokens,
        "output_tokens": 5,
        "total_tokens": input_tokens + 5,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    return reply

from decimal import Decimal

import pytest
from pydantic import ValidationError

from agent_optimizer_lab.composition.contract import CompositionConfig, StageSpec
from agent_optimizer_lab.decision import StrategyOption, configuration_digest
from agent_optimizer_lab.optimization.candidates import (
    Candidate,
    CandidateProposal,
    CandidateRejected,
    ConfigurationRegistry,
    GenerationContext,
    RegisteredConfiguration,
    RegisteredVariantGenerator,
    VariantFamily,
)
from agent_optimizer_lab.research.simulator import Parameter
from agent_optimizer_lab.routing.contract import ModelProfile, TaskRequirements


def _registration(
    key: str,
    *,
    variant: VariantFamily = "prompt",
    parameters: tuple[Parameter, ...] = (),
    stages: tuple[StageSpec, ...] | None = None,
) -> RegisteredConfiguration:
    profile = ModelProfile.model_validate(
        {
            "provider_id": "offline-fixture",
            "model_id": "local-fixture",
            "capabilities": {
                "text_input": True,
                "text_output": True,
                "structured_output": True,
                "tool_calling": False,
                "reasoning": False,
                "max_context_tokens": 256,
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
    config = CompositionConfig(
        composition_id=key,
        stages=stages
        if stages is not None
        else (StageSpec(stage_id=key, kind="execute"),),
    )
    return RegisteredConfiguration(
        option=StrategyOption(
            strategy_id=key,
            version="v1",
            kind="standard" if variant == "baseline" else "composition",
            configuration_sha256=configuration_digest(config, profile),
            task_families=frozenset({"fixture"}),
            profile=profile,
            estimated_cost_usd=Decimal("0.001"),
            estimated_latency_ms=2,
        ),
        config=config,
        variant=variant,
        parameters=parameters,
    )


def _context(**overrides: object) -> GenerationContext:
    return GenerationContext.model_validate(
        {
            "task_family": "fixture",
            "parent_strategy_id": "baseline",
            "evaluator_sha256": "a" * 64,
        }
        | overrides
    )


def _proposal(key: str) -> CandidateProposal:
    return CandidateProposal(
        strategy_id=key, generator_id="test", hypothesis="A fixture hypothesis"
    )


def test_candidate_identity_ignores_inert_aliases_and_preserves_provenance() -> None:
    stages = (
        StageSpec(kind="prompt", stage_id="registered-compact-prompt"),
        StageSpec(kind="execute", stage_id="fixture-execute"),
    )
    parameters = (
        Parameter(key="length", value=30),
        Parameter(key="strict", value=True),
    )
    baseline = _registration("baseline", variant="baseline")
    first = _registration("compact", stages=stages, parameters=parameters)
    alias = _registration("compact-alias", stages=stages, parameters=parameters[::-1])
    registry = ConfigurationRegistry((alias, first, baseline))
    context = _context(
        evidence_refs=(("experiment", 1),), diagnosis_categories=("token-cost",)
    )
    candidate = registry.create_candidate(_proposal("compact"), context)
    aliased = registry.create_candidate(_proposal("compact-alias"), context)
    assert candidate.candidate_id == aliased.candidate_id
    assert candidate.configuration_sha256 != aliased.configuration_sha256
    assert candidate.evidence_refs == (("experiment", 1),)
    assert candidate.diagnosis_categories == ("token-cost",)
    assert candidate.reservation_usd == Decimal("0.001")
    assert candidate.complexity == 4
    assert Candidate.model_validate_json(candidate.model_dump_json()) == candidate
    assert registry.get("compact") == first
    assert registry.configurations == (baseline, first, alias)
    with pytest.raises(CandidateRejected) as exc:
        registry.create_candidate(
            _proposal("compact-alias"), context, seen=(candidate,)
        )
    assert exc.value.reason == "duplicate-configuration"
    with pytest.raises(CandidateRejected) as exc:
        registry.create_candidate(_proposal("baseline"), context)
    assert exc.value.reason == "duplicate-configuration"
    with pytest.raises(ValidationError, match="candidate identity"):
        Candidate.model_validate(
            candidate.model_copy(update={"candidate_id": "e" * 64})
        )


def test_registry_rejects_invalid_configurations_and_limit_aliases() -> None:
    baseline = _registration("baseline", variant="baseline")
    with pytest.raises(ValidationError, match="prebound model"):
        _registration("router", stages=(StageSpec(kind="model", stage_id="router"),))
    with pytest.raises(ValidationError, match="execution or deterministic resolution"):
        _registration("empty", stages=())
    with pytest.raises(ValidationError, match="unique names"):
        _registration("compact", parameters=(Parameter(key="a", value=1),) * 2)
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        ConfigurationRegistry((baseline.model_copy(update={"max_model_calls": 2}),))
    with pytest.raises(ValidationError, match="configuration digest"):
        ConfigurationRegistry(
            (
                baseline.model_copy(
                    update={
                        "option": baseline.option.model_copy(
                            update={"configuration_sha256": "e" * 64}
                        )
                    }
                ),
            )
        )
    with pytest.raises(ValueError, match="strategy IDs must be unique"):
        ConfigurationRegistry((baseline, baseline))
    different = baseline.model_copy(
        update={"option": baseline.option.model_copy(update={"strategy_id": "other"})}
    )
    with pytest.raises(ValueError, match="one execution digest"):
        ConfigurationRegistry(
            (
                baseline,
                different.model_copy(
                    update={"parameters": (Parameter(key="mode", value="compact"),)}
                ),
            )
        )
    with pytest.raises(ValueError, match="identical limits"):
        ConfigurationRegistry(
            (baseline, different.model_copy(update={"max_tool_calls": 1}))
        )


def test_registry_enforces_task_scope_and_rejects_cyclic_or_unknown_ancestry() -> None:
    registry = ConfigurationRegistry(
        tuple(
            _registration(key, variant="baseline" if key == "baseline" else "prompt")
            for key in ("baseline", "first", "second", "third")
        )
    )
    context = _context()
    baseline = registry.create_baseline(context)
    assert baseline.strategy_id == baseline.parent_strategy_id == "baseline"
    assert baseline.parent_candidate_id is None
    assert baseline.generator_id == "host-baseline-v1"
    with pytest.raises(CandidateRejected) as exc:
        registry.create_candidate(_proposal("missing"), context)
    assert exc.value.reason == "unknown-configuration"
    malformed = _proposal("first").model_copy(update={"hypothesis": []})
    with pytest.raises(CandidateRejected) as exc:
        registry.create_candidate(malformed, context)
    assert exc.value.reason == "invalid-proposal"
    with pytest.raises(ValidationError):
        CandidateProposal.model_validate(
            {
                "strategy_id": "first",
                "generator_id": "test",
                "hypothesis": "synthetic",
                "shell": "arbitrary",
            }
        )
    with pytest.raises(CandidateRejected) as exc:
        registry.create_candidate(
            _proposal("first"),
            _context(requirements=TaskRequirements(tool_calling=True)),
        )
    assert exc.value.reason == "inapplicable-configuration"
    with pytest.raises(CandidateRejected) as exc:
        registry.create_candidate(
            _proposal("first"), _context(parent_candidate_id="b" * 64)
        )
    assert exc.value.reason == "invalid-lineage"
    first = registry.create_candidate(_proposal("first"), context)
    second = registry.create_candidate(
        _proposal("second"),
        _context(parent_candidate_id=first.candidate_id, parent_strategy_id="first"),
        seen=(first,),
    )
    assert second.parent_candidate_id == first.candidate_id
    first_with_cycle = first.model_copy(
        update={
            "parent_candidate_id": second.candidate_id,
            "parent_strategy_id": "second",
        }
    )
    with pytest.raises(CandidateRejected) as exc:
        registry.create_candidate(
            _proposal("third"),
            _context(
                parent_candidate_id=second.candidate_id, parent_strategy_id="second"
            ),
            seen=(first_with_cycle, second),
        )
    assert exc.value.reason == "invalid-lineage"


def test_generator_supports_registered_families_and_prioritizes_diagnosis() -> None:
    variants: tuple[VariantFamily, ...] = (
        "prompt",
        "context",
        "deterministic-fallback",
        "model-selection",
        "tool",
        "skill",
        "composition",
    )
    registry = ConfigurationRegistry(
        (_registration("baseline", variant="baseline"),)
        + tuple(_registration(variant, variant=variant) for variant in variants)
    )
    generator = RegisteredVariantGenerator(
        registry, diagnosis_variants={"tool-use": ("tool",)}
    )
    assert tuple(
        proposal.strategy_id for proposal in generator.generate(_context(), limit=7)
    ) == tuple(sorted(variants))
    context = _context(
        diagnosis_categories=("tool-use",), seen_strategy_ids=("composition",)
    )
    proposals = generator.generate(context, limit=2)
    assert tuple(proposal.strategy_id for proposal in proposals) == ("tool", "context")
    assert generator.generate(context, limit=0) == ()
    assert (
        RegisteredVariantGenerator(registry, variants=("skill",))
        .generate(context, limit=8)[0]
        .strategy_id
        == "skill"
    )
    with pytest.raises(ValueError, match="non-negative integer"):
        generator.generate(context, limit=-1)

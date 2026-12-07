"""Declarative optimization candidates and their host-registered configurations."""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agent_optimizer_lab.composition.contract import CompositionConfig
from agent_optimizer_lab.contracts import CostUsd, Count, RequiredText
from agent_optimizer_lab.control import Digest, input_digest
from agent_optimizer_lab.decision import StrategyOption, configuration_digest
from agent_optimizer_lab.research import PublicId
from agent_optimizer_lab.research.simulator import Parameter
from agent_optimizer_lab.routing.contract import TaskRequirements
from agent_optimizer_lab.routing.registry import profile_meets

_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

type VariantFamily = Literal[
    "baseline",
    "prompt",
    "context",
    "deterministic-fallback",
    "model-selection",
    "tool",
    "skill",
    "composition",
]
type EvidenceReference = tuple[RequiredText, Annotated[Count, Field(gt=0)]]
type RejectionReason = Literal[
    "invalid-proposal",
    "unknown-configuration",
    "invalid-lineage",
    "inapplicable-configuration",
    "duplicate-configuration",
]
_DEFAULT_VARIANTS: tuple[VariantFamily, ...] = (
    "prompt",
    "context",
    "deterministic-fallback",
    "model-selection",
    "tool",
    "skill",
    "composition",
)


class RegisteredConfiguration(BaseModel):
    """A host-selected composition, prebound model profile, and per-case limits."""

    model_config = _CONFIG

    option: StrategyOption
    config: CompositionConfig
    max_model_calls: Annotated[Count, Field(le=1)] = 1
    max_tool_calls: Count = 0
    variant: VariantFamily = "baseline"
    parameters: tuple[Parameter, ...] = ()
    requirements: TaskRequirements = Field(default_factory=TaskRequirements)

    @model_validator(mode="after")
    def _valid_configuration(self) -> Self:
        if self.option.configuration_sha256 != configuration_digest(
            self.config, self.option.profile
        ):
            raise ValueError(
                "configuration digest differs from the registered strategy"
            )
        kinds = {stage.kind for stage in self.config.stages}
        if "model" in kinds:
            raise ValueError("optimization requires a prebound model profile")
        if not kinds.intersection({"execute", "resolve"}):
            raise ValueError(
                "optimization requires execution or deterministic resolution"
            )
        if len({parameter.key for parameter in self.parameters}) != len(
            self.parameters
        ):
            raise ValueError("configuration parameters must have unique names")
        if not profile_meets(self.option.profile, self.requirements):
            raise ValueError(
                "registered model does not meet configuration requirements"
            )
        return self

    @property
    def effective_sha256(self) -> str:
        """Fingerprint behavior independently of metadata and display IDs."""
        return input_digest(
            {
                "stages": [
                    stage.model_dump(mode="json") for stage in self.config.stages
                ],
                "provider_id": self.option.profile.provider_id,
                "model_id": self.option.profile.model_id,
                "parameters": {
                    parameter.key: parameter.value for parameter in self.parameters
                },
            }
        )


class GenerationContext(BaseModel):
    """Safe context. Evidence references contain identities without stored payloads."""

    model_config = _CONFIG

    task_family: RequiredText
    parent_strategy_id: RequiredText
    evaluator_sha256: Digest
    parent_candidate_id: Digest | None = None
    requirements: TaskRequirements = Field(default_factory=TaskRequirements)
    diagnosis_categories: tuple[RequiredText, ...] = ()
    evidence_refs: tuple[EvidenceReference, ...] = ()
    seen_strategy_ids: tuple[PublicId, ...] = ()


class CandidateProposal(BaseModel):
    """A generator may choose a registration and attach descriptive metadata."""

    model_config = _CONFIG

    strategy_id: PublicId
    generator_id: PublicId
    hypothesis: RequiredText
    predicted_benefits: tuple[RequiredText, ...] = ()
    risks: tuple[RequiredText, ...] = ()


class Candidate(BaseModel):
    """A validated proposal identified by its task and effective configuration."""

    model_config = _CONFIG

    schema_version: Literal[1] = 1
    candidate_id: Digest
    task_family: RequiredText
    parent_strategy_id: RequiredText
    parent_candidate_id: Digest | None = None
    registration: RegisteredConfiguration
    evaluator_sha256: Digest
    requirements: TaskRequirements = Field(default_factory=TaskRequirements)
    generator_id: RequiredText
    hypothesis: RequiredText
    predicted_benefits: tuple[RequiredText, ...] = ()
    risks: tuple[RequiredText, ...] = ()
    diagnosis_categories: tuple[RequiredText, ...] = ()
    evidence_refs: tuple[EvidenceReference, ...] = ()

    @model_validator(mode="after")
    def _valid_identity(self) -> Self:
        if self.candidate_id != self._identity(self.task_family, self.registration):
            raise ValueError(
                "candidate identity differs from its effective configuration"
            )
        if self.parent_candidate_id == self.candidate_id:
            raise ValueError("candidate cannot be its own parent")
        if self.task_family not in self.registration.option.task_families or not (
            profile_meets(self.registration.option.profile, self.requirements)
        ):
            raise ValueError("candidate configuration is incompatible with its task")
        return self

    @staticmethod
    def _identity(task_family: str, registration: RegisteredConfiguration) -> str:
        return input_digest(
            {
                "schema_version": 1,
                "task_family": task_family,
                "configuration_sha256": registration.effective_sha256,
            }
        )

    @property
    def strategy_id(self) -> str:
        return self.registration.option.strategy_id

    @property
    def configuration_sha256(self) -> str:
        return self.registration.option.configuration_sha256

    @property
    def reservation_usd(self) -> CostUsd:
        return self.registration.option.estimated_cost_usd

    @property
    def complexity(self) -> int:
        return len(self.registration.config.stages) + len(self.registration.parameters)


class CandidateRejected(ValueError):
    """A rejected proposal with an auditable reason code."""

    def __init__(self, reason: RejectionReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class ConfigurationRegistry:
    """A fixed set of choices. The registry holds no execution authority."""

    configurations: tuple[RegisteredConfiguration, ...]
    _by_id: Mapping[str, RegisteredConfiguration] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        configurations = tuple(
            sorted(
                (
                    RegisteredConfiguration.model_validate(row)
                    for row in self.configurations
                ),
                key=lambda row: row.option.strategy_id,
            )
        )
        by_id = {row.option.strategy_id: row for row in configurations}
        if len(by_id) != len(configurations):
            raise ValueError("registered strategy IDs must be unique")
        bound: dict[str, str] = {}
        reservations: dict[str, tuple[CostUsd, int, int]] = {}
        for row in configurations:
            effective = row.effective_sha256
            previous = bound.setdefault(row.option.configuration_sha256, effective)
            if effective != previous:
                raise ValueError("one execution digest binds different configurations")
            reservation = (
                row.option.estimated_cost_usd,
                row.max_model_calls,
                row.max_tool_calls,
            )
            if reservations.setdefault(effective, reservation) != reservation:
                raise ValueError("equivalent configurations require identical limits")
        object.__setattr__(self, "configurations", configurations)
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))

    def get(self, strategy_id: str) -> RegisteredConfiguration:
        return self._by_id[strategy_id]

    def create_baseline(self, context: GenerationContext) -> Candidate:
        """Identify the registered baseline for comparison."""
        context = GenerationContext.model_validate(context)
        registration = self._by_id.get(context.parent_strategy_id)
        if context.parent_candidate_id is not None:
            raise CandidateRejected(
                "invalid-lineage", "baseline cannot descend from a candidate"
            )
        if registration is None or registration.variant != "baseline":
            raise CandidateRejected("unknown-configuration", "baseline is unregistered")
        self._validate_applicability(registration, context)
        return Candidate(
            candidate_id=Candidate._identity(context.task_family, registration),
            task_family=context.task_family,
            parent_strategy_id=context.parent_strategy_id,
            registration=registration,
            evaluator_sha256=context.evaluator_sha256,
            requirements=context.requirements,
            generator_id="host-baseline-v1",
            hypothesis="Measure the registered baseline for comparison.",
        )

    def create_candidate(
        self,
        proposal: CandidateProposal,
        context: GenerationContext,
        *,
        seen: Collection[Candidate] = (),
    ) -> Candidate:
        """Validate the registration, task, lineage and configuration uniqueness."""
        context = GenerationContext.model_validate(context)
        try:
            proposal = CandidateProposal.model_validate(proposal)
        except ValidationError as exc:
            raise CandidateRejected(
                "invalid-proposal", "malformed candidate proposal"
            ) from exc
        registration = self._by_id.get(proposal.strategy_id)
        parent = self._by_id.get(context.parent_strategy_id)
        if registration is None:
            raise CandidateRejected("unknown-configuration", "strategy is unregistered")
        if parent is None or context.task_family not in parent.option.task_families:
            raise CandidateRejected(
                "invalid-lineage", "parent strategy is inapplicable"
            )
        self._validate_applicability(registration, context)
        previous = {candidate.candidate_id: candidate for candidate in seen}
        if len(previous) != len(seen):
            raise CandidateRejected(
                "invalid-lineage", "prior candidate identities are duplicated"
            )
        self._validate_lineage(context, previous)
        candidate_id = Candidate._identity(context.task_family, registration)
        if (
            candidate_id in previous
            or registration.effective_sha256 == parent.effective_sha256
        ):
            raise CandidateRejected(
                "duplicate-configuration", "configuration was already considered"
            )
        return Candidate(
            candidate_id=candidate_id,
            task_family=context.task_family,
            parent_strategy_id=context.parent_strategy_id,
            parent_candidate_id=context.parent_candidate_id,
            registration=registration,
            evaluator_sha256=context.evaluator_sha256,
            requirements=context.requirements,
            generator_id=proposal.generator_id,
            hypothesis=proposal.hypothesis,
            predicted_benefits=proposal.predicted_benefits,
            risks=proposal.risks,
            diagnosis_categories=context.diagnosis_categories,
            evidence_refs=context.evidence_refs,
        )

    @staticmethod
    def _validate_applicability(
        registration: RegisteredConfiguration, context: GenerationContext
    ) -> None:
        if (
            context.task_family not in registration.option.task_families
            or not profile_meets(registration.option.profile, context.requirements)
        ):
            raise CandidateRejected(
                "inapplicable-configuration",
                "configured strategy does not meet task requirements",
            )

    def _validate_lineage(
        self, context: GenerationContext, previous: Mapping[str, Candidate]
    ) -> None:
        visited: set[str] = set()
        parent_id = context.parent_candidate_id
        strategy_id = context.parent_strategy_id
        while parent_id is not None:
            ancestor = previous.get(parent_id)
            if (
                parent_id in visited
                or ancestor is None
                or ancestor.strategy_id != strategy_id
                or ancestor.registration != self._by_id.get(strategy_id)
                or ancestor.task_family != context.task_family
                or ancestor.evaluator_sha256 != context.evaluator_sha256
            ):
                raise CandidateRejected(
                    "invalid-lineage", "candidate ancestry is inconsistent"
                )
            visited.add(parent_id)
            parent_id = ancestor.parent_candidate_id
            strategy_id = ancestor.parent_strategy_id
        root = self._by_id.get(strategy_id)
        if root is None or context.task_family not in root.option.task_families:
            raise CandidateRejected("invalid-lineage", "root strategy is inapplicable")


class CandidateGenerator(Protocol):
    """Offer declarative variants based on the provided diagnostic context."""

    def generate(
        self, context: GenerationContext, *, limit: int
    ) -> Iterable[CandidateProposal]: ...


class RegisteredVariantGenerator:
    """Generate a bounded set of deterministic variants from registered choices."""

    def __init__(
        self,
        registry: ConfigurationRegistry,
        *,
        variants: Collection[VariantFamily] = _DEFAULT_VARIANTS,
        diagnosis_variants: Mapping[str, tuple[VariantFamily, ...]] | None = None,
    ) -> None:
        self._registry = registry
        self._variants = frozenset(variants)
        self._diagnosis_variants = dict(diagnosis_variants or {})

    def generate(
        self, context: GenerationContext, *, limit: int
    ) -> tuple[CandidateProposal, ...]:
        context = GenerationContext.model_validate(context)
        if type(limit) is not int or limit < 0:
            raise ValueError("generation limit must be a non-negative integer")
        preferred = {
            variant
            for category in context.diagnosis_categories
            for variant in self._diagnosis_variants.get(category, ())
        }
        seen = frozenset(context.seen_strategy_ids)
        options = sorted(
            (
                row
                for row in self._registry.configurations
                if row.variant in self._variants
                and row.option.strategy_id != context.parent_strategy_id
                and row.option.strategy_id not in seen
                and context.task_family in row.option.task_families
                and profile_meets(row.option.profile, context.requirements)
            ),
            key=lambda row: (row.variant not in preferred, row.option.strategy_id),
        )
        return tuple(
            CandidateProposal(
                strategy_id=row.option.strategy_id,
                generator_id="registered-variants-v1",
                hypothesis=f"Evaluate the {row.variant} variant against its parent.",
            )
            for row in options[:limit]
        )

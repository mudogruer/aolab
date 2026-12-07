"""Protected Research Playground for exact research candidates.

The playground runs one owner-supplied input against the baseline or one
accepted, evaluated candidate of a completed optimization. It never registers,
activates or promotes a candidate, and it uses research authorization, not a
runtime grant, so runtime eligibility and deployment governance are
unchanged. Each execution needs a reviewed preview digest, explicit
confirmation and a spend ceiling. Receipts store metadata only. The output is
returned to the caller and is not retained.
"""

import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import (
    CostUsd,
    JsonValue,
    RequiredText,
)
from agent_optimizer_lab.control import input_digest
from agent_optimizer_lab.providers.catalog import ProviderIdentity
from agent_optimizer_lab.providers.inference import output_contract
from agent_optimizer_lab.providers.registry import ProviderRegistry
from agent_optimizer_lab.providers.vault import ProviderError
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.runtime.gateway import (
    ResearchCandidate,
    RuntimeGateway,
    RuntimeRequest,
)
from agent_optimizer_lab.runtime.ledger import RuntimeIntent, SQLiteExecutionLedger
from agent_optimizer_lab.runtime.registry import (
    DeploymentScope,
    SQLiteRuntimeRegistry,
    StrategyRef,
)
from agent_optimizer_lab.service.provider_optimization import (
    EvidenceKind,
    ProviderOptimizations,
    dispatch_research,
    namespace_guard,
    research_target,
)
from agent_optimizer_lab.service.provider_studies import RecordedStudyObservation


class PlaygroundDraft(ResearchModel):
    project_id: PublicId
    optimization_id: PublicId
    target: Literal["baseline", "candidate"]
    candidate_id: PublicId | None = None
    request_id: PublicId
    text: Annotated[RequiredText, Field(max_length=32768)]
    deadline: Timestamp

    @model_validator(mode="after")
    def _target(self) -> Self:
        if (self.candidate_id is None) != (self.target == "baseline"):
            raise ValueError("candidates are selected by exact identity")
        return self


class PlaygroundPreview(ResearchModel):
    draft: PlaygroundDraft
    scope: DeploymentScope
    strategy: StrategyRef
    provider: ProviderIdentity
    model: PublicId
    system_prompt: str
    max_output_tokens: int
    reasoning_effort: PublicId | None = None
    output_contract: PublicId
    reservation_usd: CostUsd
    evidence: EvidenceKind
    intent_sha256: Digest
    preview_sha256: Digest
    runtime_promotion: Literal["not-available"] = "not-available"


class PlaygroundExecution(ResearchModel):
    draft: PlaygroundDraft
    preview_sha256: Digest
    confirm_execution: Literal[True]
    max_cost_usd: CostUsd


class PlaygroundReceipt(ResearchModel):
    project_id: PublicId
    request_id: PublicId
    preview_sha256: Digest
    strategy: StrategyRef
    observation: RecordedStudyObservation
    executed_at: Timestamp
    source: Literal["research-playground"] = "research-playground"
    evidence: EvidenceKind

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class PlaygroundResult(ResearchModel):
    receipt: PlaygroundReceipt
    receipt_sha256: Digest
    output: JsonValue = None
    replayed: bool = False


class ResearchPlayground:
    def __init__(
        self,
        providers: ProviderRegistry,
        registry: SQLiteRuntimeRegistry,
        gateway: RuntimeGateway,
        ledger: SQLiteExecutionLedger,
        optimizations: ProviderOptimizations,
        *,
        execution_enabled: bool,
        evidence: EvidenceKind,
    ) -> None:
        self._providers = providers
        self._registry = registry
        self._gateway = gateway
        self._ledger = ledger
        self._optimizations = optimizations
        self._enabled = execution_enabled
        self._evidence: EvidenceKind = evidence
        with providers.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS research_playground (
                project_id TEXT NOT NULL, request_id TEXT NOT NULL,
                digest TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (project_id, request_id)
            )""")

    @staticmethod
    def namespace(draft: PlaygroundDraft) -> str:
        return (
            "play-"
            + input_digest([draft.project_id, draft.optimization_id, draft.request_id])[
                :32
            ]
        )

    def _target(
        self, draft: PlaygroundDraft
    ) -> tuple[DeploymentScope, StrategyRef, ResearchCandidate | None]:
        plan = self._optimizations.plan(draft.project_id, draft.optimization_id)
        scope = plan.draft.scope
        if draft.target == "baseline":
            return scope, plan.draft.baseline, None
        assert draft.candidate_id is not None
        _, candidate, _ = self._optimizations.candidate(
            draft.project_id, draft.optimization_id, draft.candidate_id
        )
        ref, research = research_target(candidate)
        return scope, ref, research

    def _plan(
        self, draft: PlaygroundDraft
    ) -> tuple[
        RuntimeRequest, RuntimeIntent, PlaygroundPreview, ResearchCandidate | None
    ]:
        now = datetime.now(UTC)
        if not now < draft.deadline <= now + timedelta(minutes=15):
            raise ProviderError("playground-deadline-out-of-range")
        scope, ref, research = self._target(draft)
        request = RuntimeRequest(
            scope=scope,
            request_id=self.namespace(draft),
            input={"text": draft.text},
            deadline=draft.deadline,
        )
        project = self._registry.get_project(scope.project_id, scope.project_version)
        if project is None:
            raise ProviderError("playground-project-unavailable")
        intent = self._gateway.study_intent(
            request, ref, max_cost=project.limits.max_cost_usd, candidate=research
        )
        if research is not None:
            provider = research.provider
        else:
            strategy = self._registry.get_strategy(
                scope.project_id, scope.project_version, ref
            )
            assert strategy is not None and strategy.provider is not None
            provider = strategy.provider
        assert intent.provider is not None
        values: dict[str, JsonValue] = {
            "draft": draft.model_dump(mode="json"),
            "scope": scope.model_dump(mode="json"),
            "strategy": ref.model_dump(mode="json"),
            "provider": intent.provider.model_dump(mode="json"),
            "model": intent.model.model_id,
            "system_prompt": provider.system_prompt,
            "max_output_tokens": provider.max_output_tokens,
            "reasoning_effort": provider.reasoning_effort,
            "output_contract": output_contract(provider),
            "reservation_usd": str(intent.reservation_usd),
            "evidence": self._evidence,
            "intent_sha256": intent.digest,
        }
        preview = PlaygroundPreview.model_validate(
            {**values, "preview_sha256": input_digest(values)}
        )
        return request, intent, preview, research

    def preview(self, draft: PlaygroundDraft) -> PlaygroundPreview:
        return self._plan(draft)[2]

    def _stored(self, project_id: str, request_id: str) -> PlaygroundReceipt | None:
        with self._providers.transaction() as db:
            row: sqlite3.Row | None = db.execute(
                """SELECT digest, payload FROM research_playground
                WHERE project_id = ? AND request_id = ?""",
                (project_id, request_id),
            ).fetchone()
        if row is None:
            return None
        receipt = PlaygroundReceipt.model_validate_json(row["payload"])
        if receipt.digest != row["digest"]:
            raise ProviderError("playground-receipt-integrity-failed")
        return receipt

    def execute(self, payload: PlaygroundExecution) -> PlaygroundResult:
        draft = payload.draft
        prior = self._stored(draft.project_id, draft.request_id)
        if prior is not None:
            if prior.preview_sha256 != payload.preview_sha256:
                raise ProviderError("playground-request-identity-conflict")
            return PlaygroundResult(
                receipt=prior, receipt_sha256=prior.digest, replayed=True
            )
        if not self._enabled:
            raise ProviderError("playground-execution-disabled")
        request, intent, preview, research = self._plan(draft)
        if preview.preview_sha256 != payload.preview_sha256:
            raise ProviderError("playground-preview-changed")
        if intent.reservation_usd > payload.max_cost_usd:
            raise ProviderError("playground-reservation-over-limit")
        guard = namespace_guard(
            self._ledger,
            draft.project_id,
            request.request_id,
            max_requests=1,
            max_model_calls=intent.model_calls,
            max_cost_usd=payload.max_cost_usd,
            code="playground",
        )
        observation, response = dispatch_research(
            self._gateway,
            request,
            intent,
            authority_id="playground-" + preview.preview_sha256[:48],
            expires_at=draft.deadline,
            cancelled=lambda: False,
            candidate=research,
            budget=guard,
        )
        receipt = PlaygroundReceipt(
            project_id=draft.project_id,
            request_id=draft.request_id,
            preview_sha256=preview.preview_sha256,
            strategy=preview.strategy,
            observation=observation,
            executed_at=datetime.now(UTC),
            evidence=self._evidence,
        )
        with self._providers.transaction(write=True) as db:
            db.execute(
                "INSERT INTO research_playground VALUES (?, ?, ?, ?)",
                (
                    draft.project_id,
                    draft.request_id,
                    receipt.digest,
                    receipt.model_dump_json(),
                ),
            )
        return PlaygroundResult(
            receipt=receipt,
            receipt_sha256=receipt.digest,
            output=response.output
            if response is not None and observation.valid_output
            else None,
        )

    def receipts(self, project_id: str) -> tuple[PlaygroundReceipt, ...]:
        with self._providers.transaction() as db:
            rows = db.execute(
                """SELECT digest, payload FROM research_playground
                WHERE project_id = ? ORDER BY request_id""",
                (project_id,),
            ).fetchall()
        receipts = []
        for row in rows:
            receipt = PlaygroundReceipt.model_validate_json(row["payload"])
            if receipt.digest != row["digest"]:
                raise ProviderError("playground-receipt-integrity-failed")
            receipts.append(receipt)
        return tuple(receipts)

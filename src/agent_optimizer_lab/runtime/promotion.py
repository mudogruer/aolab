"""Owner-authorized promotion and rollback for an exact registered task."""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import ValidationError, model_validator

from agent_optimizer_lab.control import (
    CandidateReview,
    ModelAccess,
    PromotionApplicability,
    input_digest,
)
from agent_optimizer_lab.memory import ExperimentMemory, ExperimentRecord
from agent_optimizer_lab.promotion import MemoryPromotionVerifier
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.research.lifecycle import (
    EvidenceTarget,
    Freshness,
    StrategyIdentity,
    assess,
)
from agent_optimizer_lab.research.retrieval import EvidenceCustody, record_ref
from agent_optimizer_lab.routing.registry import profile_meets
from agent_optimizer_lab.runtime.registry import (
    DeploymentEvent,
    DeploymentScope,
    RegistryConflict,
    SQLiteRuntimeRegistry,
    StrategyDefinition,
    StrategyRef,
    StrategyState,
)

type PromotionOperation = Literal["promote", "rollback"]


class PromotionRefused(RuntimeError):
    """An activation request failed its authorization or deployment checks."""


class PromotionIntent(ResearchModel):
    """Exact owner action, including the active event expected at admission."""

    scope: DeploymentScope
    operation: PromotionOperation
    strategy: StrategyRef
    configuration_sha256: Digest
    review_sha256: Digest
    expected_active_action_id: PublicId | None = None
    rollback_target_action_id: PublicId | None = None

    @model_validator(mode="after")
    def _validate_operation(self) -> Self:
        if self.operation == "promote" and self.rollback_target_action_id is not None:
            raise ValueError("promotion cannot name a rollback target")
        if self.operation == "rollback" and (
            self.expected_active_action_id is None
            or self.rollback_target_action_id is None
            or self.expected_active_action_id == self.rollback_target_action_id
        ):
            raise ValueError(
                "rollback requires distinct current and target activations"
            )
        return self

    @classmethod
    def for_review(
        cls,
        scope: DeploymentScope,
        review: CandidateReview,
        *,
        expected_active_action_id: str | None,
        rollback_target_action_id: str | None = None,
    ) -> Self:
        """Bind a frozen review and the exact strategy it addresses."""
        review = CandidateReview.model_validate(review)
        return cls(
            scope=scope,
            operation="rollback"
            if rollback_target_action_id is not None
            else "promote",
            strategy=StrategyRef(
                strategy_id=review.strategy_id, version=review.strategy_version
            ),
            configuration_sha256=review.configuration_sha256,
            review_sha256=input_digest(review.model_dump(mode="json")),
            expected_active_action_id=expected_active_action_id,
            rollback_target_action_id=rollback_target_action_id,
        )


class OwnerPromotionGrant(ResearchModel):
    """One exact, expiring decision that the host's owner authority authenticates."""

    action_id: PublicId
    owner_id: PublicId
    intent: PromotionIntent
    expires_at: Timestamp


@dataclass(frozen=True)
class _Activation:
    grant: OwnerPromotionGrant
    review: CandidateReview
    previous_action_id: str | None


@dataclass(frozen=True)
class VerifiedPromotion:
    """The active strategy and the exact record revalidated for its review."""

    strategy: StrategyDefinition
    evidence: ExperimentRecord


class PromotionService:
    """Keep evidence eligibility separate from durable deployment authority.

    The owner and safety verifiers are host-side, read-only checks. The
    former authenticates the whole grant, including its intent and deadline.
    The latter attests to the configured safety gates for the exact review.
    Neither callback is populated from a request body.
    """

    def __init__(
        self,
        registry: SQLiteRuntimeRegistry,
        *,
        memory: ExperimentMemory,
        verifier: MemoryPromotionVerifier,
        verify_owner: Callable[[OwnerPromotionGrant], bool],
        verify_safety: Callable[[DeploymentScope, CandidateReview], bool],
        policy_version: str,
        custody: EvidenceCustody | None = None,
        freshness: Freshness | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if (custody is None) != (freshness is None):
            raise ValueError("custody and freshness must be configured together")
        self._registry = registry
        self._memory = memory
        self._verifier = verifier
        self._verify_owner = verify_owner
        self._verify_safety = verify_safety
        self._policy_version = policy_version
        self._custody = custody
        self._freshness = freshness
        self._now = now
        with registry.transaction() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS runtime_promotion_actions (
                action_id TEXT PRIMARY KEY NOT NULL,
                grant_json TEXT NOT NULL,
                review_json TEXT NOT NULL,
                previous_action_id TEXT REFERENCES runtime_promotion_actions(action_id)
            )""")

    def promote(
        self,
        scope: DeploymentScope,
        review: CandidateReview,
        grant: OwnerPromotionGrant,
    ) -> DeploymentEvent:
        scope = DeploymentScope.model_validate(scope)
        review = CandidateReview.model_validate(review)
        grant = self._check_grant(scope, grant, "promote")
        if review.approval_id != grant.action_id or grant.intent != (
            PromotionIntent.for_review(
                scope,
                review,
                expected_active_action_id=grant.intent.expected_active_action_id,
            )
        ):
            raise PromotionRefused("owner grant does not bind this promotion review")

        with self._registry.transaction() as connection:
            current = self._check_current(scope, grant, connection)
            previous_action_id = None
            if current is not None and current.strategy is not None:
                if current.strategy == grant.intent.strategy:
                    raise PromotionRefused("strategy is already active")
                self._activation_for_event(scope, current, connection)
                previous_action_id = current.action_id
            ref = grant.intent.strategy
            if not self._has_state(scope, ref, "eligible-for-review", connection):
                raise PromotionRefused("strategy is not eligible for owner review")
            self._eligible(scope, review, connection)
            self._store(grant, review, previous_action_id, connection)
            self._registry.transition_strategy(
                scope,
                ref,
                expected_state="eligible-for-review",
                state="approved",
                action_id=grant.action_id,
                reason="verified-owner-promotion",
                connection=connection,
            )
            return self._registry.set_active_strategy(
                scope,
                ref,
                expected_current=current.strategy if current is not None else None,
                action_id=grant.action_id,
                reason="verified-owner-promotion",
                connection=connection,
            )

    def rollback(
        self, scope: DeploymentScope, grant: OwnerPromotionGrant
    ) -> DeploymentEvent:
        scope = DeploymentScope.model_validate(scope)
        grant = self._check_grant(scope, grant, "rollback")
        with self._registry.transaction() as connection:
            current = self._check_current(scope, grant, connection)
            if current is None or current.strategy is None:
                raise PromotionRefused("no active promotion to roll back")
            active = self._activation_for_event(scope, current, connection)
            target_id = active.previous_action_id
            if target_id is None or target_id != grant.intent.rollback_target_action_id:
                raise PromotionRefused("rollback target is not the preceding promotion")
            target = self._load(target_id, connection)
            if (
                grant.intent
                != PromotionIntent.for_review(
                    scope,
                    target.review,
                    expected_active_action_id=current.action_id,
                    rollback_target_action_id=target_id,
                )
                or target.grant.intent.scope != scope
            ):
                raise PromotionRefused("owner grant does not bind this rollback target")
            ref = grant.intent.strategy
            if not self._has_state(scope, ref, "approved", connection):
                raise PromotionRefused("previous strategy is no longer approved")
            self._eligible(scope, target.review, connection)
            self._store(grant, target.review, target.previous_action_id, connection)
            return self._registry.set_active_strategy(
                scope,
                ref,
                expected_current=current.strategy,
                action_id=grant.action_id,
                reason="verified-owner-rollback",
                connection=connection,
            )

    def resolve_active(
        self, scope: DeploymentScope, *, connection: sqlite3.Connection | None = None
    ) -> StrategyDefinition | None:
        """Find the currently authorized strategy for this scoped request."""
        resolved = self.resolve_active_evidence(scope, connection=connection)
        return resolved.strategy if resolved is not None else None

    def resolve_active_evidence(
        self, scope: DeploymentScope, *, connection: sqlite3.Connection | None = None
    ) -> VerifiedPromotion | None:
        """Resolve a deployment with its exact owner-reviewed evidence."""
        scope = DeploymentScope.model_validate(scope)
        if connection is None:
            with self._registry.transaction() as active_connection:
                return self.resolve_active_evidence(scope, connection=active_connection)
        current = self._registry.active_deployment(scope, connection=connection)
        if (
            current is None
            or current.strategy is None
            or not self._has_state(scope, current.strategy, "active", connection)
        ):
            return None
        try:
            record = self._activation_for_event(scope, current, connection)
            return self._eligible(scope, record.review, connection)
        except PromotionRefused:
            return None

    def _check_grant(
        self,
        scope: DeploymentScope,
        grant: OwnerPromotionGrant,
        operation: PromotionOperation,
    ) -> OwnerPromotionGrant:
        grant = OwnerPromotionGrant.model_validate(grant)
        if grant.intent.scope != scope or grant.intent.operation != operation:
            raise PromotionRefused("owner grant scope or operation does not match")
        if self._now() >= grant.expires_at:
            raise PromotionRefused("owner grant expired")
        try:
            authorized = self._verify_owner(grant)
        except Exception:
            authorized = False
        if authorized is not True:
            raise PromotionRefused("owner grant could not be authenticated")
        return grant

    def _has_state(
        self,
        scope: DeploymentScope,
        ref: StrategyRef,
        state: StrategyState,
        connection: sqlite3.Connection,
    ) -> bool:
        try:
            return (
                self._registry.strategy_state(scope, ref, connection=connection)
                == state
            )
        except RegistryConflict:
            return False

    def _check_current(
        self,
        scope: DeploymentScope,
        grant: OwnerPromotionGrant,
        connection: sqlite3.Connection,
    ) -> DeploymentEvent | None:
        current = self._registry.active_deployment(scope, connection=connection)
        if (
            current.action_id if current else None
        ) != grant.intent.expected_active_action_id:
            raise PromotionRefused("active deployment differs from the approved intent")
        return current

    def _eligible(
        self,
        scope: DeploymentScope,
        review: CandidateReview,
        connection: sqlite3.Connection,
    ) -> VerifiedPromotion:
        project = self._registry.get_project(
            scope.project_id, scope.project_version, connection=connection
        )
        task = self._registry.get_task(scope, connection=connection)
        ref = StrategyRef(
            strategy_id=review.strategy_id, version=review.strategy_version
        )
        strategy = self._registry.get_strategy(
            scope.project_id, scope.project_version, ref, connection=connection
        )
        if project is None or task is None or strategy is None:
            raise PromotionRefused("project, task, or strategy is unavailable")
        option = strategy.registration.option
        decision = task.decision
        model = ModelAccess(
            provider_id=option.profile.provider_id, model_id=option.profile.model_id
        )
        if (
            ref not in project.allowed_strategies
            or ref == project.baseline
            or strategy.adapter_id not in project.adapter_ids
            or model not in project.allowed_models
            or decision.task_family not in option.task_families
            or not profile_meets(option.profile, decision.requirements)
            or option.estimated_cost_usd > project.limits.max_cost_usd
            or strategy.registration.max_model_calls > project.limits.max_model_calls
            or strategy.registration.max_tool_calls > project.limits.max_tool_calls
            or (
                decision.max_cost_usd is not None
                and option.estimated_cost_usd > decision.max_cost_usd
            )
            or (
                decision.max_latency_ms is not None
                and option.estimated_latency_ms > decision.max_latency_ms
            )
        ):
            raise PromotionRefused("strategy falls outside registered task eligibility")
        if (
            review.approval_id is None
            or review.policy_version != self._policy_version
            or review.decision != "approve"
            or review.evidence_source != "empirical"
            or review.outcome != "PASS"
            or review.scope != decision.scope
            or review.configuration_sha256 != option.configuration_sha256
            or review.evaluator_sha256 != decision.evaluator_sha256
            or review.applicability
            != PromotionApplicability(
                task_family=decision.task_family,
                dataset_id=decision.dataset_id,
                dataset_sha256=decision.dataset_sha256,
                dataset_revision=decision.dataset_revision,
                model=model,
            )
        ):
            raise PromotionRefused("review does not bind an applicable empirical pass")
        record = self._verify_evidence(scope, review)
        quality = record.metrics.quality_lower_bound
        if decision.min_quality is not None and (
            quality is None or quality < decision.min_quality
        ):
            raise PromotionRefused("verified evidence fails the task quality floor")
        return VerifiedPromotion(strategy, record)

    def _verify_evidence(
        self, scope: DeploymentScope, review: CandidateReview
    ) -> ExperimentRecord:
        now = self._now()
        try:
            record = self._memory.get(
                review.evidence_experiment_id, review.evidence_version
            )
            if (
                record is not None
                and record.digest == review.evidence_sha256
                and record.observed_on is not None
                and record.observed_on <= now.date()
                and self._verifier.verify(review) is True
                and self._lifecycle_positive(record, review, now)
            ):
                verified = record
            else:
                verified = None
        except Exception:
            verified = None
        if verified is None:
            raise PromotionRefused("empirical evidence could not be verified")
        try:
            safe = self._verify_safety(scope, review)
        except Exception:
            safe = False
        if safe is not True:
            raise PromotionRefused("safety gates could not be verified")
        return verified

    def _lifecycle_positive(
        self, record: ExperimentRecord, review: CandidateReview, now: datetime
    ) -> bool:
        custody, freshness = self._custody, self._freshness
        if custody is None or freshness is None:
            return True
        current = assess(
            custody.history(record.scope.task_family),
            EvidenceTarget(
                strategy=StrategyIdentity(
                    strategy_id=review.strategy_id,
                    version=review.strategy_version,
                    configuration_sha256=review.configuration_sha256,
                ),
                scope=record.scope,
                evaluator_sha256=review.evaluator_sha256,
            ),
            at=now,
            freshness=freshness,
            custody=custody,
        )
        return any(
            item.ref == record_ref(record) and item.outcome == "positive"
            for item in current.assessments
        )

    def _store(
        self,
        grant: OwnerPromotionGrant,
        review: CandidateReview,
        previous_action_id: str | None,
        connection: sqlite3.Connection,
    ) -> None:
        if self._now() >= grant.expires_at:
            raise PromotionRefused("owner grant expired")
        cursor = connection.execute(
            """INSERT INTO runtime_promotion_actions VALUES (?, ?, ?, ?)
            ON CONFLICT(action_id) DO NOTHING""",
            (
                grant.action_id,
                grant.model_dump_json(),
                review.model_dump_json(),
                previous_action_id,
            ),
        )
        if cursor.rowcount != 1:
            raise PromotionRefused("owner grant already used")

    @staticmethod
    def _load(action_id: str, connection: sqlite3.Connection) -> _Activation:
        row = connection.execute(
            """SELECT grant_json, review_json, previous_action_id
            FROM runtime_promotion_actions WHERE action_id = ?""",
            (action_id,),
        ).fetchone()
        if row is None:
            raise PromotionRefused("activation lacks a durable owner grant")
        try:
            grant = OwnerPromotionGrant.model_validate_json(row[0])
            review = CandidateReview.model_validate_json(row[1])
        except (TypeError, ValidationError):
            raise PromotionRefused("activation record is invalid") from None
        expected = PromotionIntent.for_review(
            grant.intent.scope,
            review,
            expected_active_action_id=grant.intent.expected_active_action_id,
            rollback_target_action_id=grant.intent.rollback_target_action_id,
        )
        if grant.action_id != action_id or grant.intent != expected:
            raise PromotionRefused(
                "activation review differs from its durable owner grant"
            )
        return _Activation(grant=grant, review=review, previous_action_id=row[2])

    def _activation_for_event(
        self,
        scope: DeploymentScope,
        event: DeploymentEvent,
        connection: sqlite3.Connection,
    ) -> _Activation:
        record = self._load(event.action_id, connection)
        if (
            record.grant.intent.scope != scope
            or record.grant.intent.strategy != event.strategy
        ):
            raise PromotionRefused(
                "activation is outside the registered deployment scope"
            )
        return record

"""Owner-side prospective execution of one signed, pinned benchmark plan."""

import hashlib
import hmac
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from pydantic import Field, StrictBool, TypeAdapter, model_validator

from agent_optimizer_lab.contracts import (
    BenchmarkCase,
    CostUsd,
    Count,
    ExecutionResult,
    JsonValue,
    NonNegativeFloat,
)
from agent_optimizer_lab.control import BackendIdentity, ProtectedBackend, input_digest
from agent_optimizer_lab.datasets.catalog import BenchmarkRegistry
from agent_optimizer_lab.evaluators import Evaluator
from agent_optimizer_lab.optimization.journal import SQLiteOptimizationJournal
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel, Timestamp
from agent_optimizer_lab.research.grand_benchmark import (
    Arm,
    GrandArtifact,
    GrandPlan,
    Reservation,
    ScoredObservation,
    _artifact,
    _project_run,
    _within_arm_limits,
)
from agent_optimizer_lab.runner import BenchmarkRunner

type GrandAdapterFactory = Callable[[Arm], ProtectedBackend]


class GrandApproval(ResearchModel):
    """An exact host-signed one-use approval, separate from an owner proposal."""

    approval_id: PublicId
    plan_sha256: Digest
    rights_review_sha256: Digest
    reservation: Reservation
    not_before: Timestamp
    expires_at: Timestamp
    call_timeout_seconds: NonNegativeFloat = Field(gt=0)
    signature: Digest

    @model_validator(mode="after")
    def _time_window(self) -> Self:
        if self.expires_at <= self.not_before:
            raise ValueError("the study authorization window must be nonempty")
        return self

    @property
    def signing_digest(self) -> str:
        return input_digest(self.model_dump(mode="json", exclude={"signature"}))

    @property
    def digest(self) -> str:
        return input_digest(self.model_dump(mode="json"))


class GrandPriceQuote(ResearchModel):
    """Custodian-reviewed maximum charge for one exact provider configuration."""

    provider_id: PublicId
    model_id: PublicId
    configuration_sha256: Digest
    input_capacity: Count
    output_capacity: Count
    maximum_cost_usd: CostUsd


@dataclass(frozen=True)
class GrandCustody:
    """Host-owned assets and exact evaluator. Providers receive visible input only."""

    registry: BenchmarkRegistry
    manifest_files: Mapping[str, Path]
    price_quote_files: Mapping[str, Path]
    rights_review: Path
    evaluator_sha256: str
    evaluator: Evaluator
    cases: tuple[BenchmarkCase, ...]


class _ExecutionClaim(ResearchModel):
    approval_sha256: Digest
    plan_sha256: Digest
    run_id: PublicId
    reservation: Reservation


class _DispatchReceipt(ResearchModel):
    observation: ScoredObservation
    bounded: StrictBool


class GrandExecutionRefused(RuntimeError):
    """The owner-side runner refused a new claim or stopped unsafe execution."""


def _approval_key(approval_id: str) -> str:
    return f"grand.approval.{input_digest(approval_id)}"


def _study_key(plan: GrandPlan) -> str:
    return f"grand.prospective.{plan.digest}"


def _backend_key(arm: Arm) -> BackendIdentity:
    return arm.provider_id, arm.model_id, arm.strategy.configuration_sha256


def _manifest_matches(plan: GrandPlan, custody: GrandCustody) -> bool:
    manifest = plan.manifest
    if manifest is None or manifest.transmission != "owner-authorization-required":
        return False
    resolution = custody.registry.verify(
        manifest.dataset_id, manifest.version, custody.manifest_files
    )
    return resolution.status == "verified" and resolution == plan.verification


def _priced_arm(arm: Arm, paths: Mapping[str, Path]) -> bool:
    if arm.price_card_sha256 is None or arm.reservation_usd is None:
        return False
    path = paths.get(arm.price_card_sha256)
    if path is None:
        return False
    with path.open("rb") as stream:
        raw = stream.read(65_537)
    if len(raw) > 65_536 or hashlib.sha256(raw).hexdigest() != arm.price_card_sha256:
        return False
    quote = GrandPriceQuote.model_validate_json(raw)
    return (
        (quote.provider_id, quote.model_id, quote.configuration_sha256)
        == _backend_key(arm)
        and quote.input_capacity >= arm.max_input_tokens
        and quote.output_capacity >= arm.max_output_tokens
        and quote.maximum_cost_usd <= arm.reservation_usd
    )


def _verified_cases(
    plan: GrandPlan, approval: GrandApproval, custody: GrandCustody
) -> dict[str, BenchmarkCase]:
    if not _manifest_matches(plan, custody):
        raise GrandExecutionRefused("public dataset custody is unavailable or blocked")
    with custody.rights_review.open("rb") as stream:
        rights_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if rights_digest != approval.rights_review_sha256:
        raise GrandExecutionRefused("the rights review differs from its signed binding")
    if not all(_priced_arm(arm, custody.price_quote_files) for arm in plan.arms):
        raise GrandExecutionRefused("a provider quote differs from the reserved arm")
    if custody.evaluator_sha256 != plan.evaluator_sha256:
        raise GrandExecutionRefused("the registered evaluator differs from the plan")
    cases = tuple(
        BenchmarkCase.model_validate(case.model_dump()) for case in custody.cases
    )
    if tuple(
        (case.case_id, input_digest(case.model_dump(mode="json"))) for case in cases
    ) != tuple((case.case_id, case.case_sha256) for case in plan.cases):
        raise GrandExecutionRefused("custodian cases differ from the exact sample")
    return {case.case_id: case for case in cases}


@dataclass(frozen=True)
class _TimedAdapter:
    backend: ProtectedBackend
    timeout_seconds: float

    def execute(self, *, case_id: str, input_data: JsonValue) -> ExecutionResult:
        return self.backend.execute(
            case_id=case_id, input_data=input_data, timeout_seconds=self.timeout_seconds
        )


class GrandStudyExecutor:
    """Run a study over a single host journal after independent owner approval.

    Host backends are trusted to enforce the arm token caps and dispatch at most
    once within the timeout. A telemetry breach stops the study permanently.
    Claims and reservations survive a restart. An uncertain slot never reruns.
    """

    def __init__(
        self,
        *,
        journal: SQLiteOptimizationJournal,
        approval_key: bytes,
        custody: GrandCustody,
        backends: Mapping[BackendIdentity, GrandAdapterFactory],
        now: Callable[[], datetime] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if len(approval_key) < 32:
            raise ValueError("a host signing key requires at least 32 bytes")
        self._journal = journal
        self._key = bytes(approval_key)
        self._custody = custody
        self._backends = dict(backends)
        self._now = now or (lambda: datetime.now(UTC))
        self._clock = clock or time.monotonic

    def _verified_approval(self, plan: GrandPlan, approval: GrandApproval) -> None:
        expected = hmac.digest(
            self._key, approval.signing_digest.encode("ascii"), "sha256"
        ).hex()
        if (
            plan.lane != "prospective"
            or approval.plan_sha256 != plan.digest
            or not hmac.compare_digest(approval.signature, expected)
            or plan.max_cost_usd is None
            or plan.reservation.cost_usd is None
            or approval.reservation != plan.reservation
        ):
            raise GrandExecutionRefused(
                "the signed study approval does not match the plan"
            )
        self._remaining(approval)
        if any(
            arm.provider_id == "offline-fixture"
            or arm.max_model_calls > 1
            or arm.max_tool_calls != 0
            or _backend_key(arm) not in self._backends
            for arm in plan.arms
        ):
            raise GrandExecutionRefused("unsupported or unregistered prospective arm")

    def _remaining(self, approval: GrandApproval) -> float:
        now = self._now()
        remaining = (approval.expires_at - now).total_seconds()
        if not approval.not_before <= now or remaining <= 0:
            raise GrandExecutionRefused(
                "the signed approval is outside its time window"
            )
        return min(remaining, approval.call_timeout_seconds)

    def run(
        self,
        plan: GrandPlan,
        approval: GrandApproval,
        run_id: str,
        *,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> GrandArtifact:
        """Consume approval, reserve each slot, and persist only safe projections."""
        plan = GrandPlan.model_validate(plan)
        approval = GrandApproval.model_validate(approval)
        run_id = TypeAdapter(PublicId).validate_python(run_id)
        self._verified_approval(plan, approval)
        cases = _verified_cases(plan, approval, self._custody)
        self._remaining(approval)
        grant_key = _approval_key(approval.approval_id)
        study_key = _study_key(plan)
        if self._journal.begin(grant_key, plan.digest) is not None:
            raise GrandExecutionRefused("the owner approval has already been consumed")
        if self._journal.begin(study_key, plan.digest) is not None:
            raise GrandExecutionRefused("the exact study has already been claimed")
        claim = _ExecutionClaim(
            approval_sha256=approval.digest,
            plan_sha256=plan.digest,
            run_id=run_id,
            reservation=approval.reservation,
        )
        self._journal.finish(grant_key, claim.model_dump(mode="json"))

        by_arm = {arm.arm_id: arm for arm in plan.arms}
        rows = []
        for slot in plan.schedule:
            if cancelled():
                raise GrandExecutionRefused("the owner cancelled the study")
            self._remaining(approval)
            arm = by_arm[slot.arm_id]
            assert arm.reservation_usd is not None
            self._journal.reserve(
                study_key,
                slot.attempt_id,
                arm.reservation_usd,
                arm.max_model_calls,
                arm.max_tool_calls,
            )
            self._remaining(approval)
            try:
                backend = self._backends[_backend_key(arm)](arm)
            except Exception:
                raise GrandExecutionRefused(
                    "the registered backend is unavailable"
                ) from None
            timeout = self._remaining(approval)
            start = self._clock()
            runner = BenchmarkRunner(
                _TimedAdapter(backend, timeout), self._custody.evaluator
            )
            result = runner.run_case(cases[slot.case_id])
            bounded = (
                self._clock() - start < timeout
                and self._now() < approval.expires_at
                and _within_arm_limits(result.execution, arm)
            )
            row = ScoredObservation(slot=slot, run=_project_run(result))
            receipt = _DispatchReceipt(observation=row, bounded=bounded)
            self._journal.settle(
                study_key, slot.attempt_id, receipt.model_dump(mode="json")
            )
            if not bounded:
                raise GrandExecutionRefused(
                    "a dispatch is unresolved or exceeds its reserved limits"
                )
            rows.append(row)
        artifact = _artifact(
            plan, run_id, tuple(rows), authorization_sha256=claim.approval_sha256
        )
        self._journal.finish(study_key, artifact.model_dump(mode="json"))
        return artifact


def recover_prospective(
    plan: GrandPlan, approval_id: str, journal: SQLiteOptimizationJournal
) -> GrandArtifact:
    """Rebuild a complete prospective projection without constructing an adapter."""
    plan = GrandPlan.model_validate(plan.model_dump())
    approval_id = TypeAdapter(PublicId).validate_python(approval_id)
    authorization = journal.get(_approval_key(approval_id))
    study = journal.get(_study_key(plan))
    if (
        plan.lane != "prospective"
        or authorization is None
        or authorization.status != "finished"
        or authorization.plan_sha256 != plan.digest
        or study is None
        or study.plan_sha256 != plan.digest
    ):
        raise GrandExecutionRefused("study or approval custody is incomplete")
    claim = _ExecutionClaim.model_validate(authorization.report)
    if claim.plan_sha256 != plan.digest or claim.reservation != plan.reservation:
        raise GrandExecutionRefused("study claim differs from the reserved plan")
    if tuple(row.attempt_id for row in study.attempts) != tuple(
        slot.attempt_id for slot in plan.schedule
    ) or any(row.status != "settled" for row in study.attempts):
        raise GrandExecutionRefused("study retains unresolved or unavailable slots")
    receipts = tuple(
        _DispatchReceipt.model_validate(row.observation) for row in study.attempts
    )
    if not all(receipt.bounded for receipt in receipts):
        raise GrandExecutionRefused("study retains out-of-bounds dispatch evidence")
    observed = tuple(receipt.observation for receipt in receipts)
    artifact = _artifact(
        plan, claim.run_id, observed, authorization_sha256=claim.approval_sha256
    )
    if (
        study.status == "finished"
        and GrandArtifact.model_validate(study.report) != artifact
    ):
        raise GrandExecutionRefused("study receipt differs from the journal")
    return artifact

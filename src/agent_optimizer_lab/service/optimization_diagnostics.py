"""Readable diagnoses of published optimization reports.

A diagnosis is derived on request from a verified plan and report. It is never
stored and never changes the digest-covered report. Older records that predate
recorded offending fields are explained from their stored proposal, using the
exact field semantics of the protocol that validated them.
"""

from typing import Literal

from pydantic import Field

from agent_optimizer_lab.contracts import Count, JsonValue, UnitScore
from agent_optimizer_lab.research import Digest, PublicId, ResearchModel
from agent_optimizer_lab.service.provider_optimization import (
    CHANGEABLE,
    GENERATION_PROTOCOL_V2,
    TARGET_FIELD,
    UNCHANGED,
    CandidateSummary,
    GenerationProtocol,
    Operation,
    ProposalField,
    ProviderOptimizationPlan,
    ProviderOptimizationReport,
    StopReason,
)

type Outcome = Literal[
    "recommended-awaiting-held-out",
    "recommended-held-out-reported",
    "evaluated-not-recommended",
    "rejected-without-evaluation",
    "interrupted-or-uncertain",
    "no-candidates",
    "baseline-unavailable",
]
_INTERRUPTED: frozenset[StopReason] = frozenset(
    {
        "uncertain-execution",
        "dispatch-refused",
        "cancelled",
        "deadline",
        "baseline-incomplete",
    }
)
REASONS: dict[str, str] = {
    "generator-output-invalid": (
        "The generator reply was missing, failed, or did not match this run's "
        "proposal schema, so no candidate could be formed."
    ),
    "proposal-schema-invalid": (
        "The reply was not a complete proposal object with the six required fields."
    ),
    "operation-not-allowed": (
        "The proposed operation is not one of the operations approved for this run."
    ),
    "rationale-invalid": "The rationale was empty or longer than 2,000 characters.",
    "unexpected-field-change": (
        "The proposal changed a field that its operation does not permit, or left "
        "the operation's own field unchanged."
    ),
    "prompt-invalid": "The proposed instructions were blank or over 8,192 characters.",
    "prompt-unchanged": "The proposed instructions are identical to the current ones.",
    "prompt-not-shorter": (
        "A compression must be shorter than the current instructions; this was not."
    ),
    "output-limit-invalid": (
        "The proposed output limit is outside the verified range or equals the "
        "current limit."
    ),
    "reasoning-invalid": (
        "The proposed reasoning setting is not supported or equals the current one."
    ),
    "strategy-not-allowed": "The proposal named a strategy that is not a listed "
    "registered alternative.",
    "duplicate-candidate": "The proposal repeats a configuration already measured.",
    "unsupported-configuration": (
        "The derived configuration failed the protected preflight, for example a "
        "model capability or budget check."
    ),
}
_NEXT: dict[str, str] = {
    "generator-output-invalid": (
        "Use a generator model whose structured-object profile is verified for "
        "strict schema output."
    ),
    "operation-not-allowed": (
        "Approve the operation in a new run if it is acceptable, or keep the current "
        "set and run again."
    ),
    "unexpected-field-change": (
        "Run again: protocol v2 sends only approved operations and shows the exact "
        "unchanged values."
    ),
    "output-limit-invalid": "Check the verified output ceiling in the model profile.",
    "unsupported-configuration": (
        "Review the model profile, pricing validity and remaining budget."
    ),
}
_STOPS: dict[str, str] = {
    "iteration-limit": "The approved number of iterations was completed.",
    "candidate-limit": "The approved number of candidates was generated.",
    "budget-exhausted": "The approved budget could not cover another step.",
    "request-limit": "The approved request limit was reached.",
    "model-call-limit": "The approved model-call limit was reached.",
    "deadline": "The approved deadline passed.",
    "cancelled": "The owner cancelled the run.",
    "uncertain-execution": (
        "A provider dispatch had an uncertain result. It was not retried; its "
        "reservation stays held until reconciled."
    ),
    "dispatch-refused": "The protected gateway refused a dispatch.",
    "no-improvement": "No improvement within the approved patience.",
    "baseline-incomplete": "The baseline could not be measured on every case.",
    "baseline-unavailable": (
        "The baseline produced no measurable evidence, so no candidate was "
        "generated: it could not have been compared."
    ),
}
# Remediation for the provider error categories recorded on a failed dispatch.
# These describe what the provider reported; they are not a diagnosis of why.
PROVIDER_ERRORS: dict[str, tuple[str, str]] = {
    "provider-authentication-failed": (
        "The provider rejected the credential (authentication failed).",
        "Verify the credential with model discovery. If the provider key was "
        "changed or revoked, rotate the credential under Providers and register "
        "strategy versions that pin the new connection revision.",
    ),
    "provider-permission-denied": (
        "The provider refused access for this credential (permission denied).",
        "Check that the provider account and key may use this model.",
    ),
    "provider-billing-rejected": (
        "The provider refused the request for billing reasons.",
        "Check the provider account's credit and billing status.",
    ),
    "provider-rate-limited": (
        "The provider rate-limited the request.",
        "Wait, then start a new run; requests are never retried automatically.",
    ),
    "provider-model-unavailable": (
        "The provider reported the model as unavailable.",
        "Run model discovery and confirm the exact model identity.",
    ),
    "provider-service-failure": (
        "The provider returned a server error.",
        "Check the provider's status page, then start a new run.",
    ),
    "provider-network-failure": (
        "The request did not reach the provider.",
        "Check network connectivity to the provider.",
    ),
    "provider-invalid-request": (
        "The provider rejected the request as invalid.",
        "Check that the model profile's output contract matches the model's "
        "documented structured-output support.",
    ),
    "provider-request-too-large": (
        "The provider rejected the request as too large.",
        "Reduce the instructions or the development evidence size.",
    ),
    "credential-revision-unavailable": (
        "The credential revision this strategy pins is no longer current.",
        "Register a connection revision that pins the current credential, then "
        "strategy versions that pin it.",
    ),
    "credential-revoked-or-quarantined": (
        "The pinned credential revision was revoked or quarantined.",
        "Rotate the credential and register strategy versions that pin it.",
    ),
}


# Next steps for evaluated candidates that the selection policy did not
# recommend, keyed by the policy's exact rejection reason. They never suggest
# lowering a gate, using held-out data, or that a change will improve results.
_QUALITY_STEP = (
    "Review the failed development cases and the proposed instructions in this "
    "report, then start a new optimization with a more specific objective, more "
    "iterations or another generator. Keep the quality and reliability gates "
    "unchanged."
)
_RELIABILITY_STEP = (
    "Some candidate replies did not produce a valid output. Review the candidate's "
    "results in this report and check the model's structured-output support before "
    "a new optimization. Keep the reliability gate unchanged."
)
_CEILING_STEP = (
    "A candidate exceeded the {limit} ceiling of the selection policy. Review the "
    "trade-off shown in the report; ceilings are owner policy and the optimizer "
    "never changes them."
)
_BASELINE_STEP = (
    "No evaluated candidate improved on the baseline under the selection policy. "
    "The baseline remains the best measured configuration."
)
_INCOMPLETE_STEP = (
    "A candidate's measurements were incomplete, so it could not be compared. Review "
    "its results and limitations in this report; incomplete evidence is never "
    "counted as a pass."
)
_EVALUATED_NEXT: dict[str, str] = {
    "quality-below-minimum": _QUALITY_STEP,
    "reliability-below-minimum": _RELIABILITY_STEP,
    "safety-gate-failed": _RELIABILITY_STEP,
    "cost-limit-exceeded": _CEILING_STEP.format(limit="cost"),
    "latency-limit-exceeded": _CEILING_STEP.format(limit="latency"),
    "token-limit-exceeded": _CEILING_STEP.format(limit="token"),
    "missing-evidence": _INCOMPLETE_STEP,
    "missing-quality": _INCOMPLETE_STEP,
    "missing-reliability": _INCOMPLETE_STEP,
    "missing-resource-measurements": _INCOMPLETE_STEP,
    "missing-safety-verdict": _INCOMPLETE_STEP,
    "conflicting-measurements": _INCOMPLETE_STEP,
    "baseline-evidence-unavailable": (
        "The baseline measurements were incomplete, so no candidate could be "
        "compared. Review the baseline results and limitations in this report."
    ),
}
# Only true when the policy kept a measured, eligible baseline.
_BASELINE_KEPT = frozenset({"no-policy-improvement", "dominated"})


def _evaluated_steps(report: ProviderOptimizationReport) -> list[str]:
    """Next steps derived from the reasons evaluated candidates were not chosen."""
    reasons = [
        reason
        for row in report.candidates
        if row.candidate.accepted
        and row.evaluation is not None
        and row.evaluation.observed > 0
        for reason in row.eligibility_reasons
    ]
    steps: list[str] = []
    for reason in reasons:
        if reason in _BASELINE_KEPT:
            step = (
                _BASELINE_STEP
                if report.selection.action == "preserve-baseline"
                else None
            )
        else:
            step = _EVALUATED_NEXT.get(reason)
        if step is not None and step not in steps:
            steps.append(step)
    return steps


def provider_error(code: str | None) -> tuple[str, str] | None:
    return PROVIDER_ERRORS.get(code or "")


class FieldFinding(ResearchModel):
    field: ProposalField
    expected: str
    observed: str


class CandidateDiagnosis(ResearchModel):
    candidate_id: PublicId
    iteration: int
    index: int
    operation: Operation | None
    accepted: bool
    evaluated: bool
    reasons: tuple[str, ...]
    offending_fields: tuple[ProposalField, ...]
    normalized_fields: tuple[ProposalField, ...]
    findings: tuple[FieldFinding, ...]
    generation_status: PublicId
    generation_error: PublicId | None = None
    explanation: str
    next_step: str | None = None


class HeldOutReference(ResearchModel):
    """A published held-out report of one candidate of this optimization."""

    evaluation_id: PublicId
    candidate_id: PublicId
    outcome: Literal["supported", "rejected", "inconclusive"]
    independence: Literal["first-use", "dataset-previously-used"]
    # Measured arm metrics from the same verified report, so summaries can say
    # what changed instead of restating the policy outcome. Omitted when unknown.
    baseline_quality: UnitScore | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    candidate_quality: UnitScore | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    baseline_total_tokens: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    candidate_total_tokens: Count | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class OptimizationDiagnosis(ResearchModel):
    plan_sha256: Digest
    report_sha256: Digest
    protocol: GenerationProtocol
    allowed_operations: tuple[Operation, ...]
    outcome: Outcome
    summary: str
    stopping_reason: StopReason
    stopping_explanation: str
    baseline_preserved_reason: str | None
    # Error codes of baseline cases that did not execute (report format 3).
    baseline_errors: tuple[PublicId, ...] = ()
    candidates: tuple[CandidateDiagnosis, ...]
    next_steps: tuple[str, ...]
    # Published held-out reports of the recommended candidate, if any.
    held_out: tuple[HeldOutReference, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )


def _describe(field: ProposalField, value: JsonValue) -> str:
    if field in UNCHANGED and value == UNCHANGED[field]:
        return "unchanged (" + _literal(value) + ")"
    if field == "system_prompt" and isinstance(value, str):
        return f"new instructions, {len(value)} characters"
    return _literal(value)


def _literal(value: JsonValue) -> str:
    return repr(value) if isinstance(value, str) else str(value)


def _offending(
    row: CandidateSummary, protocol: GenerationProtocol
) -> tuple[ProposalField, ...]:
    candidate = row.candidate
    if candidate.offending_fields:
        return candidate.offending_fields
    proposal = row.generation.proposal
    reasons = candidate.validation_reasons
    if proposal is None or not reasons or candidate.operation is None:
        return ()
    target = TARGET_FIELD[candidate.operation]
    reason = reasons[0]
    if reason == "operation-not-allowed":
        return ("operation",)
    if reason == "rationale-invalid":
        return ("rationale",)
    if reason == "unexpected-field-change" and protocol != GENERATION_PROTOCOL_V2:
        # Records written before diagnostics existed: exact v1 semantics.
        return tuple(
            name
            for name in CHANGEABLE
            if (proposal.get(name) != UNCHANGED[name]) != (name == target)
        )
    if reason in {
        "prompt-invalid",
        "prompt-unchanged",
        "prompt-not-shorter",
        "output-limit-invalid",
        "reasoning-invalid",
        "strategy-not-allowed",
    }:
        return (target,)
    return ()


def _findings(
    row: CandidateSummary,
    offending: tuple[ProposalField, ...],
    plan: ProviderOptimizationPlan,
) -> tuple[FieldFinding, ...]:
    proposal = row.generation.proposal
    operation = row.candidate.operation
    if proposal is None or operation is None:
        return ()
    target = TARGET_FIELD[operation]
    allowed = ", ".join(plan.draft.allowed_operations)
    findings = []
    for name in offending:
        observed = _describe(name, proposal.get(name))
        if name == "operation":
            expected = "one of the approved operations: " + allowed
        elif name == "rationale":
            expected = "a non-empty explanation up to 2,000 characters"
        elif name == target:
            expected = {
                "system_prompt": "complete new instructions",
                "max_output_tokens": (
                    f"an integer from 1 to {plan.output_limit_ceiling}, other than "
                    "the current limit"
                ),
                "reasoning_effort": "a supported reasoning setting: "
                + (", ".join(plan.reasoning_choices) or "none available"),
                "strategy": "one listed registered alternative",
            }[name]
        else:
            expected = "unchanged (" + _literal(UNCHANGED[name]) + ")"
        findings.append(FieldFinding(field=name, expected=expected, observed=observed))
    return tuple(findings)


def diagnose(
    plan: ProviderOptimizationPlan,
    report: ProviderOptimizationReport,
    held_out: tuple[HeldOutReference, ...] = (),
) -> OptimizationDiagnosis:
    """Explain a verified report in plain language, without changing it.

    Held-out reports never change the development report; they only change
    what the diagnosis says remains to be done.
    """
    held_out = tuple(
        item
        for item in held_out
        if item.candidate_id == report.recommended_candidate_id
    )
    rows: list[CandidateDiagnosis] = []
    for row in report.candidates:
        candidate = row.candidate
        evaluated = row.evaluation is not None and row.evaluation.observed > 0
        offending = _offending(row, plan.protocol)
        reasons = (
            tuple(row.eligibility_reasons)
            if candidate.accepted
            else tuple(candidate.validation_reasons)
        )
        if candidate.accepted:
            explanation = (
                "Valid and evaluated on the development cases."
                if evaluated
                else "Valid, but evaluation did not run before the run stopped."
            )
            if report.recommended_candidate_id == candidate.candidate_id:
                explanation += " Recommended for independent held-out evaluation."
            elif reasons:
                explanation += " Not recommended: " + ", ".join(reasons) + "."
        else:
            explanation = (
                REASONS.get(reasons[0], reasons[0]) if reasons else "Rejected."
            )
            explanation += " It was not evaluated."
        generation = row.generation.observation
        dispatch_failed = (
            not candidate.accepted
            and reasons[:1] == ("generator-output-invalid",)
            and generation.status != "executed"
        )
        next_step = (
            None if candidate.accepted else _NEXT.get(reasons[0] if reasons else "")
        )
        if dispatch_failed:
            # No proposal arrived: the request itself failed, so neither the
            # schema nor the approved operations are implicated.
            known = provider_error(generation.error_code)
            explanation = (
                "The generator request failed"
                + (f" ({generation.error_code})" if generation.error_code else "")
                + ", so no proposal was received. "
                + (known[0] if known else "")
            ).strip() + " It was not evaluated."
            next_step = (
                known[1]
                if known
                else "Check the generation error code and the provider's status."
            )
        elif (
            not candidate.accepted
            and reasons[:1]
            in {("operation-not-allowed",), ("unexpected-field-change",)}
            and len(plan.draft.allowed_operations) > 1
        ):
            next_step = (next_step or "") + " Consider approving fewer operations."
        rows.append(
            CandidateDiagnosis(
                candidate_id=candidate.candidate_id,
                iteration=candidate.iteration,
                index=candidate.index,
                operation=candidate.operation,
                accepted=candidate.accepted,
                evaluated=evaluated,
                reasons=reasons,
                offending_fields=offending,
                normalized_fields=candidate.normalized_fields,
                findings=_findings(row, offending, plan),
                generation_status=row.generation.observation.status,
                generation_error=row.generation.observation.error_code,
                explanation=explanation,
                next_step=next_step,
            )
        )
    evaluated_any = any(item.evaluated for item in rows)
    outcome: Outcome
    if report.stopping_reason in _INTERRUPTED:
        outcome = "interrupted-or-uncertain"
    elif report.stopping_reason == "baseline-unavailable":
        outcome = "baseline-unavailable"
    elif report.recommendation == "recommend":
        outcome = (
            "recommended-held-out-reported"
            if held_out
            else "recommended-awaiting-held-out"
        )
    elif evaluated_any:
        outcome = "evaluated-not-recommended"
    elif rows:
        outcome = "rejected-without-evaluation"
    else:
        outcome = "no-candidates"
    summary = {
        "recommended-awaiting-held-out": (
            "A valid candidate improved on the baseline under the selection policy "
            "on development cases. It still needs independent held-out evaluation."
        ),
        "recommended-held-out-reported": (
            "A valid candidate improved on the baseline under the selection policy "
            "on development cases, and a held-out evaluation of it has reported. "
            "Held-out results are advisory; nothing was promoted automatically."
        ),
        "evaluated-not-recommended": (
            "At least one valid candidate was evaluated, but none met the selection "
            "policy. The baseline is preserved."
        ),
        "rejected-without-evaluation": (
            "Every generated candidate was rejected by validation, so no candidate "
            "was evaluated. This run is not optimization evidence."
        ),
        "interrupted-or-uncertain": (
            "The run stopped before completion. Results are partial and are not "
            "optimization evidence."
        ),
        "no-candidates": "No candidate was generated before the run stopped.",
        "baseline-unavailable": (
            "The baseline could not be measured, so no candidate was generated "
            "and nothing was compared. This run is not optimization evidence."
        ),
    }[outcome]
    preserved = None
    if report.recommendation != "recommend":
        if not evaluated_any:
            preserved = (
                "No valid candidate was evaluated, so there is nothing to compare "
                "with the baseline."
            )
        else:
            preserved = (
                "The selection policy kept the baseline: "
                + report.selection.reason
                + "."
            )
    steps: list[str] = []
    baseline_errors = sorted(
        {row.error_code for row in report.baseline.case_results if row.error_code}
    )
    for code in baseline_errors:
        known = provider_error(code)
        steps.append(
            f"Baseline error {code}: " + (known[1] if known else "check the receipt.")
        )
    if outcome == "baseline-unavailable" and not baseline_errors:
        steps.append(
            "Review the baseline results and limitations in this report to see "
            "why no case was measured."
        )
    if outcome == "recommended-awaiting-held-out":
        steps.append("Approve a separate held-out evaluation of the candidate.")
    for reference in held_out:
        steps.append(
            f"Held-out evaluation {reference.evaluation_id} reported "
            f"{reference.outcome}"
            + (
                " on first use of its dataset."
                if reference.independence == "first-use"
                else " on a previously used dataset, so it is not independent."
            )
            + " Another held-out run on the same dataset would not be independent."
        )
    for item in rows:
        if item.next_step and item.next_step not in steps:
            steps.append(item.next_step)
    if outcome == "evaluated-not-recommended":
        steps.extend(step for step in _evaluated_steps(report) if step not in steps)
    if outcome == "interrupted-or-uncertain":
        steps.append(
            "Reconcile any uncertain dispatch with the provider's usage console "
            "before starting another run."
        )
    return OptimizationDiagnosis(
        plan_sha256=report.plan_sha256,
        report_sha256=report.digest,
        protocol=plan.protocol,
        allowed_operations=plan.draft.allowed_operations,
        outcome=outcome,
        summary=summary,
        stopping_reason=report.stopping_reason,
        stopping_explanation=_STOPS.get(report.stopping_reason, ""),
        baseline_preserved_reason=preserved,
        baseline_errors=tuple(baseline_errors),
        candidates=tuple(rows),
        next_steps=tuple(steps),
        held_out=held_out,
    )

# Experiment 001-B · Comparative prompt optimization

**Draft for owner review.** The [Stage A and Stage B approval packets](EXECUTION_PLANS.md) refine this design and supply the proposed primary comparator, current budget and final selection rule. No comparative BANKING77 experiment has run.

## Question and hypotheses

Can AOLAB deliver competitive inference efficiency while preserving classification quality under comparable optimization budgets? The primary contrast is AOLAB iterative versus single-round generate-and-select. Require accuracy non-inferiority at an absolute margin of **5 percentage points**, with output reliability meeting the frozen floor (proposed 99%). Then test for lower mean paired inference cost. The original baseline, manual, random and GEPA arms enter the secondary analysis. See the [refined statistical design](EXECUTION_PLANS.md#frozen-comparison-design) and [Research foundations](../../RESEARCH_FOUNDATIONS.md).

## Dataset options and sample size

Use the BANKING77 snapshot at PolyAI commit `57ec275d8078af65b7731c2a98be812d844a6d6b`, verified against the three SHA-256 pins in the [pilot protocol](../banking77-pilot/PROTOCOL.md). The raw source contains 10,003 train rows, 3,080 test rows and 77 labels. Apply the pilot's e-mail, URL, long digit and handle screen to both distributions. Normalize by case-folding, replacing punctuation with spaces and collapsing whitespace. Drop within-split label conflicts and duplicate normalized text. Keep official test cases out of development by excluding normalized train/test overlaps. Exclude both pilot samples by source row and normalized identity from either new pool, including all 60 previously evaluated cases. Retain unpublished source rows, labels, salted case identifiers and digests with the evaluator custodian. Publish aggregate counts and protocol evidence without text.

| Scope | Eligible development pool | Eligible fresh held-out pool | Implication |
| --- | ---: | ---: | --- |
| A · Same six intents | 595, smallest class 77 | 180, exactly 30 per class | Use all 180 if the owner accepts limited power. The original prompt can remain byte-identical. |
| B · All 77 intents | 9,911, smallest class 35 | 3,014, smallest class 30 | A new baseline must enumerate and distinguish all 77 canonical labels. Freeze it independently before viewing test inputs or scores. |

Use deterministic per-class sampling from source-row order with separately committed development and hold-out seeds. The custodian seals the held-out seed and split before optimization. The analysis below plans a *single* paired finalist contrast at true difference zero. Cases are the statistical units. With discordance `q = P(A correct, B wrong) + P(A wrong, B correct)`, one-sided alpha .025, 80% power, and margin .05, approximate `n = ceil(q × (1.959964 + .841621)^2 / .05^2)`. As a conservative planning sensitivity for two primary tests, alpha .0125 uses 2.241403 in place of 1.959964.

| Assumed discordance | Single contrast | Two-test conservative sensitivity |
| ---: | ---: | ---: |
| 5% | 157 | 191 |
| 10% | 314 | 381 |
| 15% | 471 | 571 |
| 20% | 628 | 761 |

Pilot discordance was 2/60 and is too imprecise to drive planning. A's 180 cases support 80% power only near the optimistic end, roughly 5.7% discordance under the approximation. Recommend **B with 770 cases (10 per intent)** as a provisional design for the 20% sensitivity, with macro-weighted accuracy as the primary estimand under equal quotas. Use a predeclared stratified power simulation with plausible class effects and run variability before approving the sample. Use A as exploratory unless the owner can justify the discordance and power assumptions or add an independently sourced, compatible test set. Preserve the margin regardless of product limits. Repeating an inference or optimizer on the same case does not add an independent case.

## Arms and search controls

1. **Original baseline.** Freeze its exact bytes. For scope B this is the independently authored 77-class seed prompt.
2. **Human compression.** Freeze before held-out access. The human receives the same instructions and approved development summaries, with time and revisions logged separately.
3. **Single-round generate-and-select.** Produce a fixed proposal batch from the baseline without candidate feedback. Score the frozen batch using the common evaluator and budget.
4. **Seeded random search.** Draw without replacement from a frozen space of edits to redundant instructions, order, formatting and retained distinctions. Record space, seed, proposal rank, duplicates and invalids. Treat this finite-space result as conditional on that space.
5. **GEPA.** Pin the real implementation and use its reflection and Pareto semantics. Permit only approved development information. A trace-rich arm has a different information condition and needs a separate sensitivity comparison.
6. **AOLAB.** Use the existing provider optimizer with prompt-only changes and its frozen selection gates. Keep operation restrictions and version fixed.

All methods start with the same baseline, canonical labels, output schema, classifier model, frozen development cases and scoring. Keep case text and labels in the development evaluator for the primary information condition. Pass bounded aggregate scores and anonymous case-level error categories only if every automated arm is permitted the same information. Approve GEPA's feedback adaptation before treating the arm as comparable. Hold classifier snapshot, endpoint/protocol, output cap, reasoning, retry policy and sampling settings fixed. Use the same generator snapshot for proposals and reflection wherever supported, and record provider defaults when controls are unavailable. Pin each model and pricing revision before dispatch. Treat any model substitution as a protocol deviation.

The [approval packets](EXECUTION_PLANS.md) propose a common three-proposal ceiling, explicit generation/reflection and evaluation caps, and one predesignated development run per method for the confirmatory panel. Preserve invalid and duplicate proposals and their proposer spend. Record human time separately from provider costs.

## Held-out evaluation and analysis

Seal all finalists, resource approvals and the full paired schedule first. Use a seeded case permutation and rotate arm order within cases, with equal coverage. The evaluation worker alone needs held-out input and expected labels. Release reports after the frozen schedule terminates. Use fresh datasets for future tuning or confirmation. Define cancellation, uncertain dispatch and budget exhaustion as incomplete. Report paired complete intersections descriptively with denominators and missingness by arm. Confirmatory decisions require full planned coverage. A settled timeout, execution failure, missing answer or invalid label counts as incorrect. Report validity separately.

Report accuracy, macro precision/recall/F1 and per-class precision/recall/F1 over the frozen class taxonomy with zero score for undefined per-class metrics. Include an invalid/missing prediction column in the confusion matrix and distinguish invalid labels from failed execution. Keep only canonical prediction and case identity where retention is permitted. Report input/output totals and missingness, cached input and reasoning output as subdivisions, p50/p95 latency (including the failure policy and coverage), and cost per attempt and successful output. Report generation/reflection/evaluation calls, tool calls, time, candidate states, and reserve/settle/uncertain spend separately.

Use a paired score interval for accuracy differences (prespecify Newcombe method 10 or a validated stratified equivalent) and exact McNemar tests for paired superiority against equality, when appropriate. Non-inferiority requires the lower one-sided bound above −.05. Equivalence needs both predeclared bounds. Use paired stratified case bootstrap intervals for macro F1 and inference cost and a prespecified nested run/case bootstrap for the secondary panel. Apply a hierarchical primary test (quality gate, then savings) and Holm adjustment for the named secondary comparator family. Report unadjusted estimates and intervals alongside adjusted decisions. Track run failures and inconclusive results in the immutable outputs.

## Scheduling and expenditure

Use the [separate pilot and confirmatory envelopes](EXECUTION_PLANS.md#financial-worksheet-for-both-stages). The native modes measure a baseline inside each automated run, so request counts include those calls. Stage A proposes at most 297 inference requests; Stage B proposes at most 7,545. Model and connection ceilings must independently accommodate the actual approved schedule.

For each model and phase, sum measured token categories at the frozen tariff. Count cache hits and reasoning as subdivisions, using non-overlapping rates. Reserve each dispatch using the existing worst-case bound and count ambiguous dispatches at the reserved amount until reconciled. Quote by phase before approval. Break-even requests equal `ceil(incremental optimization overhead / positive paired per-inference savings)`. Also report the version including validation cost. With nonpositive savings or unmeasured overhead, report no defensible break-even.

## Engineering sequence and approval decisions

- Add immutable finalists, plan/approval separation and a common multi-arm report. Preserve historical v1 plans and report digests.
- Current bounds include 32 development cases, 100 requests per study, 12 candidates and 400 requests per optimization, 64 evaluation cases and 400 requests per legacy hold-out, and 1,000 cases per published dataset asset. Freeze an explicit deterministic larger schedule with per-attempt receipts and a single experiment resource ceiling. Preserve project and connection quota checks. Verify completeness across batches.
- Reuse the gateway and ledger for every generation, reflection and evaluation request. Approve separately scoped held-out execution and keep dataset custody out of generation endpoints. Use stable IDs and never retry uncertain dispatch automatically.
- Record additive, versioned label and token observations, and analyze verified paired outputs independently. Use the pinned GEPA adapter and run the live feasibility checks under their own approval before freezing confirmation.
- Owner decisions before live execution include scope and sample size, model snapshots and price evidence, the human and GEPA information policies, selection gates, statistical contrasts, run and candidate limits, data transmission and retention, and monetary ceilings.

Public benchmark contamination, sparse classes, model drift, human effort, and differences in search-space expressivity remain validity risks. Keep all protocol deviations visible. Synthetic runs can validate the infrastructure and outcome handling.

# Experiment 001-B · Pilot and confirmatory approval packets

**Status: proposals for owner approval.** These packets authorize no provider use. The pilot and confirmation use separate datasets, approvals and conclusions. Fixture results are engineering evidence.

## Frozen comparison design

The primary comparison is **AOLAB iterative versus single-round generate-and-select**. Both methods use an LLM to write prompts. The contrast estimates the effect of development-guided iteration under comparable search ceilings.

First test whether AOLAB accuracy is non-inferior by an absolute **5 percentage points**. If the one-sided 97.5% paired lower bound exceeds −.05, test whether AOLAB has lower mean paired per-attempt inference cost. Use the paired class-stratified confidence interval and predeclare the cost test at one-sided .025. Report the two gates separately. If either is inconclusive, report uncertainty. Baseline, manual, random and GEPA contrasts are secondary. Apply Holm within each named secondary outcome family and publish unadjusted estimates and intervals. An exact McNemar equality test answers a different question from non-inferiority. The dashboard's descriptive Holm-adjusted McNemar values do not implement the full protocol.

Use canonical exact-match labels and class-balanced sampling. Settled timeouts, missing answers, invalid labels and execution failures count as incorrect in the accuracy denominator. Report structural reliability, canonical-label reliability, failure, missing telemetry and incomplete coverage separately. Charge known expenses even on failures and retain worst-case amounts for unresolved attempts. Confirmatory decisions require full paired planned coverage. Keep the missingness and partial intersections in the report.

Automated arms share at most **three proposal slots** and **four full development passes worth of actual case evaluations**, including their baseline. Freeze the same permitted prompt changes, classifier and canonical labels. The primary condition exposes opaque development case IDs and scores and strips development text, gold and raw outputs from generator messages. GEPA partitions each approved development fold into disjoint internal training and validation subsets. Its Pareto search can re-evaluate subsets and use case-level scores. AOLAB can use development summaries and case-level result flags. Record these differences, plus software versions, exact prompts, seed, criteria, complete phase metrics and invalid proposals. A cached receipt does not count as another provider call. Optimize and finalize the proposed prompt using development only. If a method abstains or its finalist fails the frozen quality and reliability gate, carry the original baseline under that method's provenance and record the reason.

Estimate optimization variability with five independent seeded development runs under Stage B, using the same folds and a predeclared seed wherever the method supports one. Predeclare **run 1** as the primary finalist source for each method, with its frozen development selection rule. Runs 2–5 characterize variability on development folds only. This avoids comparing development scores from different label mixtures and picking an unusually favorable run. Evaluate exactly one finalist per method in the confirmatory pool. If run 1 is inconclusive, apply the predeclared baseline fallback without choosing another run. Use one inference repetition per case in the primary panel. A separately budgeted sensitivity with repeated inference on a predeclared subset should use paired case-cluster resampling. Replicates of the same case do not increase independent sample size. Fix model snapshots, prices, observed provider defaults, answer schema and output cap across methods; log any deviations and pause on model substitution.

For evaluation-count matching, freeze a common evaluation ceiling, track realized calls and disclose underuse. Allow at most three generation calls each for AOLAB and single-round, zero for random and up to three reflection calls for GEPA. Run an expenditure-matched sensitivity only with separately approved budgets, replacing the shared evaluation ceiling as the matching criterion with a shared monetary cap while maintaining individual safety ceilings. Equal cost and equal evaluation count are different estimands.

## Stage A · Live engineering and feasibility pilot

Use the original six BANKING77 intents with **12 development cases** (two per label) and **12 independent pilot evaluation cases** (two per label), excluding the original pilot's rows and all reserved confirmatory cases. Draw the new development and pilot cases from the eligible official train pool and de-duplicate them against the entire proposed test pool. Enroll one optimization run and one inference repetition per case, six finalists. The original seed and manual prompt are pre-frozen references. Collect actual latency, quality, provider usage, reflection admission, conservative accounting and stop behavior. Treat every estimate as feasibility evidence, including compatibility failures, refusals and anomalies.

| Component | Maximum calls |
| --- | ---: |
| Baseline and manual development reference measurements | 2 × 12 = 24 |
| Four automated methods' development evaluations, seed included | 4 × 4 × 12 = 192 |
| Generation, single-round and AOLAB | 3 + 3 = 6 |
| GEPA reflection | 3 |
| Independent pilot evaluation | 6 × 12 × 1 = 72 |
| **Maximum provider inference requests and model calls** | **297 each** |

Allow zero tool calls and zero automatic retries. Any discovery request is separate operational traffic and needs separate approval. Stage A must pass admission, receipt, no-duplicate and cost-transcription checks before confirming any larger live plan.

The one-hour deadline applies to each approved job. Run the 24-request reference study and four separately approved native searches before freezing the finalist panel. The busiest search admits at most 51 requests. Give the 72-request held-out job its own later approval window after finalist review. Each job dispatches sequentially. With a gateway call timeout of at most 30 seconds, the transport time ceilings are 12 minutes for references, 25.5 minutes for the busiest search and 36 minutes for the held-out job. The held-out window then has up to 24 minutes for queueing, local processing and recovery when the full hour is available. The gateway also limits each request to the remaining deadline. Recheck the exact time left, model timeouts and quota when approving or resuming a job. A single hour for all 297 calls would require an average below 12.12 seconds per request including overhead.

Stage A passed a synthetic acceptance run with the 297-request project ceiling, the four native search envelopes and all 72 held-out attempts. The jobs shared a deadline set 59 minutes ahead, and the held-out job resumed under its original approval without duplicate dispatch. This verifies the engineering path and deadline admission. Live completion and usable provider latency remain feasibility measurements, subject to owner approval and provider preflight.

## Stage B · 77-intent confirmatory proposal

Use a newly authored frozen **77-label baseline**, with no access to the held-out texts. Propose five matched development folds of **32 fresh train cases maximum per run**, with one case per selected intent per fold. Use seeded coverage rotation over the 77 labels so the union covers the taxonomy, avoid reusing case texts, and predeclare fold 1. This is coverage across runs, not 77-label coverage inside any individual optimization run. Record this limitation. Each fold uses a registered matching suite; check registry setup on synthetic data before launch. The task is still 77-way classification for every fold. Freeze a disjoint 2:1 GEPA internal development split within each fold. Proposed generation cap is three per generator method and three GEPA reflections per run. Further work is needed if the owner requires one development run spanning every class.

**Recommendation: 770 independent confirmatory cases, ten per class**, drawn without replacement from the eligible official test pool. Dedupe normalized text within and across splits and exclude the original pilot and Stage A identities. For planning with a true zero accuracy difference, discordance q and margin .05, approximate `n = ceil(q × (z_alpha + z_power)^2 / .05^2)`. Power sensitivity:

| Paired discordance | 80% power, one-sided .025 | 90% power, one-sided .025 | 80% power, one-sided .0125 |
| ---: | ---: | ---: | ---: |
| .05 | 157 | 211 | 191 |
| .10 | 314 | 421 | 381 |
| .15 | 471 | 631 | 571 |
| .20 | 628 | 841 | 761 |

770 is a reasonable 80% first-contrast starting point under q ≤ .20 and zero true loss. A true −2-point effect leaves a 3-percentage-point gap to the 5-point margin; the .20 discordance row then requires roughly 1,745 cases at 80% power and .025. At 90% power and q=.20, at least 847 cases preserve equal quotas (11 per label). Simulate paired, class-stratified coverage and power using blinded feasibility discordance and plausible optimization variability before final owner approval. The sample does not automatically power all secondary arms, equivalence claims or class-specific effects. The six-class pool permits 180 fresh cases, insufficient at moderate discordance. [Verified pool and original design](PROTOCOL_DRAFT.md)

| Component | Maximum calls |
| --- | ---: |
| Development reference measurements | 5 × 2 × 32 = 320 |
| Four automated methods' development evaluations, seed included | 5 × 4 × 4 × 32 = 2,560 |
| Generation, single-round and AOLAB | 5 × (3 + 3) = 30 |
| GEPA reflection | 5 × 3 = 15 |
| Confirmatory evaluation | 6 × 770 × 1 = 4,620 |
| **Maximum provider inference requests and model calls** | **7,545 each** |

These ceilings include classifier seed calls in the search budgets. They exclude model discovery and the optional inference repetition sensitivity. Candidate caps and phase ceilings may stop a method before it reaches the envelope. Reserve 39 deterministic held-out batches of at most 20 paired cases (120 requests), using one common held-out approval and capacity check. The current worker executes all 4,620 held-out requests sequentially, so a one-hour approval requires average end-to-end time below 0.78 seconds per request with no headroom. Batching checkpoints progress under the same deadline. It does not extend an expired approval. Project the whole schedule with conservative Stage A latency and reserve operational headroom before approving Stage B. If it cannot fit, defer live confirmation until an explicitly governed extension or approved resumable windows are available. Keep the 770-case design and record any deadline interruption as incomplete.

## Financial worksheet for both stages

Let `C`, `G` and `R` be the phase-specific call ceilings for classifier, generator and reflector. For each phase p, expected measured spend is `n_p × Σ(mean_tokens_p,category × rate_p,category / 1e6)`. Sum phase spends. Rates must be mutually exclusive for cached, cache-write and ordinary input. Reasoning tokens must not be added again when billed inside output tokens. Use blinded pilot measurements and a latency quantile, not fixture token rates.

For illustration only, at USD 0.10/M input and output tokens across phases, assume a classifier uses 350 input and 10 output tokens, while each generation and reflection uses 1,000 input and 250 output tokens. Stage A projects `288 × .000036 + 9 × .000125 = USD .011493`. Stage B projects `7,500 × .000036 + 45 × .000125 = USD .275625`. These are workload illustrations rather than verified tariff quotes.

For worst-case approval, sum the **actual gateway reservations from preflight** for all frozen classifier attempts and the compatible configured bounds for each adaptive phase. The illustrative rate with 8,192 ordinary input and 64 output reserved for every classifier request, and 8,192 input and 512 output reserved for proposer calls, gives Stage A `288 × .0008256 + 9 × .0008704 = USD .2456064` and Stage B `7,500 × .0008256 + 45 × .0008704 = USD 6.231168`. Replace these terms with frozen provider rate and capacity records. Larger context ceilings, unresolved calls and project or connection quotas can dominate. Abort before approval if the actual preflight exceeds any phase or aggregate limit.

## Owner decisions

Approve scope, independently sealed dataset identities, classifiers and proposer models, tariffs, phase caps, retransmission policy, timeout, the final inferential plan and custody. Approve Stage A separately. Freeze and approve Stage B after Stage A validation, with no transfer of pilot cases into the confirmatory cohort.

# Research experiment 001: BANKING77 six-class pilot, results

**Verdict.** On these 60 held-out cases, AOLAB's recommended candidate kept accuracy equal to the baseline (55/60 each) and used **49.4% fewer tokens at 49.4% lower cost**. Reliability was 100% in both arms.

Equal accuracy is an *observed* preservation, not a proven one. The paired 95% interval for the accuracy difference is −7.4 to +7.4 percentage points. That is wider than the pre-specified non-inferiority margin of −5 points, so **non-inferiority is not established**. Latency did not improve.

These findings cover one small model, six intents and 90 cases. They do not extend to the full BANKING77 benchmark or to other models.

- **Protocol.** [PROTOCOL.md](PROTOCOL.md) was frozen and committed before the first paid request. The commit is in the private development history, which this repository does not include, so readers cannot check that timing here. The protocol text is published unchanged.
- **Run dates.** The paid runs took place on 2026-12-06 between 22:19 and 22:32 UTC, in a new isolated `research` workspace. That workspace was deleted on 2026-12-07, after the evidence was exported.
- **Evidence.** All figures come from AOLAB's verified reports in [`evidence/`](evidence/), analysed by [analyze.py](analyze.py) as pre-specified in [`evidence/results.json`](evidence/results.json).

## 1. Hypothesis

H1 (protocol section 1): an AOLAB-recommended candidate (a) uses fewer input tokens and costs less per request, and (b) keeps held-out accuracy within −5 percentage points, with 100% reliability.

**Outcome:**

- **Part (a) is supported.**
- **Part (b) is observed but not established.** The point difference is 0, and the interval's lower bound is −7.4 percentage points.

## 2. Dataset and sample

BANKING77 (PolyAI), CC BY 4.0, pinned at commit `57ec275d`. Six labels; seed 42.

| Item | Value |
| --- | --- |
| Development cases | 30 (5 per label), from the official train split |
| Held-out cases | 60 (10 per label), from the official test split |
| Screened out | 0 rows |
| Train duplicates removed | 3 within the split and 3 that duplicated test rows |

Counts, digests and the per-case manifest (no text) are in [PROTOCOL.md](PROTOCOL.md) and [manifest.json](manifest.json).

**Where the data went.** AOLAB recorded both datasets as `public-labelled`, with the source declaration. Its plans pinned that origin, and Experiment Memory shows it. The generator received only aggregate development metrics and case identifiers, never case text from either split.

## 3. Configuration

**Shared settings.** Mistral `ministral-3b-2512` served as both classifier and generator, with the same settings throughout. No temperature or reasoning parameter was sent. Output used strict `json_schema` with `{"answer": string}`.

| | Baseline | Generator |
| --- | --- | --- |
| Prompt | The frozen system prompt in protocol section 4 (1,561 characters) | Protocol section 5 (520 characters) |
| Output limit | 64 tokens | 1,024 tokens |
| Output form | Text answer | Proposal object |

**Optimization run:**

- 3 iterations, 1 candidate per iteration;
- allowed operations: `revise-instructions` and `compress-prompt`;
- selection profile `quality-first`, with gates of development accuracy ≥ 0.9 and reliability = 1.0;
- no retries.

**Evaluator.** AOLAB's default exact-match comparison of the answer object.

## 4. Candidates (all three are reported)

The generator chose `compress-prompt` in every iteration. All three proposals were valid and evaluated, and none was rejected.

| Candidate | Prompt characters | Development accuracy | Reliability | Tokens (input + output) | Cost (USD) | Mean latency | AOLAB decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 1,561 | 30/30 | 100% | 11,100 (10,800 + 300) | 0.0011100 | 372.9 ms | – |
| cand-1 | 780 | 30/30 | 100% | 6,480 (6,180 + 300) | 0.0006480 | 376.6 ms | Not recommended: lower priority |
| cand-2 | 666 | 30/30 | 100% | 5,640 (5,340 + 300) | 0.0005640 | 446.1 ms | Not recommended: dominated |
| **cand-3** | **640** | **30/30** | **100%** | **5,610 (5,310 + 300)** | **0.0005610** | **429.3 ms** | **Recommended** (`policy-improvement`) |

**Per class.** Every arm was correct on 5/5 in every class.

**Prompt texts.** [`evidence/optimization-report.json`](evidence/optimization-report.json) holds the exact text of every candidate. The recommended prompt (cand-3) is:

```text
Classify customer messages into one of these six intents:

**change_pin**: PIN change/set/reset requests.
**pin_blocked**: Card PIN locked/unblocked.
**passcode_forgotten**: App login passcode forgotten/reset.
**lost_or_stolen_card**: Physical card loss/theft or reporting.
**compromised_card**: Suspected unauthorized card use (customer retains card).
**lost_or_stolen_phone**: Lost/stolen phone with banking app.

**Key Distinctions**:
- Blocked PIN ≠ change_pin.
- App passcode ≠ card PIN.
- Lost/stolen card ≠ compromised_card.
- Lost/stolen phone ≠ card issues.

Output: `{"answer": <exactly one label>}` (lowercase, underscores only).
```

**Generator rationale error.** cand-3's rationale calls the incumbent prompt "580 chars". It was 666. The rationale is the generator's free text and is wrong; AOLAB measured the actual prompts.

**Development ceiling.** The baseline was already at 100% on development, so development accuracy could not separate the arms. The selection rested on tokens and cost.

## 5. Held-out evaluation (60 cases, paired, rotated order, first use)

| Measure | Baseline | cand-3 |
| --- | --- | --- |
| Accuracy | 55/60 = 91.7% (Wilson 95%: 81.9–96.4%) | 55/60 = 91.7% (81.9–96.4%) |
| Valid output (reliability) | 60/60 (100%) | 60/60 (100%) |
| `change_pin` / `passcode_forgotten` / `lost_or_stolen_card` | 10/10 · 10/10 · 10/10 | 10/10 · 10/10 · 10/10 |
| `compromised_card` / `lost_or_stolen_phone` / `pin_blocked` | 8/10 · 8/10 · 9/10 | 8/10 · 9/10 · 8/10 |
| Total tokens | 22,225 (mean 370.4 per request) | 11,246 (mean 187.4) |
| Measured cost (USD) | 0.0022225 | 0.0011246 |
| Latency: median, p95, mean | 313.3 ms, 800.6 ms, 417.6 ms | 336.5 ms, 893.8 ms, 405.3 ms |

### Paired comparison

| Measure | Value |
| --- | --- |
| Both correct | 54 |
| Only the candidate correct | 1 |
| Only the baseline correct | 1 |
| Both wrong | 4 |
| Difference (candidate − baseline) | 0.0 percentage points |
| Newcombe 95% interval (method 10) | −7.4 to +7.4 percentage points |
| Exact McNemar p | 1.0 |
| Non-inferiority at −5 points | **not established** |

**AOLAB's verdict.** AOLAB reported the held-out evaluation as `supported` (`held-out-policy-improvement`), with 1 improvement, 1 regression and 58 ties. Under its quality-first policy that means "equal quality, fewer tokens". It does not claim higher accuracy. Nothing was promoted.

**Missing metrics.** The held-out report records total tokens per request, not an input/output split. Predicted labels are not retained, so per-class accuracy is the only error breakdown: there is no confusion matrix, no macro F1 and no invalid-label count (protocol section 6).

## 6. Economics and overhead

All costs are measured ledger amounts at Mistral's list price of USD 0.10 per 1M input and output tokens.

| Phase | Requests | USD |
| --- | --- | --- |
| Development baseline | 30 | 0.0011100 |
| Candidate generation | 3 | 0.0006901 |
| Candidate development evaluation | 90 | 0.0017730 |
| **Optimization total** | **123** | **0.0035731** |
| Held-out baseline | 60 | 0.0022225 |
| Held-out candidate | 60 | 0.0011246 |
| **Held-out total** | **120** | **0.0033471** |
| **Experiment total** | **243** | **0.0069202** |

**Per-request saving.** On held-out, the saving is 0.0000370417 − 0.0000187433 = **USD 0.0000182983 per classification**, which is USD 18.30 per million classifications at this price.

**Break-even:**

| Overhead counted | Classifications to recover it |
| --- | --- |
| Optimization run only | **196** |
| Optimization and held-out validation | **379** |

**The saving comes from input tokens.** Output stayed at 10 tokens per answer. On development, input fell from 360 to 177 tokens per request, counting the system prompt and the message together. Absolute amounts are tiny because the model is cheap, but the relative saving is what transfers to higher prices. Latency did not improve and is noisy at this scale.

## 7. Statistical and validity limitations

- **Sample size.** 60 held-out cases (10 per class). A one-case change moves accuracy by 1.7 points. The interval cannot rule out a loss of up to about 7 points.
- **Development ceiling.** The baseline scored 30/30, so the development gate could not discriminate between candidates on accuracy.
- **Contamination.** BANKING77 has been public since 2020 and is probably in the model's training data. This may inflate absolute accuracy in both arms.
- **Scope.** One provider model, one run and one repetition, with the provider's default sampling. Repeated runs may differ.
- **Narrow task.** Six of 77 intents, chosen in the protocol for their known confusability. Nothing is claimed about the full benchmark or about state of the art.

## 8. Expenditure and authorization

| Item | Used | Authorized |
| --- | --- | --- |
| Paid inference requests | 243 | 243 |
| Model calls | 243 | 243 |
| Tool calls | 0 | 0 |
| Optimization spend | USD 0.0035731 | ceiling USD 3.40 (worst-case reservation USD 3.2254464) |
| Held-out spend | USD 0.0033471 | ceiling USD 3.30 (reservation USD 3.146496) |
| Total spend | USD 0.0069202 | USD 7.00 |

- **No anomalies.** There were no uncertain dispatches, refusals, retries or extra smoke tests.
- **Other provider traffic.** Model discovery made one authenticated model-list request, which is not inference.
- **Plan integrity.** Each plan digest matched the approved digest. Both reports show `integrity: verified` in research history (`c5e1031a…` for the optimization plan and `62b854c1…` for the held-out plan).

## 9. Screenshots

The [`screenshots/`](screenshots/) folder holds two real views of the live workspace, captured before cleanup. They show no key or case text.

| Screenshot | View |
| --- | --- |
| `02` | Optimization report |
| `03` | Held-out report |

**Correction.** Screenshot `02` shows the headline label of the build used for the run: "Improved on development and held-out cases". That label was inaccurate. Accuracy was equal; only tokens and cost improved. Later builds state the measured outcome, here "Equal held-out accuracy with fewer tokens", and explain that "supported" is a selection-policy outcome, not a statistical test. The screenshot is published unaltered because the workspace no longer exists.

## 10. Reproduction

1. Regenerate the datasets as described in protocol section 11, and check their digests.
2. In a new `research` workspace, register the Mistral connection, prices and profiles, the two strategies, the two datasets with their `source`, the exact-match evaluator, the task, the suite (`public_dataset_use`) and the generation task.
3. Preflight, approve and run the optimization with the settings in section 3.
4. Run the held-out evaluation of the recommended candidate.
5. Export the reports and plans, then run `python -I analyze.py EVIDENCE_DIR`.

Live results can vary from run to run.

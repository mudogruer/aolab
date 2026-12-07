# Research experiment 001: BANKING77 six-class pilot, frozen protocol

**Status: frozen before any paid inference.** This file was written and committed before the first live provider request. Nothing below changes after results are observed. Any deviation is reported in the results as a deviation, never edited into this protocol.

Frozen on 2026-12-06, on branch `feature/final-capability-completion`.

## 1. Research question and hypothesis

**Question.** Can AI-assisted prompt optimization reduce inference cost and token consumption while preserving semantic classification accuracy and reliability?

**Hypothesis H1.** On six BANKING77 intents with Mistral `ministral-3b-2512`, AOLAB's bounded optimizer finds a candidate prompt that meets the development gates. On the independent held-out cases, that candidate:

- (a) uses fewer input tokens and costs less per classification request than the baseline; and
- (b) keeps held-out accuracy within the pre-specified non-inferiority margin (section 10), with 100% output reliability.

**Null outcomes count as results.** These are reported exactly as observed:

- AOLAB recommends no candidate, so the baseline is preserved.
- A recommended candidate does not save tokens.
- A recommended candidate loses accuracy on the held-out cases.

## 2. Dataset

| Item | Value |
| --- | --- |
| Dataset | BANKING77, PolyAI |
| Source | https://github.com/PolyAI-LDN/task-specific-datasets, folder `banking_data/` |
| Pinned revision | commit `57ec275d8078af65b7731c2a98be812d844a6d6b` |
| `train.csv` SHA-256 | `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b` (10,003 rows) |
| `test.csv` SHA-256 | `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d` (3,080 rows) |
| `categories.json` SHA-256 | `53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63` (77 labels) |
| License | CC BY 4.0. Checked on 2026-12-06 against the repository's LICENSE file and against the Hugging Face card `PolyAI/banking77` (revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`, `cc-by-4.0`) |
| Attribution | Casanueva, I., Temčinas, T., Gerz, D., Henderson, M. and Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders.* arXiv:2003.04807. The citation was checked against the repository README and the arXiv listing |
| Data use | An exploratory six-class pilot. The cases are customer-service queries released for research. They are sent only to the approved provider model, through AOLAB's protected runtime |

**Git blob checks.** The Git blob identifiers of the three files match the GitHub tree at the pinned commit.

**AOLAB records.** AOLAB records the dataset as `public-labelled` with this source declaration. It is never recorded as synthetic. The execution evidence label, measured provider, is separate from dataset origin.

### Labels

There are six canonical labels, unchanged from `categories.json`:

- `change_pin`
- `pin_blocked`
- `passcode_forgotten`
- `lost_or_stolen_card`
- `compromised_card`
- `lost_or_stolen_phone`

### Sampling

`sample_banking77.py` performs the sampling deterministically, using only the standard library:

1. **Verify the inputs.** Check the pinned SHA-256 of all three files and the six labels against the 77-label list.
2. **Screen.** Drop any text that matches an e-mail address, a URL, a run of four or more digits, or an `@` handle. The rule is deliberately broad, to exclude anything that could carry an account or personal identifier.
3. **Deduplicate within each split.** The normalized form is case-folded, with non-word characters turned into spaces and whitespace collapsed. Keep the first occurrence of each normalized text. Drop every text whose normalized form carries two labels.
4. **Deduplicate across splits.** Remove any training text whose normalized form appears in the eligible test pool.
5. **Sample** with `random.Random(42)`:
   - first, 5 development cases per label from the official **train** split;
   - then, 10 held-out cases per label from the official **test** split, label by label in the order above;
   - then shuffle each split and number the cases `dev-01`…`dev-30` and `ho-01`…`ho-60`. Identifiers carry no label.

Two independent runs produced byte-identical outputs. The counts were:

| Count | Train | Test |
| --- | --- | --- |
| Screened out (all four rules) | 0 | 0 |
| Duplicates within the split | 3 | 0 |
| Label conflicts | 0 | 0 |
| Removed as duplicates of test texts | 3 | – |
| Eligible: `change_pin` / `pin_blocked` / `passcode_forgotten` | 120 / 113 / 104 | 40 / 40 / 40 |
| Eligible: `lost_or_stolen_card` / `compromised_card` / `lost_or_stolen_phone` | 82 / 85 / 121 | 40 / 40 / 40 |
| Sampled | 30 (development) | 60 (held-out) |

### Frozen datasets

These are the AOLAB dataset definitions, with case text and the source declaration:

| File | SHA-256 |
| --- | --- |
| `development.json` | `f635953b1dafd55fa8ad5e30e3d34be0a1275708d5b944cc4ffbc0d76e44e9c2` |
| `held-out.json` | `dbd294d2b705d4ed18963112ca173c07852729726da3fb93b9f0f4eb364016ec` |
| `manifest.json` (committed) | `81b4da7d98449bcb4ec180602828139d17c450ab45015dc3b328b4d2c3d7de7b` |

The two files stay outside Git and can be regenerated from the pinned source. `manifest.json`, in this folder, records:

- each case's identity, split, label, source file, source row and text digest;
- all of the counts above;
- no case text.

### Isolation

- Held-out cases are published as a separate dataset and used only by AOLAB's held-out evaluation, after the optimization has finished.
- The candidate generator never receives case text from either split. AOLAB sends it only aggregate development metrics and development case identifiers.
- Nobody read the held-out case text while writing this protocol or the baseline prompt.

### Contamination

BANKING77 has been public since 2020. It is probably in the pretraining data of current models, including the one tested. Absolute accuracy may therefore be inflated. Both arms share this exposure, so the paired comparison is less affected than the absolute levels are. No claim is made about performance on unseen data or on the full 77-label benchmark.

## 3. Model

Mistral `ministral-3b-2512` serves as both the classifier and the candidate generator. The identity is a snapshot, and AOLAB discovery must confirm it before any inference.

These facts come from the Mistral documentation, read on 2026-12-06:

- [model page](https://docs.mistral.ai/models/ministral-3-3b-25-12)
- [pricing](https://docs.mistral.ai/inference/pricing)

| Item | Value |
| --- | --- |
| Status | Generally available; alias `ministral-3b-latest`; no deprecation date published |
| Price | USD 0.10 per 1M input tokens and USD 0.10 per 1M output tokens |
| Cached input | No cached-input price is published, so cached input is billed as ordinary input |
| Batch | No batch price is published, and batch is not used |
| Context | 256K. Whether input and output share one window is not stated, so AOLAB uses the conservative combined bound of 262,144 tokens |
| Structured output | Supported. AOLAB sends strict `json_schema` |
| Reasoning | No reasoning parameter; none is sent |

**Settings.** The classifier and generator settings are identical for the baseline and every candidate. AOLAB does not send a temperature, so the provider default applies. Repeated calls can therefore differ: this is a source of noise and is disclosed.

## 4. Baseline classifier (frozen)

The baseline uses AOLAB's text-answer contract `provider-answer-v1`:

- The system prompt is the text below.
- The user message is the case text.
- The response is a strict JSON object `{"answer": string}`.

**Maximum output: 64 tokens.** This is unchanged for every candidate, because adjusting the output limit is not an allowed operation.

**How it was written.** The prompt was written from the six label names alone, without reading any held-out case. It was not tuned on development cases, and it was not weakened on purpose.

```text
You are an intent classifier for a retail bank's customer-support messages. Read the customer's message and assign exactly one of these six intent labels.

change_pin: the customer wants to change, set or reset the PIN of their card, or asks how or where to do it.
pin_blocked: the customer's card PIN is blocked or locked, for example after too many incorrect attempts, and they cannot use it or want it unblocked.
passcode_forgotten: the customer forgot or cannot recall the passcode they use to log in to the banking app (not the card PIN), or wants to reset it.
lost_or_stolen_card: the customer's physical card is lost, missing or stolen, or they want to report it or stop it for that reason.
compromised_card: the customer still has the card but believes its details were compromised, copied or used by someone else without permission.
lost_or_stolen_phone: the customer's mobile phone, which has the banking app on it, is lost or stolen.

Distinctions: a blocked or locked card PIN is pin_blocked, not change_pin. The app login passcode is passcode_forgotten, not a card PIN label. A card that is no longer in the customer's possession is lost_or_stolen_card. Suspected misuse of card details while the customer still has the card is compromised_card. A lost or stolen phone is lost_or_stolen_phone even if the customer mentions the app.

Respond with a JSON object containing one field, "answer", whose value is exactly one of the six labels above, written exactly as shown in lowercase with underscores, with no other words, punctuation or explanation.
```

## 5. Candidate generator (frozen)

The generator runs on its own AOLAB task, using the structured-object profile and the canonical proposal schema. AOLAB narrows that schema to the approved operations for each run. **Maximum output: 1,024 tokens.** Its system prompt:

```text
You propose one configuration change for a six-label banking intent classifier. Follow the instructions, allowed operations, field rules and examples in the user message exactly, and return only the JSON object they describe. Any revised classifier instructions must keep the six intent labels exactly as written (change_pin, pin_blocked, passcode_forgotten, lost_or_stolen_card, compromised_card, lost_or_stolen_phone) and must keep the output contract: a JSON object with one field, "answer", set to exactly one label.
```

**Objective text**, passed verbatim to the optimizer:

> Reduce prompt token consumption and inference cost while preserving or improving classification accuracy and maintaining 100% output reliability. Preserve the exact allowed intent labels and output contract.

**Allowed operations:** `revise-instructions` and `compress-prompt` only.

## 6. Evaluator (frozen)

**Exact match.** AOLAB's default scoring for an answer task passes a case only when the provider's object equals `{"answer": <canonical label>}` exactly. Case, spacing, punctuation and extra fields all fail. Malformed, truncated or failed outputs never count as correct.

**Retained evidence.** AOLAB keeps each case's pass or fail result and the per-request receipts. It does **not** keep the predicted label. This determines which metrics can be reported:

| Metric | Reported? |
| --- | --- |
| Accuracy | Yes: the share of passed cases |
| Reliability | Yes: AOLAB's share of responses that satisfied the output contract |
| Per-class accuracy | Yes: per-case pass/fail joined with the manifest's labels. Each class has 5 development or 10 held-out cases, so this is descriptive only |
| Invalid-label count | Not reported. Without the predicted labels, an invalid label cannot be told apart from a wrong valid label |
| Confusion matrix and macro F1 | Not reported, because no authoritative predicted labels exist |

None of these metrics is added or changed after results are seen.

## 7. Optimization

| Setting | Value |
| --- | --- |
| Development cases | all 30 |
| Iterations | at most 3 |
| Candidates | 1 per iteration, 3 in total |
| Gates | reliability = 100% (`min_reliability` 1.0); development accuracy ≥ 90% (`min_quality` 0.9) |
| Selection | AOLAB `quality-first` profile |

- **Recording.** Every candidate is recorded and reported, accepted or rejected.
- **No retries.** A rejected or invalid generation is not retried.
- **Fixed gates.** The gates are not lowered after results are seen.
- **Baseline below the gate.** If the baseline itself falls below 90%, the gate still applies to candidates exactly as set.

## 8. Request and cost limits

Authorized by the owner in writing on 2026-12-06.

| Phase | Requests (model calls) | Ceiling (USD) |
| --- | --- | --- |
| Development baseline | 30 | – |
| Candidate generation | 3 | – |
| Candidate development evaluation | 90 (3 × 30) | – |
| **Optimization total** | **123** | **3.40** |
| Held-out baseline | 60 | – |
| Held-out candidate | 60 | – |
| **Held-out total** (only if a candidate is recommended) | **120** | **3.30** |
| **Experiment total** | **243 requests, 243 model calls, 0 tool calls** | **7.00** |

### Reservation arithmetic

AOLAB reserves each request at the worst case, before dispatch. The worst-case input is the combined 262,144-token bound at USD 0.10 per 1M tokens.

**Per request:**

- Classifier: 262,144 × 0.10 / 1M + 64 × 0.10 / 1M = **USD 0.0262208**.
- Generator: 262,144 × 0.10 / 1M + 1,024 × 0.10 / 1M = **USD 0.0263168**.

**Worst-case totals:**

- Optimization: 120 × 0.0262208 + 3 × 0.0263168 = **USD 3.2254464**, which is ≤ 3.40.
- Held-out: 120 × 0.0262208 = **USD 3.146496**, which is ≤ 3.30.
- Combined: **USD 6.3719424**, which is ≤ 7.00.

**Configured ceilings.** The connection and project ceilings are 243 requests and USD 7.00:

- The optimization run uses 123 requests, 123 model calls and USD 3.40.
- The held-out evaluation uses 120 requests and USD 3.30.

### Stop rules

- There are no smoke tests, retries or extra calls.
- A sanitized execution plan is produced from AOLAB's own preflight and checked against these limits before the first paid request.
- Work stops on any of these:
  - an uncertain dispatch;
  - an authorization failure;
  - a credential failure;
  - an accounting inconsistency.

## 9. Held-out evaluation

Held-out evaluation runs only if AOLAB recommends a candidate. It uses AOLAB's held-out evaluation with these settings:

- the exact, immutable recommended candidate against the baseline;
- the same 60 held-out cases;
- paired order, as AOLAB schedules it;
- one repetition;
- `minimum_improvement` set to 0.

If no candidate is recommended, no held-out request is made.

## 10. Analysis plan (pre-specified)

### Development

Per arm, the analysis reports:

- accuracy and reliability;
- per-class accuracy;
- input, output and total tokens;
- cost.

This is descriptive. AOLAB's gate decision is reported as recorded.

### Held-out (if run)

**Per arm:**

- accuracy, with a Wilson 95% interval;
- reliability;
- per-class accuracy (descriptive);
- tokens: input, output and total, both summed and per request;
- measured cost;
- latency. The median and 95th percentile are reported only if authoritative per-request latency exists; otherwise only the mean that AOLAB recorded.

**Paired accuracy difference (candidate − baseline):**

- point estimate;
- Newcombe hybrid-score 95% interval for paired proportions, Newcombe 1998 method 10;
- the discordant-pair counts;
- an exact two-sided McNemar p-value.

**Non-inferiority margin: −5 percentage points.**

- Non-inferiority is claimed only if the lower bound of the paired 95% interval is above −5 percentage points.
- Otherwise the result is reported as observed preservation (a point estimate ≥ 0) or as an observed loss, without a non-inferiority claim.
- With 60 cases the interval is expected to be wide, so failing to establish non-inferiority is a likely outcome and is reported as such.

### Economics

- Per-request saving = baseline mean cost − candidate mean cost, using measured held-out receipts.
- Optimization overhead = all measured spend of the optimization run, broken down by phase, plus the held-out evaluation spend.
- Break-even request count = overhead ÷ per-request saving. It is reported only if the saving is positive.

### Integrity

- No expected answer is modified.
- Nothing is tuned against the held-out cases.
- No candidate is hidden.
- No state-of-the-art claim is made, and nothing is generalized beyond these six classes and this model.

## 11. Reproduction

1. Download `train.csv`, `test.csv` and `categories.json` from `banking_data/` at the pinned commit. For example, from `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/<file>`.
2. Put them in an empty folder.
3. Run `python -I sample_banking77.py RAW_DIR OUT_DIR`.
4. Compare the SHA-256 of the outputs with section 2.

# Research tutorial: provider-assisted optimization

This tutorial runs the complete research workflow in the provider fixture: baseline measurement, AI-assisted candidate generation, bounded iterations, selection, independent held-out evaluation and the Research Playground. Every provider reply is synthetic and deterministic, so the run proves orchestration, accounting and evidence handling. It says nothing about real model performance.

## Start from an empty workspace

Owners can also open **Start a research project** from the navigation, the Overview or Projects. The journey has 12 steps, and each step registers one validated record:

1. Project ID, task family and research question. The question stays in the browser and later seeds the optimizer objective.
2. Exact model identity and the project's request, cost and timeout limits. This registers project v1, which allows the strategies `baseline v1`, `candidate v1` and `generator v1`.
3. Provider connection, write-only credential, model discovery, documented capabilities and pricing (a verified preset where one exists), execution limits with the worst-case reservation, and activation.
4. to 6. Baseline, candidate and generator strategies. Only model profiles whose attested contract fits the role are offered; the generator receives the canonical proposal schema.
7. Development and held-out cases, entered by hand or imported as JSON, JSONL or CSV.
8. Evaluator choice, a preview comparison and publication.
9. Task v1 with the published dataset and evaluator digests.
10. The linked development suite, which registers task v2 with the suite's digests.
11. The candidate-generation task, which records the same suite digests.
12. A handoff to Experiments or the Optimizer.

Progress is derived from the server, so leaving and returning resumes at the first incomplete step. An unfinished provider connection is resumed rather than duplicated. Every paid run still needs its own preflight and owner approval. `node tests/browser/control_center.mjs --journey` runs this journey against fictional providers.

## 1. Start the provider fixture

```powershell
.\.venv\Scripts\aolab.exe init --profile provider-fixture
.\.venv\Scripts\aolab.exe start --profile provider-fixture
.\.venv\Scripts\aolab.exe login --profile provider-fixture --role owner
```

Paste the copied key into the dashboard's **API key** field, select **Connect**, and clear the clipboard. A new provider-fixture profile includes the project `fixture-optimization`, which contains:

- an evaluated task `answer` with a three-case synthetic development suite;
- two registered strategies, `standard v1` (the baseline) and `concise v1`;
- a generation task `candidate-generation`, whose generator strategy returns the canonical proposal schema;
- a published held-out dataset `held-out` with two evaluation cases, and an exact-match evaluator `exact`.

Profiles created before this release keep their state and do not gain this project. Use a fresh workspace with `--workspace PATH`.

## 2. Configure and approve the optimization

Select the project **fixture-optimization v1**, then open **Optimizer**. Three tabs decide what the page shows:
- **AI-assisted optimization**: a generation model proposes candidates from your baseline and the run tests them.
- **Compare strategies**: measures revisions you have already registered and generates nothing.
- **History & reports**: progress, reports, held-out evaluation and job lookup.

This tutorial uses the first tab. If the selected project revision has no development suite, the tab shows a single remediation. It names compatible projects you are authorized to use, each with a **Switch to …** button, and links the steps for creating or linking a suite. The project never changes unless you choose it.

The form keeps the common settings visible and puts the rest under **Advanced**:

1. **Objective.** Describe the goal for the generator, and choose a ranking priority: quality first, balanced, lowest cost, lowest latency or fewest tokens. The page explains how each priority decides the recommendation.
2. **Baseline and development suite.**
3. **Generation model** and generation task.
4. **Quality and reliability gates**, as percentages. Quality is the percentage of development cases the evaluator accepts. Reliability is the percentage that returned a valid structured output.
5. **Allowed candidate operations.** The generator may only refine, restructure or compress the system prompt, change the output limit, change the reasoning setting, or select a registered alternative. Every proposal is checked against this list. The reasoning setting is offered only for OpenAI baselines, and preflight refuses it when the baseline model has no reasoning configuration.
6. **Budget and stopping.** Set iterations, candidates and maximum cost. Requests, model calls, wall time, no-improvement patience and the deadline are under **Advanced limits**.
7. **Review and run.** Select **Preflight optimization**. The compact resource review shows:
   - the evidence kind;
   - the worst case against the approved cost;
   - worst-case requests;
   - the minimum budget for one iteration;
   - the supported output and reasoning settings.

   A plan whose worst-case reservation is larger than its cost limit is refused here, and nothing is queued. Then select **Approve and queue optimization**. One owner approval binds the plan digest and the ceilings.

## 3. Follow the run

After approval the page switches to **History & reports** and follows the run.

The worker loop:
1. measures the baseline;
2. asks the generator for a proposal;
3. validates the proposal;
4. evaluates accepted candidates on the development cases;
5. repeats until a stopping condition is reached.

**Inspect an optimization** shows:
- the state: queued, running, completed, stopped for review, interrupted, failed or cancelled;
- completed iterations and candidates against their limits;
- accepted and rejected proposals;
- requests, accounted cost and remaining budget;
- the stopping condition.

It refreshes every 2 seconds until the run ends. Counts come from recorded steps; the page shows no completion estimate. Reopening the page in the same browser session resumes the most recent optimization. Earlier jobs are under **Find a job** in the same tab.

The generator sees only development evidence: scores, usage and rejection reasons. It never sees expected answers, model outputs or case text. Baseline, generation and evaluation requests all draw on one budget. If a dispatch outcome is uncertain, for example after a crash between sending and recording, the run stops instead of retrying.

## 4. Read the report

**Show report** opens with an executive summary:
- what was tested;
- what changed;
- whether it improved on development cases;
- trade-offs in tokens, cost and latency;
- the held-out status;
- the next step.

Bars compare the baseline with the recommended candidate, with the exact value printed beside each bar. The headline carries the evidence label, for example *Synthetic fixture · development evidence*.

Below the summary, the detailed comparison gives absolute and relative differences for quality, reliability, total tokens, total cost and mean latency. A relative difference is undefined when the baseline is 0, so none is shown. It also states the number of observed cases and the limits of such a small sample.

The candidate table lists every candidate with:
- its iteration and operation;
- its outcome and plain-language reasons, with the exact codes;
- quality, reliability, tokens, cost and latency.

Reports in format 2 also give input and output tokens per arm, from verified provider receipts; older reports show totals only. The provenance drawers show the parent strategy, exact generation model, protocol, input digest, rationale and the candidate's exact settings.

The recommendation is one of:
- **Recommend candidate**: proceed to held-out evaluation;
- **Preserve the baseline**: no candidate improved;
- **Abstain**: the evidence is insufficient.

Deployment always reads *Not performed; no automatic promotion*. A candidate is research-only. It is never registered, so runtime requests cannot select it.

In the fixture, the first proposal adds the expected answer word to the prompt, which improves quality. The second proposal changes the instructions while proposing an output-limit change, and is rejected with `unexpected-field-change`.

The **Diagnosis** section explains the outcome in plain language. The outcomes are:
- recommended and awaiting held-out evaluation;
- recommended with a published held-out report;
- evaluated but not recommended;
- rejected without evaluation;
- interrupted;
- no candidates.

For each candidate it lists the offending fields with the expected and observed values, and the fields read as unchanged because the generator repeated the current value. When a candidate was evaluated but not recommended, the next steps follow its actual eligibility reason. For example, a candidate below the quality gate leads to reviewing the failed development cases and starting a new optimization with a more specific objective, more iterations or another generator. A candidate over a cost, latency or token ceiling leads to reviewing the trade-off, because ceilings are owner policy. They never suggest tuning against held-out cases or lowering a gate. The diagnosis is derived on request and never changes the report.

## 5. Independent held-out evaluation

For a recommended candidate, select **Prepare independent held-out evaluation**, choose the held-out dataset and evaluator, and select **Preflight held-out evaluation**. The review shows paired requests and whether this dataset was used before. Cases that share an ID or input with the development suite are refused.

**Separately approve held-out evaluation** needs its own approval, distinct from the optimization's. The worker runs paired, rotated baseline and candidate requests. **Show held-out report** gives improvements, regressions, ties, the quality difference, and an outcome of supported, rejected or inconclusive. Held-out results never feed back into generation. The optimization's executive summary then reads, for example, *Improved on development and held-out cases*.

## 6. Research Playground

Enter a fictional input and select **Preview research execution**. The preview shows the exact strategy, model, prompt, output contract and reservation, with a digest. Confirm the execution and select **Execute research candidate**. The result is returned once. The stored receipt holds metadata only. Runtime promotion is not available from the playground.

## 7. Review research in Overview, Analytics and Experiment Memory

These views read a derived research history (`GET /v1/research-history`), rebuilt on each request from the verified study, optimization and held-out reports. Nothing new is stored and no report is changed.

- **Overview** lists *Recent research* with outcomes, evidence labels and short record IDs. The full ID is in the tooltip and the accessible name. Application accounting and decision receipts are shown separately, under *Application activity*.
- **Analytics** shows a *Research overview* as soon as one run completes. The figures are grouped by evidence kind, so synthetic and measured amounts are never added together:
  - runs and requests;
  - measured cost;
  - generation overhead and evaluation cost;
  - development-versus-held-out accuracy;
  - completed runs;
  - models used.

  An amount the report does not state, such as uncertain reservations, reads *Not stated*, never 0. The comparison of compatible legacy experiments still needs two evidence records.
- **Experiment Memory** is one searchable history. Filters cover type, outcome, evidence, model, strategy, and dataset and split. Each entry opens its authoritative report in the Optimizer or Experiments. Legacy experiment evidence records stay in their own panel below.

## 8. Datasets, evaluators and prompts

- **Datasets.** The case table has count chips per split, search and a split filter. To import, paste JSON, JSONL or CSV; the format is detected from the content, and **Use this example** fills a valid example. A refused import lists each issue by row and field, for example *Row 3, split: allowed labels are development and evaluation*, without echoing case content. **Save dataset draft** saves the cases in the editor; it does not read the import box, and the page says so when import content is waiting.
- **Evaluators.** Work through four steps:
  1. Choose or create the evaluator.
  2. Configure the rule. Pick a plain-language method card; field controls appear only for the JSON-field and combined methods.
  3. **Test the rule** against a manual sample or a case from a published dataset.
  4. **Review and publish**.

  The preview shows PASS or FAIL with the method, the expected and actual values, and each check applied. Draft and published revisions have distinct badges, and digests stay under Inspect.
- **Prompts in strategies.** In the strategy wizard, **Instructions source** can bind an exact published Prompt Studio revision instead of typed instructions. Fill its variables and check the resolved preview. The strategy records the immutable prompt reference. If every strategy revision the project allows is already registered, the wizard offers **Register project revision N**. The new revision copies the models, adapters and limits and permits one more strategy. It starts without tasks, suite or strategies, which you register there; the earlier revision and its history stay unchanged.

## 9. Moving to live providers

Use `aolab init --profile research` for real providers. That profile starts empty; see [CLI operations](CLI_OPERATIONS.md#research-profile). Paid calls require your explicit configuration and approval at every step. For a complete worked example with a public dataset, see the [BANKING77 pilot](research/banking77-pilot/README.md).

The same workflow is exercised automatically by `node tests/browser/control_center.mjs --optimization` and, on the shipped CLI profile with the research views, `--product`, and by `tests/test_provider_optimization.py` and `tests/test_provider_holdout.py`.

## Comparative prompt evaluation

The Workstation Optimizer Compare tab can review, freeze and separately approve a multi-arm exact-match classification evaluation from the same JSON shape as the Python SDK. Start with the fictional provider fixture. Treat the held-out submission and the database backup as private. [Comparative API, SDK and method readiness](research/comparative-prompt-optimization/IMPLEMENTATION.md)

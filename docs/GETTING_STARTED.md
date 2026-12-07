# Getting started

This guide installs AOLAB and runs a first optimization against the provider fixture. That is a simulated provider, so you need no account, no API key and no network access, and nothing costs money. The fixture replies are scripted. They show how the workflow behaves, not how well a real model performs.

## 1. Install

You need Python 3.12 or newer and a local desktop session, because sign-in uses the clipboard.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install '.[api,multi-provider]'
```

On Windows, use `py -3 -m venv .venv`, and run the executables in `.venv\Scripts\` instead of `.venv/bin/`.

## 2. Start the provider fixture

```bash
.venv/bin/aolab init --profile provider-fixture
.venv/bin/aolab start --profile provider-fixture
.venv/bin/aolab login --profile provider-fixture --role owner
```

`login` copies a short-lived key and opens `http://127.0.0.1:8781`. Paste the key into **API key**, select **Connect**, then clear the clipboard.

A new provider-fixture workspace contains the project `fixture-optimization`, which has:

- a baseline strategy;
- a generator strategy;
- a three-case development suite;
- a two-case held-out dataset;
- an exact-match evaluator.

## 3. Run an optimization

1. Open **Optimizer**, select `fixture-optimization v1`, and stay on **AI-assisted optimization**.
2. Keep the objective and the **Quality first** ranking. Choose the development suite, the baseline strategy and the generator.
3. Review the resource summary: requests, model calls and the worst-case cost. Then approve.
4. Follow the progress. When the run finishes, the report opens. It shows:
   - an outcome headline, such as "Higher development accuracy · held-out not yet evaluated";
   - what changed, the trade-offs, and baseline-versus-candidate bars;
   - the diagnosis of every candidate.

## 4. Confirm on held-out cases

Under **Independent held-out evaluation**, prepare the evaluation, review its separate budget, and approve it. The held-out report compares the baseline and the candidate on cases the optimizer never saw.

**Supported** means the candidate ranked at or above the baseline under the selection policy on those cases. It is not a statistical test. Nothing is deployed automatically.

## 5. Review and stop

**Experiment Memory** and **Analytics** list every study, optimization and held-out evaluation, with integrity status and cost. When you are done:

```bash
.venv/bin/aolab stop --profile provider-fixture
```

## Next steps

- [Research tutorial](RESEARCH_TUTORIAL.md): the full workflow, including building your own project, datasets and evaluators.
- [Provider operations](PROVIDER_OPERATIONS.md): connecting a real provider in the `research` profile.
- [BANKING77 pilot](research/banking77-pilot/README.md): a complete live example with a public dataset.

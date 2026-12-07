# Agent Optimizer Lab

**A provider-agnostic AI research and optimization platform. Measure. Optimize. Validate.**

Agent Optimizer Lab (AOLAB) is a self-hosted Python platform for evaluating and improving how applications call large language models. You register a baseline configuration, a development dataset and an evaluator. AOLAB measures the baseline, asks a generator model for candidate changes, measures each candidate within one approved budget, and recommends a candidate only when it meets explicit quality, reliability and cost rules. A separate, independently approved held-out evaluation then checks the recommendation. Nothing is deployed automatically.

Status: **0.1.0-beta.1**, the first public beta. Interfaces may still change before 1.0.

## The problem

Prompt and model changes are usually judged on a handful of examples, with costs tracked by hand and results that cannot be reproduced a week later. A change that saves tokens may quietly lose accuracy. A change tuned on the same examples used to judge it will look better than it is.

AOLAB addresses this with four rules:

- **Pin the inputs.** Every comparison names exact, digest-pinned revisions of prompts, datasets, evaluators, models and prices.
- **Keep evaluation separate.** The model being tested never sees expected answers. An independent evaluator scores outputs on the host.
- **Bound the spend.** Every request is reserved at worst-case cost against an approved ceiling before it is sent, and settled at measured cost afterwards.
- **Confirm on unseen data.** A recommendation from development cases is only a hypothesis until a held-out evaluation, approved separately, has run on cases the optimizer never saw.

## Core capabilities

- **Research Workstation.** A browser dashboard for projects, prompts, datasets, evaluators, execution strategies, studies, optimization, held-out evaluation, analytics and experiment memory.
- **Provider-assisted optimization.** A registered generator model proposes changes to the system prompt, output limit or reasoning setting, using a strict proposal schema. AOLAB validates each proposal, evaluates it on development cases, and recommends a candidate, keeps the baseline or abstains.
- **Held-out evaluation.** A separately approved, paired comparison of the baseline and the recommended candidate on an independent dataset, with independence checks and supported, rejected or inconclusive outcomes.
- **Studies.** Frozen, approved comparisons of registered strategies on a development suite, with coverage, cost and provenance in the report.
- **Research Playground.** Run the recommended candidate on one input under a cost ceiling, without changing what is deployed.
- **Runtime gateway.** Authorization, eligibility and budget admission for every model request, with durable receipts.
- **Credential custody.** Provider keys are encrypted in a host vault. The browser never receives them.
- **Experiment memory.** Every study, optimization and held-out evaluation is listed with its integrity status, metrics and authoritative report.
- **Operations.** A CLI for isolated local workspaces, sign-in, status, logs, and SQLite backup and restore; a Python SDK; an MCP stdio interface; and Docker Compose configurations.

## Research workflow

1. **Set up.** Register a project, a provider connection and credential, model discovery, verified pricing and execution limits.
2. **Define the task.** Publish a prompt, a development dataset, a held-out dataset and an evaluator. Bind them into a suite under a data-use attestation.
3. **Measure the baseline** with a study, or as the first step of an optimization.
4. **Optimize.** Approve one budget for the baseline, generation and candidate evaluation. Review the recommendation, its trade-offs and its diagnosis.
5. **Validate.** Approve a held-out evaluation of the recommended candidate.
6. **Decide.** Results are advisory. A person decides whether to adopt a candidate.

## Architecture

```mermaid
flowchart LR
  UI["Research Workstation"] --> API["Scoped HTTP API"]
  CLI["aolab CLI"] --> API
  SDK["Python SDK / MCP"] --> API
  API --> Worker["Job worker"]
  API --> DB[("SQLite: assets, ledger, receipts, reports")]
  Worker --> Gateway["Runtime gateway: authorization and budget"]
  Worker --> Eval["Independent evaluator"]
  Gateway --> Vault["Credential vault"]
  Gateway --> Providers["Provider adapters"]
  Gateway --> DB
  Eval --> DB
```

AOLAB runs outside the application it optimizes. Clients never call a provider directly. The runtime gateway admits each request only under an exact authorization and a reserved budget. Expected answers stay with the evaluator. See [Architecture](docs/ARCHITECTURE.md) and [Control plane](docs/CONTROL_PLANE.md).

## Research highlight: BANKING77 pilot

An exploratory pilot ran AOLAB end to end against a live provider, using a public dataset. Setup:

- **Data:** six of the 77 BANKING77 intent classes; 30 development and 60 held-out cases.
- **Model:** Mistral `ministral-3b-2512`, as both the classifier and the generator.
- **Protocol:** frozen before the first paid request.

| Held-out measure | Baseline | Recommended candidate |
| --- | --- | --- |
| Accuracy | 55/60 (91.7%) | 55/60 (91.7%) |
| Reliability (valid output) | 100% | 100% |
| Total tokens | 22,225 | 11,246 (49.4% fewer) |
| Measured cost | USD 0.0022225 | USD 0.0011246 (49.4% lower) |

The paired accuracy difference was 0, with a 95% interval of −7.4 to +7.4 percentage points. That interval is too wide to establish non-inferiority at the pre-specified −5 point margin. No latency improvement was established.

The whole experiment made 243 requests and cost USD 0.0069202. The result covers one small model, six intents and one run. It is not a benchmark result. Protocol, analysis, evidence and limitations are in [the research package](docs/research/banking77-pilot/README.md).

## Screenshots

The first four use the synthetic fixture. Their numbers come from a scripted provider and show the workflow, not model performance.

| | |
| --- | --- |
| [![Optimizer configuration](docs/screenshots/01-optimizer-configuration.png)](docs/screenshots/01-optimizer-configuration.png) | [![Optimization report](docs/screenshots/02-optimization-report.png)](docs/screenshots/02-optimization-report.png) |
| Optimizer configuration | Optimization report with outcome headline and trade-offs |
| [![Held-out report](docs/screenshots/03-held-out-report.png)](docs/screenshots/03-held-out-report.png) | [![Provider setup](docs/screenshots/04-provider-setup-review.png)](docs/screenshots/04-provider-setup-review.png) |
| Held-out report | Provider setup review before activation |

[BANKING77 held-out report (live run)](docs/screenshots/05-banking77-held-out-report.png)

## Installation and quick start

You need Python 3.12 or newer. Install from a checkout of this repository. The package is not published on PyPI.

Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install '.[api,multi-provider]'
.venv/bin/aolab init
.venv/bin/aolab start
.venv/bin/aolab login --role owner
```

Windows (PowerShell):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install '.[api,multi-provider]'
.\.venv\Scripts\aolab.exe init
.\.venv\Scripts\aolab.exe start
.\.venv\Scripts\aolab.exe login --role owner
```

`aolab login` copies a short-lived dashboard key to the clipboard and opens the dashboard at `http://127.0.0.1:8780`. Paste the key into **API key**, connect, then clear the clipboard. The clipboard step needs a local desktop session.

The default `fixture` profile is fully offline. To try the optimization workflow with a simulated provider, add `--profile provider-fixture` to `init`, `start` and `login`; it serves port 8781. Stop a profile with `aolab stop --profile <name>`.

The [Getting started guide](docs/GETTING_STARTED.md) walks through a first optimization. The [research tutorial](docs/RESEARCH_TUTORIAL.md) covers the full workflow.

## Provider configuration

Live providers use the `research` profile (`aolab init --profile research`), which serves port 8782. It starts empty and calls no provider until the owner does all of the following in **Providers & Models**:

1. Register a connection.
2. Store a credential in the host vault.
3. Run model discovery.
4. Record verified pricing.
5. Set request and spend limits.
6. Activate a model.

Each study, optimization and held-out evaluation then needs its own budget approval.

Adapters exist for OpenAI, Anthropic, Google Gemini and Mistral. Their status differs; see [Verified capabilities](#verified-capabilities). Credentials are never sent to the browser. See [Provider operations](docs/PROVIDER_OPERATIONS.md) and [Provider integration](docs/PROVIDER_INTEGRATION.md).

## SDK and CLI usage

The CLI manages local workspaces:

```bash
aolab status --all                  # API readiness and worker status
aolab doctor --profile fixture      # health and readiness checks
aolab key list --profile fixture    # dashboard keys, without secrets
aolab backup --profile fixture --output PATH   # SQLite archive
aolab stop --profile fixture
```

The Python SDK calls the same scoped API:

```python
from agent_optimizer_lab.sdk import AOLAB

client = AOLAB("http://127.0.0.1:8780", api_key=key, timeout=10)
print(client.health().status)
for project in client.list_projects().items:
    print(project.project_id, project.version)
```

See [CLI operations](docs/CLI_OPERATIONS.md) and [Deployment](docs/DEPLOYMENT.md) for complete examples, including a protected execution and its receipt.

## Security and governance

- **Scoped keys.** Dashboard and API keys carry a role (owner, operator, execute or research) and a project scope. The owner role alone manages providers and credentials.
- **Credential custody.** Provider credentials are encrypted at rest. They are pinned by identity and revision, and rotation is guided. Revoked credentials cannot be used.
- **Exact authorization.** Every model request is admitted against an exact authorization, model, price record and limit, and reserved at worst-case cost before dispatch. An uncertain dispatch stops the run rather than sending again.
- **Immutable evidence.** Reports and plans are digest-checked. Research history marks any record whose digests fail to verify.
- **No automatic promotion.** Optimization results never change what is deployed.
- **Local binding.** Managed workspaces bind to loopback in an owner-private directory.

The Python process boundary assumes cooperating code. Untrusted plugins would need process isolation, which this release does not provide. Report vulnerabilities as described in [SECURITY.md](SECURITY.md).

## Verified capabilities

| Capability | How it was verified |
| --- | --- |
| Offline workflow, authorization, budgeting, evaluation, reports, recovery | Offline test suite and Chromium acceptance tests, using fixtures |
| CI | Windows Server 2025 and Ubuntu 24.04 with Python 3.12, 3.13 and 3.14 |
| Docker Compose (fixture and provider configurations) and the Linux CLI lifecycle | GitHub Actions |
| **OpenAI** (`gpt-5.4-nano-2026-03-17`) | Live: discovery, pricing, optimization, held-out evaluation and runtime receipts in an owner-authorized validation on fictional data |
| **Mistral** (`ministral-3b-2512`) | Live: the same validation, plus the BANKING77 pilot (243 requests) |
| Anthropic, Google Gemini | Fixture tests of the request and response protocol only. **Not verified live.** |

Python 3.14 was also tested locally on Windows. Fixture evidence shows that the workflow is correct. It is not evidence of model quality.

## Known limitations

- The live provider configuration of the container image has not been verified.
- Small held-out sets support no statistical claim. "Supported" in a held-out report is a selection-policy outcome, not a non-inferiority test.
- Held-out reports record total tokens, not an input and output split. Predicted labels are not kept, so there is no confusion matrix or macro F1.
- Optimization changes only the system prompt, output limit and reasoning setting. It allows at most 5 iterations and 12 candidates per run.
- Object outputs are flat, with 1–32 scalar fields.
- There is no automatic browser sign-in, no multi-user identity provider and no production deployment support.

The full list is in [Known limitations](docs/product-design/KNOWN_LIMITATIONS.md); planned work is in the [Roadmap](docs/ROADMAP.md).

## Reproducibility

- Dependencies for CI and the container image are hash-pinned under `ci/`.
- The container base image is pinned by digest.
- Studies, optimizations and held-out evaluations freeze their plans. A plan pins exact revisions, prices and limits, and its digest is checked again when the run resumes. An interrupted optimization resumes from its digest-checked step records without repeating requests.
- Byte-level integrity rules keep hashed files identical on Windows and Linux ([cross-platform integrity](docs/CROSS_PLATFORM_INTEGRITY.md)).
- The BANKING77 package regenerates its samples from a pinned upstream commit, and its analysis script reproduces the reported statistics from the published reports.

Run the checks:

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy src
```

## Licensing and attribution

AOLAB is licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party dependencies keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The BANKING77 dataset is © PolyAI and licensed under CC BY 4.0. This repository includes no BANKING77 text: the research package publishes case identifiers, labels and digests, plus a script that downloads the pinned source. Cite Casanueva et al. (2020), arXiv:2003.04807. The dataset license is separate from AOLAB's software license.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Release notes](docs/RELEASE_NOTES.md)

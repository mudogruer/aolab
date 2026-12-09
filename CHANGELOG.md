# Changelog

## Unreleased

- Add owner-approved multi-arm prompt finalist evaluation, a versioned classification report, and comparative API, SDK and Workstation controls.
- Add a native single-round generate-and-select mode and document the proposed BANKING77 comparison.
- Add official optional GEPA and seeded random search through the governed optimizer, per-phase budget ceilings, and batched comparative resumption verified on 4,620 synthetic calls.

## 0.1.0-beta.1

First public beta. Package version `0.1.0b1`.

### Platform

- Research Workstation dashboard covering projects, prompts, datasets, evaluators, execution strategies, studies, the Optimizer, the Research Playground, Experiment Memory, Analytics, Providers & Models, the Control Plane and Decision Receipts.
- **Start a research project**: a guided, resumable journey from an empty workspace to a study or optimization.
- Runtime gateway with exact authorization, worst-case budget reservation, durable receipts and recovery after interruption.
- Provider adapters for OpenAI, Anthropic, Google Gemini and Mistral. Credentials live in an encrypted host vault. Setup covers model discovery, verified pricing, execution limits and guided credential rotation.
- Structured object outputs, with schema, JSON-field and combined evaluators.
- Public labelled datasets with a recorded source declaration (source, pinned revision, license, attribution, content digest, data use and transmission permission), and a matching suite attestation.

### Research

- Provider-assisted bounded optimization:
  - a strict proposal schema (protocol v2);
  - recorded rejection reasons;
  - one shared budget;
  - deterministic resume;
  - recommend, keep-baseline or abstain outcomes.
- Separately approved held-out evaluation:
  - independence checks;
  - paired, rotated execution;
  - supported, rejected or inconclusive outcomes.
- A derived optimization diagnosis, research history and analytics, grouped by evidence kind.
- Outcome headlines state the measured result. They distinguish equal from higher accuracy and note when the held-out evaluation has not run. Held-out reports explain that "supported" is a selection-policy outcome, not a statistical test.
- Discovery verification is shown per connection revision. An earlier check on the same, unrevoked credential is identified as such and is not transferred.
- A connection that has never rotated its credential shows that no rotation is in progress.

### Operations

- The `aolab` CLI:
  - fixture, provider-fixture and research profiles;
  - sign-in through a clipboard handoff;
  - key management, status and logs;
  - SQLite backup and restore.
- Python SDK and MCP stdio interface.
- Docker Compose configurations for fixture and provider deployment, verified in CI.
- CI on Windows and Ubuntu with Python 3.12, 3.13 and 3.14.

### Research package

- [BANKING77 six-class pilot](docs/research/banking77-pilot/README.md): protocol, sampling, analysis, evidence and limitations.

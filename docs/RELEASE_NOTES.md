# Agent Optimizer Lab 0.1.0-beta.1

The first public beta of Agent Optimizer Lab (AOLAB): a self-hosted, provider-agnostic platform for measuring, optimizing and validating how applications use language models.

## Highlights

- **Optimization within a budget.** A generator model proposes changes to the system prompt, the output limit or the reasoning setting. AOLAB validates each proposal, measures it on development cases, and recommends a candidate only if it passes explicit quality and reliability gates. One approved budget covers the whole run.
- **Held-out validation.** The recommended candidate is compared with the baseline on an independent dataset, under a separate approval. Nothing is promoted automatically.
- **Governed execution.** Every model request is admitted against an exact authorization, reserved at worst-case cost before dispatch, and recorded in a durable receipt. Provider credentials stay in an encrypted host vault.
- **Research Workstation.** A browser dashboard covering the full workflow, with a guided setup from an empty workspace, Experiment Memory and Analytics.
- **Reproducible evidence.** Plans and reports are digest-pinned. Interrupted runs resume without repeating requests.

## Research highlight

The [BANKING77 pilot](research/banking77-pilot/README.md) ran AOLAB with Mistral `ministral-3b-2512` on six intent classes. On 60 held-out cases, the recommended candidate matched the baseline's accuracy (55/60 each) and used 49.4% fewer tokens, at 49.4% lower cost. Non-inferiority at a −5 point margin was not established: the 95% interval was −7.4 to +7.4 points. No latency improvement was established. The experiment made 243 requests and cost USD 0.0069202. It is an exploratory pilot, not a benchmark.

## Verified scope

- **Live:** OpenAI (`gpt-5.4-nano-2026-03-17`) and Mistral (`ministral-3b-2512`).
- **Fixture tests only:** Anthropic and Google Gemini.
- **CI:** Windows and Ubuntu with Python 3.12, 3.13 and 3.14, plus the Docker Compose and Linux CLI lifecycles.

## Upgrade and compatibility

This is the first public release; there is nothing to upgrade from. Before 1.0, API, SDK and report formats may still change. Report formats are versioned, and reports written in an earlier format keep their digests.

## Known limitations

- Small held-out sets support no statistical claim.
- Held-out reports give total tokens, not an input and output split, and have no confusion matrix.
- The live container configuration is unverified.
- There is no process isolation for plugins and no multi-user identity.

See [Known limitations](product-design/KNOWN_LIMITATIONS.md).

## License

Apache License 2.0. See [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [third-party notices](../THIRD_PARTY_NOTICES.md). The BANKING77 dataset is licensed separately under CC BY 4.0, and no BANKING77 text is included.

## Install

Install from source with Python 3.12 or newer. The package is not on PyPI. See the [README](../README.md#installation-and-quick-start) and the [Getting started guide](GETTING_STARTED.md).

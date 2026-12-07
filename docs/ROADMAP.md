# Roadmap

Everything below is planned, not implemented. An item becomes scope only when it is approved, built and tested. The [README](../README.md) describes what this release does, and [Known limitations](product-design/KNOWN_LIMITATIONS.md) lists what it does not.

## Evidence and reporting

- Record input and output tokens separately in held-out reports, as development reports already do.
- Keep predicted labels for classification tasks, so that reports can show a confusion matrix, macro F1 and the invalid-label count.
- Report paired confidence intervals and pre-specified non-inferiority tests in the product, not only in research package scripts.

## Research

- Larger studies than the BANKING77 pilot: more classes, more held-out cases, repeated runs and several models, with protocols frozen in advance.
- Repeated held-out evaluations on fresh datasets, so that one held-out set is not reused for tuning.

## Providers

- Live verification of the Anthropic and Google Gemini adapters, which are currently tested only against protocol fixtures.
- Live verification of the container's provider configuration.

## Optimization

- Operations beyond the system prompt, output limit and reasoning setting, each with its own validation rules.
- Nested object outputs.

## Platform

- Process isolation for untrusted plugins.
- Multi-user identity and automatic browser sign-in.
- Packaged releases on PyPI and production deployment guidance.

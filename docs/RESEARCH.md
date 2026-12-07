# Research foundation

This document maps published work to engineering interpretations for this
codebase. The first public research package is the
[BANKING77 pilot](research/banking77-pilot/README.md).

Agent Optimizer Lab uses published work as engineering inspiration. Each mapping below is a proposed interpretation for this codebase. It is not a claim that the project implements a paper, reproduces an experiment, or matches an author's design.

Bibliographic details are **pending verification**. Authors, publication dates, venues, and experimental results are intentionally omitted until they are checked against the primary source. URLs below are the references supplied for the project. They have not been fetched or confirmed in this document.

## Primary inspirations

### 1. Google Harness²

- URL: https://arxiv.org/abs/2610.14224
- Supplied theme: propose, probe, compose; iterative harness optimization.
- Proposed contribution: candidate generation, probing through evaluation, and composition of accepted changes in an iterative loop.
- Verification: pending.

### 2. SIM

- URL: https://arxiv.org/abs/2611.18856
- Supplied theme: persistent memory of successful and unsuccessful optimization experiments.
- Proposed contribution: experiment memory and candidate history that retain failures as well as successes.
- Verification: pending.

### 3. GUARD

- URL: https://arxiv.org/abs/2611.23476
- Supplied theme: regression-aware candidate evaluation.
- Proposed contribution: the regression gate in the protected control plane.
- Verification: pending.

### 4. EfficientSkill

- URL: https://arxiv.org/abs/2611.19823
- Supplied theme: quality-constrained skill and cost optimization.
- Proposed contribution: the skill optimizer, with quality and cost constraints enforced outside the optimizer.
- Verification: pending.

### 5. Harnesses That Improve Themselves

- URL: https://arxiv.org/abs/2611.22299
- Supplied theme: modular harness evolution, failure diagnosis, and protected control boundaries.
- Proposed contribution: modular evolution, the failure analyzer, and the protected control plane as a trust boundary.
- Verification: pending.

### 6. DeCAF

- URL: https://arxiv.org/abs/2611.08723
- Supplied theme: component-level optimization, hypothesis-driven experiments, composition, and multi-objective selection.
- Proposed contribution: the component-level optimizer, hypothesis-scoped experiments, the composition engine, and the candidate selector.
- Verification: pending.

### 7. HarnessOpt-Bench

- URL: https://arxiv.org/abs/2608.06301
- Supplied theme: standardized evaluation of harness optimizers.
- Proposed contribution: optimizer comparison and evaluation, planned with the v0.6 optimizer-plugin milestone, after an evaluation core exists.
- Verification: pending.

### 8. Safe Personal RSI

- URL: https://arxiv.org/abs/2611.23651
- Supplied theme: controlled repair, verification, and rollback.
- Proposed contribution: a later repair path that verifies a change and can roll it back. Repair stays behind the promotion controller.
- Verification: pending.

### 9. Self-Directed Self-Improvement

- URL: https://arxiv.org/abs/2611.23219
- Supplied theme: adaptive test and task generation.
- Proposed contribution: a later milestone for generating tests and tasks. Generated tests do not replace hidden or held-out sets.
- Verification: pending.

## Additional references

These names are recorded for later reading. No URL, author, date, or result is stated here because none was established from a primary source.

- AHE-Beta — requirement-driven optimization.
- HarnessFlow — branching candidate search.
- Agency — middleware-level optimization.
- AgentCheck — MCP fault injection.
- Chronicle — execution replay and regression testing.
- DynamicMCPBench — dynamic MCP evaluation.

## Related open-source projects

These projects are related work named for later comparison. This repository does not vendor, copy, or wrap their source code.

- Airbnb Agent Harness Optimizer — https://github.com/airbnb/agent-harness-optimizer
- GEPA — https://github.com/gepa-ai/gepa
- DSPy — https://github.com/stanfordnlp/dspy
- MCPMark — https://github.com/eval-sys/mcpmark

Descriptions of their internals are omitted until read from those projects for a specific, approved task.

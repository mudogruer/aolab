# Architecture

## Status

AOLAB includes an evaluation core, bounded offline optimizer, durable
single-host runtime, and private service interfaces. The benchmark core
uses the structural agent and evaluator contracts. Provider SDKs and
service transports sit at the edges.

```mermaid
flowchart LR
  subgraph Clients
    UI["Research Workstation (browser)"]
    CLI["aolab CLI"]
    SDK["Python SDK"]
    MCP["MCP stdio"]
  end
  subgraph Service["AOLAB service (single host)"]
    API["Versioned, scoped HTTP API"]
    Gateway["Runtime gateway: authorization, eligibility, budget admission"]
    Ledger[("SQLite: assets, ledger, receipts, reports")]
    Worker["Job worker: studies, optimization, held-out"]
    Eval["Independent evaluator"]
    Vault["Credential vault"]
  end
  Providers["Provider adapters: OpenAI, Anthropic, Gemini, Mistral, fixtures"]
  UI --> API
  CLI --> API
  SDK --> API
  MCP --> SDK
  API --> Ledger
  API --> Worker
  Worker --> Gateway
  Gateway --> Ledger
  Gateway --> Vault
  Gateway --> Providers
  Worker --> Eval
  Eval --> Ledger
```

Clients never call a provider directly. Every model request passes the
runtime gateway, which checks the exact authorization and reserves the
worst-case cost before dispatch. Expected answers stay with the evaluator.

## Model routing

`agent_optimizer_lab.routing` lets a policy choose one configured model
from declared capabilities and from features of the visible task.
`RoutingExecutionAdapter` performs that choice and then at most one model call,
returning the existing `ExecutionResult`. Model names, capabilities, prices,
and provider request settings stay in configuration. The routing
infrastructure is available and is not a validated default: an earlier
evaluation found no routed policy that outperformed the economical baseline.

## Purpose

The framework evaluates, diagnoses, compares, and optimizes AI agent harnesses
from outside their execution runtimes. Its core contracts are model- and
framework-agnostic.

AOL is a laboratory for harness optimization. General-purpose agent frameworks, LLM training platforms, and autonomous deployment systems are outside this project.

## Design principles

- Separate concerns. Each layer owns one kind of decision.
- Apply SOLID where it stays simpler than the alternative.
- Use explicit, validated data contracts for public data.
- Invert dependencies: core logic depends on interfaces, and adapters sit at the edges.
- Drive behavior from configuration so experiments can be repeated.
- Extend by modules and plugins after a core exists. Prefer a direct implementation until a second case appears.
- Keep third-party dependencies few.
- Make optimization follow recorded evidence.
- Treat security as a design constraint, including authorization of who may write which artifacts.
- Keep stable public contracts backward compatible.
- Build only approved scope.

## Components

| Component | Ownership |
| --- | --- |
| Evaluation core | `AgentAdapter`, `Evaluator`, sequential execution, aggregation, and paired comparison. The adapter gets visible input. The evaluator gets the expected output. |
| Composition and optimization | Optional ordered composition stages, diagnosis, bounded typed proposals, development test generation, and deterministic selection. The host catalogue and development suite constrain the search. |
| Experiment Memory | Immutable records, aggregate observations, artifact digests, and a scoped evidence projection for decisions. The optimizer records candidate outcomes and retains negative evidence. |
| Runtime governance | Versioned projects, tasks and strategies, durable owner grants, transactional quota admission, runtime receipts, and evidence-bound promotion and rollback. |
| Service interfaces | Versioned HTTP API, scoped bearer access, typed SDK, CLI, MCP stdio, and a durable worker that runs host-registered handlers. |
| Operations | Same-origin dashboard, private Compose service, and integrity-checked SQLite backup and isolated restore. [Deployment](DEPLOYMENT.md) |
| Benchmark preparation | Pinned dataset catalogue, synthetic execution, recorded replay, and a prospective host runner with exact approval and reservations. |

## Research Workstation

The same-origin dashboard uses bundled HTML, CSS and JavaScript. It asks the
versioned API for project and task scope, permissions, installed handlers and
evidence. UI navigation and input validation do not grant execution authority.
Status and metrics are projections of host data.

The research asset store uses the runtime SQLite database. Project-scoped
draft edits use compare-and-swap. Published prompt, dataset and evaluator
revisions pin canonical digests. A strategy may bind an exact resolved prompt
in the same transaction as registration. A managed suite binds exact evidence
revisions to an immutable task version and stages its development cases under one
attestation that must match the dataset's recorded origin. A dataset without a
`source` is fictional and is linked only with `synthetic_development`. A dataset
with a `source` declaration (name, HTTPS source, pinned revision, license,
attribution, content digest, data use and `provider_transmission`) is
`public-labelled`. It is linked only with `public_dataset_use`, and only when
transmission is permitted. The suite's validator, held-out preflight and held-out
execution recheck that permission before any dispatch. Dataset origin travels in
the digest-pinned suite, plans and research history. It is independent of
evidence kind. Records without a `source` serialize unchanged, so earlier digests
verify. The independent evaluator retains the expected answers. Study analysis
adds a scoped provenance projection over existing report identities and their
unchanged artifacts.

Dataset draft and import refusals are additive: the 422 body keeps its code and message and adds `issues`, a list of `{row, field, problem}` with at most 50 entries. `problem` is a stable code and a fixed explanation. Rows count cases from 1, and no case value, input or expected answer is echoed. Evaluator preview adds `checks` (`rule`, `passed`, `detail`) beside `passed`, from the same comparison function the worker uses. The details name the rule, field names and value types, never the values.

The example host queues the registered normalization plan and its selected
limits in one transaction. The optimizer journal retains the run fingerprint,
dispatch reservations and independently scored observations. Completed reports
can be reopened. An interrupted unfinished lease cannot acquire dispatch
authority again. Owner-only held-out review records pin the selected candidate,
report and evidence revisions. The worker has no read path into those reviews
or the evaluation split.

The runtime gateway exposes an authenticated, read-only strategy eligibility
projection at exact project and task revisions. It reports baseline, active
and candidate roles independently of lifecycle. It shares eligibility checks
with the gateway's decision path. Request and grant checks, the final
selection, provider availability, and reservation remain decision and
dispatch responsibilities. The dashboard can prepare a new exact grant with
owner review. Existing authorizations and shared capacity accounting retain
their identities and usage.

Provider capacity is an advisory snapshot of the existing ledger, including
held reservations. Project-scoped readers see their project's provider
headroom. Connection-wide capacity is restricted to the global provider
owner. A separate worker heartbeat reports recent, stale or absent
observations. Its SQLite record is additive and carries no job authority.

## Managed local workstation

The CLI owns fixture profiles in an OS-private directory. The API and worker
hold separate OS file leases and respond to cooperative shutdown requests for
their current generation. Dashboard keys are issued through the profile's
SQLite authority. A proof challenge binds clipboard verification to the
managed loopback API. Rotation preserves role, project scope and the optional
runtime grant binding.

The provider fixture uses synthetic seeding shared with browser tests.
Configured research transports remain outside the managed fixture launcher.
[Local CLI contracts](CLI_OPERATIONS.md)

## Trust boundaries

Optimization code can propose a candidate and consume scoped observations
through the host. The host owns the candidate catalogue, gold, evaluator,
safety policy, execution approval, and accounting. A proposal or
recommendation leaves deployment state untouched. Deployment changes require
authorized promotion and artifact-backed evidence at the exact scope.
[Control-plane contract](CONTROL_PLANE.md)

A registered adapter supplies transport timeouts and accurate backend usage.
An unresolved dispatch can retain a reservation without proving a provider
call occurred. The local Python boundary relies on cooperating code and
trusted storage. Untrusted plugins require process isolation and mediated
I/O. The default fixture worker has no network. The API publishes only to
host loopback, and the deployment guide describes optional bridge egress
isolation.
[Deployment](DEPLOYMENT.md)

## Dependency direction

The SDK and dashboard call the scoped HTTP API. MCP stdio exposes a scoped
subset of the API through the SDK. The API and job worker enter host
workflows instead of constructing provider clients. The runtime checks an
immutable intent, records durable admission, and then opens the
registered adapter. The evaluator scores independently. Memory retains
aggregate evidence and provenance. The service database records scoped
receipts and available telemetry without application request or response
bodies.

The offline optimizer uses per-intent admission and a host-bound
development suite. Proposal generators see the task family, parent,
diagnoses, and scoped evidence references. Each proposed development test
stays in the development lane. See the control-plane and memory documents
for the exact contracts and failure behavior.
[Control plane](CONTROL_PLANE.md)

## Research execution and evidence

Replay protocols bind an observation corpus to custody and constrain policy
inputs to evidence released before each decision. Synthetic and retrospective
results keep separate evidence lanes.

The benchmark planner verifies corpus files against their manifest,
constructs the paired schedule and reservations, and returns an authorization
proposal for review. The offline fixture runner journals observations and can
recover a publication from the journal. Recorded replay verifies its source
binding separately. The prospective host runner rechecks reviewed data rights,
the frozen protocol and pricing, and the exact signed owner authorization
before it reserves anything.

## Implemented data contracts

`src/agent_optimizer_lab/contracts.py` validates and serializes the shapes below. It does not run agents or decide whether a harness passed.

The models reject unknown fields, are frozen, and revalidate nested model instances. `ExecutionTrace.events` is a tuple. JSON event arrays still deserialize, and JSON output still uses arrays. Frozen models do not deeply freeze nested JSON dictionaries or lists. `model_construct()` and `model_copy(update=...)` skip validation and are not trusted construction paths at an execution boundary.

- **BenchmarkCase** — one task. `expected_output` stays with the evaluator and is not an agent-invocation field.
- **MetricResult** — resource consumption. An unknown measurement is `None`. Zero means the measurement was taken.
- **TraceEvent** and **ExecutionTrace** — ordered observable events stored in a tuple. Event types are open strings. The models have no fields for hidden reasoning, raw credentials, or sensitive payloads. Sequence numbers are unique and strictly increasing. An empty trace is valid.
- **ExecutionResult** — the agent run finished, failed, or timed out. `status="success"` is not an evaluation pass.
- **EvaluationResult** — an independent verdict. `passed` and `score` stay separate. This package does not define a passing score.
- **CaseRunResult** — one case after execution and, when the execution succeeded, evaluation or an evaluation error.
- **BenchmarkSummary** — counts, rates, and observed resource aggregates for one finished run.
- **ComparisonReport** — candidate-minus-baseline differences. It does not name a winner.

## Implemented adapter interface

`src/agent_optimizer_lab/adapters.py` defines `AgentAdapter` with `typing.Protocol`.

The adapter's responsibility is one synchronous call into an external harness. The framework does not own that harness's execution logic. The benchmark runner calls the interface. This protocol module does not run benchmarks.

Input is keyword-only `case_id` and `input_data`. `input_data` uses the existing `JsonValue` type. The method does not accept a `BenchmarkCase`, so `expected_output` is not available to the agent.

Output is the existing `ExecutionResult`. The returned `case_id` must match the requested `case_id`. This protocol does not check that match, validate the call, catch exceptions, enforce a timeout, or retry.

Structural typing means a concrete adapter does not inherit from `AgentAdapter`. A type checker accepts any object with a compatible `execute` method. The protocol is not marked runtime-checkable. It does not provide runtime validation, isolation, or authorization.

Execution and evaluation stay separate. `ExecutionResult.status` reports the run. An `EvaluationResult` is produced only by an evaluator. Provider adapters implement this protocol. The MCP service is a scoped
client interface. External harnesses can use the agent adapter contract.

## Optimization strategies

`src/agent_optimizer_lab/strategies/` is outside the benchmark core. The core package export, runner, evaluator, and contracts do not import it. A strategy does not receive an expected output or a benchmark verdict.

`StrategyAttempt` has three outcomes. `resolved` carries one complete output. `abstained` carries no output. `error` reports an internal failure. The reason is a machine-readable token. There is no confidence score.

`HybridExecutionAdapter` implements `AgentAdapter`. The strategy and the fallback each receive an independent copy of the caller's input, including nested dictionaries and lists. A mutation in either copy does not change the caller's object or the other copy. A resolution is returned without calling the fallback. A clean abstention calls the fallback exactly once. The fallback receives the original values, not a strategy-mutated copy and not a partial extraction.

An exception, an error outcome, a partial output, a missing resolved output, a non-JSON resolved output, an unknown outcome, a blank reason, a blank strategy id, or a return value that is not a strategy attempt becomes `status="error"` with the fixed message `optimization strategy failed`. The fallback is not called. The trace records that failure when the event fields are valid text.

A fallback `TimeoutError` becomes `status="timeout"` with the fixed message `adapter timed out`. Any other fallback exception becomes `status="error"` with the fixed message `fallback execution failed`. Neither message includes the exception text. Usage fields stay unknown. A returned execution error or timeout keeps its status, message, output, and usage, including unknown usage. A returned result whose case id does not match the request becomes `status="error"` with `adapter returned a mismatched case_id`. Its case id is not rewritten into a success. End-to-end `latency_ms` covers the strategy attempt and, when used, the fallback call. The trace records one fallback invocation for that call. That count is not a model-call count.

`tool_calls` still means provider tool invocations. The local strategy is not a tool call. A deterministic resolution records `tool_calls=0`, `model_calls=0`, `input_tokens=0`, `output_tokens=0`, and `cost_usd=0`. That zero is API usage, not a claim that local computation is free. Unknown fallback usage is not replaced with zero. An exception does not invent token counts or cost.

The trace uses the existing `TraceEvent` list. It records the strategy id, outcome, path (`deterministic`, `fallback`, or `error`), reason, strategy latency, fallback invocation count, and fallback latency when a fallback ran. Fallback trace events are appended after those three events, with their type, name, duration, and status unchanged.

`InventoryExtractionStrategy` is the first concrete strategy. Its id is `inventory-extraction-v1`. It is one executable hybrid strategy, not a general-purpose automatic optimizer. It resolves only two complete productions, after stripping outer whitespace. Keywords are case sensitive. A match is evidence for these productions only, not a universal semantic guarantee.

- `Move item code <item> to warehouse "<warehouse>".` Quantity, reference, and delivery date are null because this production has no slots for them and consumes the whole message.
- `item <item> qty <quantity> wh "<warehouse>" ref <reference> date <date>` All five fields are present. Quantity is ASCII `0` or an ASCII decimal integer without a leading zero, at most six digits. The date must be a real ASCII `YYYY-MM-DD`.

`<item>` and `<reference>` use uppercase ASCII letters and ASCII digits. `<warehouse>` is one to four title-case ASCII words inside one pair of straight double quotes. The quotes are the field boundary and are not stored. An unquoted warehouse, an unmatched quote, an embedded quote, a backslash, a trailing instruction, a non-ASCII digit, a leading-zero quantity, and a longer quantity do not match. Python's `int` accepts some non-ASCII digits, so the strategy never treats a converted number as ASCII unless the original token is exactly that decimal text. Anything else abstains, including corrections, a second action, or an ambiguous date. A missed match is not evidence that the missing field is null. Another task adds its own strategy module and passes it to the same hybrid adapter.

## Input transformation

An input transformation is not a deterministic task resolution. `OptimizationStrategy.attempt` may return an answer and skip the model. `InputTransformation.attempt` returns an input, or reports that the original input must be used, and some other `AgentAdapter` still executes the task. The transformation protocol is in `transforms/contract.py`. Its only decision input is `input_data`. It does not receive a case id, an expected output, an evaluation verdict, or an experiment label. The outcomes are `transformed`, `preserved`, and `error`. There is no confidence score.

`TransformingExecutionAdapter` accepts one transformation and one downstream `AgentAdapter`. It copies the caller input, including nested objects, through a JSON round trip. It calls the transformation once. A transformed attempt is delegated once with the replacement input. A preserved attempt is delegated once with a fresh copy of the original input. An error outcome, a malformed attempt, or an exception inside the transformation returns `status="error"` and the fixed message `input transformation failed`. The downstream adapter is not called and is not used as a silent recovery. A downstream `TimeoutError` becomes `downstream adapter timed out`. Another downstream exception, or a result that is not an `ExecutionResult`, becomes `downstream execution failed`. A mismatched case id becomes `downstream adapter returned a mismatched case_id`. Those messages do not include exception text. Known downstream token, cost, tool, and model measurements are kept. Unknown measurements stay unknown. End-to-end `latency_ms` includes transformation and downstream time. Downstream trace events are appended after transformation events. The local transformation is not a provider tool call.

`ScopeContextTransformation` is the first concrete transformation. Its id is `scope-context-v1`. It selects fictional grounded-QA documents by exact applicability metadata. It is not a semantic search engine, a general retrieval system, or a claim that every relevant sentence survives. Selection assumes trusted applicability metadata. The generic provider adapter still accepts string or `text` input.

## Tool execution

The tool package answers a question from one known public URL and is provider-agnostic. OpenAI request bodies live in `providers/openai_tool_requests.py` and do not import the SDK. Arm B replays the original input and the original output items, including reasoning ciphertext and the function-call id, because `store` is false.

The model may pass a server-side source id. It may not pass a URL, header, method, credential, or extraction pattern. Arms B and C call the same `ToolRegistry.extract`. `tools/http_transport.py` pins a GET to one validated address, checks every resolved address, verifies the certificate and SNI, and rejects redirects. DNS runs in a child process that the parent stops at the remaining deadline. Each socket call sets its timeout to the time still left. `make_live_transport` always refuses. A deadline expiry raises a timeout and is not stored as an acquired snapshot. Process startup itself is not interruptible. The transport is not a production SSRF boundary. Provider request duration is wall-clock time around `create`, not model inference time. Web text is stored as evidence. It does not authorize another tool call. The synthetic two-source case is not quality-comparable. Native domain filters do not enforce an exact URL.

## OpenAI Responses adapter

`src/agent_optimizer_lab/providers/openai_responses.py` implements `AgentAdapter` for the OpenAI Responses API. It is a provider-boundary integration. `agent_optimizer_lab/__init__.py`, the runner, evaluator, metrics, and comparison modules do not import it. The SDK is an optional extra named `openai`. The `dev` extra installs the same SDK so the offline tests can import its types. Importing the package, or the `providers` package, does not construct a client and does not import the SDK.

`OpenAIResponsesAdapter.from_environment` reads `OPENAI_API_KEY` only when it builds a client. A blank or missing key raises `ValueError` before any request. Tests inject a client or a client factory, so they do not need a key or the network. The real client uses the configured timeout and `max_retries=0`. The adapter does not retry and does not switch models.

`OpenAIResponsesSettings` holds the model, timeout, optional `max_output_tokens`, and optional `reasoning_effort`. The reasoning field is omitted when it is unset, because the adapter does not assume every model accepts it. The same settings object should be used for the baseline and candidate arms. The prompt text is the only intended difference.

`execute` accepts only `case_id` and `input_data`. From a JSON object it reads the string field `text` and substitutes the single placeholder `{{text}}`. Other input fields are not sent. A string input is sent as the message. Expected outputs, labels, and ground truth are not arguments and are not added to the prompt. The request sets `store=False`, `stream=False`, and `tools=[]`. It sends `reasoning` only when `reasoning_effort` is set. It does not send conversation history, a temperature, or provider Structured Outputs. The SDK client is not created at import time.

A completed response whose entire text is one JSON object is returned as that object. Any other completed text, including malformed JSON, a fence, or a JSON array, is returned unchanged as a string with `status="success"`. The evaluator then scores it. The adapter does not repair the text. An empty completed response, an incomplete response, a failed response, a refusal, or an unexpected response shape is `status="error"`. Available text and usage are kept. Provider failures become an `ExecutionResult` with a fixed phrase: timeout, connection failure, authentication failure, permission failure, rate limit, invalid request, and server error. The phrase does not include the exception text or request headers. A request that was sent still records latency and `model_calls=1`. `tool_calls` counts output items other than `message` and `reasoning`. An output list that contains only those two kinds is zero. A missing item type leaves `tool_calls` unknown.

Latency is the monotonic `time.perf_counter` interval around the SDK call, including a failed call, converted to milliseconds. Token counts come from the provider usage object. A missing count stays `None`. Cached input tokens, cache-write tokens, and reasoning tokens are not added on top of the stored input and output counts. `MetricResult` still cannot store total tokens, cached tokens, cache-write tokens, reasoning tokens, the response id, or the model ids. `OpenAICallDiagnostic` keeps those readings, the raw model text, the parsed object when the text is one JSON object, and whether the text is valid JSON syntax and a JSON object. Those flags are not the execution status and they are not the exact-match verdict. The diagnostic is provider-boundary state. It is not part of `AgentAdapter` or the core contracts, and it is not written into trace names.

`cost_usd` is an estimate, not an OpenAI invoice. The only configured rate card is standard GPT-6 Luna, read on 2026-11-25 from `https://developers.openai.com/api/docs/models/gpt-6-luna`: USD 0.10 per million uncached input tokens, USD 0.01 per million cached input tokens, USD 0.125 per million cache-write tokens, and USD 0.50 per million output tokens. Cached tokens and cache-write tokens are treated as disjoint subsets of input tokens. Uncached input is the remainder. Reasoning tokens stay inside the output count. The estimate is known only when both model ids are `gpt-6-luna` and the input, output, cached, and cache-write counts are present and consistent. No usage object leaves the estimate unknown. A partial or inconsistent usage leaves it incomplete. In both of those cases `cost_usd` is `None`.


## Anthropic Messages adapter

`providers/anthropic_messages.py` implements the same synchronous adapter
contract with an injected Messages client or a lazily constructed optional
SDK client. Its text and JSON-object output modes, timeouts, structured
errors, returned model checks, and cache-aware usage and price handling are
covered by offline fixtures. The host supplies the exact model and rate
card. Capability support depends on the configured provider boundary.

## Implemented evaluator interface

`src/agent_optimizer_lab/evaluators.py` defines `Evaluator` with `typing.Protocol` and one concrete scorer, `ExactMatchEvaluator`.

The evaluator's responsibility is to score a finished execution against a benchmark case. It receives the case, including `expected_output`. It does not call an agent and it does not modify the case. The benchmark runner calls the interface and owns boundary revalidation, exception handling, and orchestration.

`evaluate` is synchronous and keyword-only. Its arguments are `case` and `execution`. Its return value is `EvaluationResult`.

Structural typing means a concrete evaluator does not inherit from `Evaluator`. The protocol is not marked runtime-checkable. It does not provide runtime validation, isolation, or authorization.

`ExactMatchEvaluator` uses its own scores: 1.0 when the JSON values match and 0.0 otherwise. A matching output passes. Any other outcome this evaluator accepts fails. That pair of scores is not a package-wide passing threshold. Booleans are not numbers. Integers and whole-number floats compare as the same JSON number. Strings keep case and whitespace. Array order matters. Object key order does not. Comparison is recursive.

`execution.output is None` fails closed, including when `expected_output` is JSON null. The execution contract stores both a missing output and an explicit top-level JSON null as `None`. Nested JSON null is still compared.

This core module provides exact-match scoring. Dataset-specific evaluators
are registered at the benchmark boundary.

## Implemented benchmark runner

`src/agent_optimizer_lab/runner.py` defines `BenchmarkRunner`. It accepts an `AgentAdapter` and an `Evaluator` through its constructor and runs cases one at a time.

For each case it revalidates the case, copies `input`, and calls `execute` with `case_id` and that copy. `expected_output` is not an adapter argument. The returned execution is type-checked, revalidated, and copied again. A successful execution is then scored from independent copies of the case and the execution. `CaseRunResult` stores that execution and either an `EvaluationResult` or an `evaluation_error`. An unsuccessful execution is stored alone. The evaluator is not called, and no verdict is invented.

Invalid cases and duplicate case IDs raise before any adapter call. An empty batch returns an empty tuple. A raised `TimeoutError` becomes `status="timeout"`. Other ordinary exceptions from the adapter call become `status="error"`. An ordinary exception while revalidating, serializing, or copying a returned execution becomes that case's invalid execution result. The same boundary applies to a returned verdict: the runner revalidates it before serializing it, and a processing failure keeps the successful execution with an `evaluation_error`. Those generated results use unknown metrics, represented as `None`, and a fixed error phrase. Catching `TimeoutError` does not enforce a time limit. `KeyboardInterrupt` and `SystemExit` propagate. Later cases still run after a per-case adapter or evaluator failure. The boundary handlers do not wrap the rest of the runner.

Copies and revalidation stop an adapter or evaluator from changing the runner's snapshots through the objects it received. They do not create a process sandbox. The runner does not aggregate metrics, compare candidates, retry, or run cases in parallel.

## Implemented aggregation and comparison

`summarize` in `metrics.py` reduces a sequence of `CaseRunResult` values to a `BenchmarkSummary`. `compare` in `comparison.py` aligns two such sequences by case id and returns a `ComparisonReport`.

Overall pass rate is passed cases divided by every case, including execution errors and timeouts. Evaluated-only pass rate divides by cases that produced a verdict. Evaluation coverage divides evaluated cases by every case. An empty benchmark leaves those rates and resource coverage as `None`. A failed verdict is counted separately from an evaluator error. Unknown resource measurements stay out of the observed sum and mean. A measured zero is kept. Observed sums from a partial sample are not described as complete benchmark totals. Each resource aggregate checks its own coverage: measured cases divided by measured plus unknown cases, or `None` when both counts are zero. Monetary sums, means, and differences stay `Decimal`. They use a fixed 28-significant-digit, half-even context, so a caller's decimal precision does not change them. Division can round. Overflow is rejected instead of stored as a non-finite value.

`compare` requires the same set of unique case ids and accepts either order. It rejects missing, additional, duplicate, and invalid results. Equal case ids do not prove that the inputs, expected outputs, evaluator configuration, or execution conditions matched. Those conditions are the caller's responsibility. Absolute differences are candidate minus baseline. Relative resource change divides that difference by the baseline sum, and it is `None` when the baseline sum is zero or either run lacks complete coverage for that metric. Partial totals are not compared. Verdict transitions keep pass, fail, and unavailable distinct, and every case is retained. The report has no winner and no composite score. Results are not rounded for presentation. Monetary division can round inside the fixed decimal context described above.

## Repository map

| Path | Responsibility |
| --- | --- |
| `src/agent_optimizer_lab/{contracts,adapters,evaluators,runner,metrics,comparison}.py` | Evaluation core and stable import surface |
| `src/agent_optimizer_lab/{providers,strategies,transforms,routing,composition,tools}/` | Provider and harness integrations |
| `src/agent_optimizer_lab/{optimization,research,memory.py}` | Bounded search, experiment evidence and replay |
| `src/agent_optimizer_lab/datasets/` | Versioned benchmark manifests and dataset-specific boundaries |
| `src/agent_optimizer_lab/{runtime,service,sdk.py,cli.py}` | Governance, jobs, operations interfaces, and client entry points |
| `docs/`, `tests/` | Documentation, research packages and regression checks |

The offline test suite covers core contracts, trusted fixture integrations,
integrity checks, and negative authorization paths.

## Managed answer evaluator compatibility

Provider answer studies can bind published normalized-string, JSON answer-field, schema or combined evaluator revisions. Object tasks bind schema and JSON-field evaluators; incompatible pairs are refused at linking. The evaluator definition participates in the immutable suite digest and the task's evaluator digest. The worker calls the same comparison function as preview. Expected values stay in the host evaluator and are excluded from dispatch inputs. Legacy exact-match suites omit the additive evaluator field and retain their prior policy digest.

## Provider-assisted optimization, held-out evaluation and Research Playground

These services live in `service/provider_optimization.py`, `service/provider_holdout.py` and `service/research_playground.py`. They reuse the runtime gateway, the execution ledger, managed studies, research assets and the job queue. They add no new trust path.

- **Research candidates.** `ResearchCandidate` in `runtime/gateway.py` derives from a registered, study-eligible parent. Only `system_prompt`, `max_output_tokens` and `reasoning_effort` may differ. Its version is `research-candidate`, and its configuration digest is the parent's. The candidate is never written to the runtime registry. Research authorization must bind the derived strategy, and the gateway rechecks that inside the dispatch transaction.
- **Generation.** The generator is a registered strategy on a separate task of the same project. Its output schema is the canonical proposal (`provider-object-v1`). `GET /v1/optimization-proposal-schema` serves that schema. New plans use protocol `aolab-candidate-generation-v2`: the plan freezes a narrowing of the canonical schema to the approved operations, with only the unchanged sentinel for fields no approved operation changes, and the generator is dispatched as a research candidate carrying it. The gateway admits a candidate output schema only when it narrows the parent's (`ObjectSchema.narrows`). In v2, a non-target field that repeats its current value is recorded in `normalized_fields` and read as unchanged; a different value is rejected with `offending_fields`. Stored v1 plans keep v1 semantics. It receives the objective, the constraints, the baseline settings and development evidence: per-arm scores, usage and rejection reasons. Validation rejects unknown operations, mixed changes, unchanged or longer prompts under compression, out-of-range limits and duplicates. Model output is data and is never executed.
- **Shared accounting.** Every request of one optimization uses the request-ID prefix `opt-<digest>-`. A budget guard runs inside the ledger's admission and dispatch transactions. It sums the prefix's accounted usage (unresolved reservations at full value, settled requests at measured cost) and refuses anything that would exceed the approved requests, model calls or cost. Held-out runs use `hold-`, the playground `play-`, and each has its own approval.
- **Determinism and recovery.** Each step (baseline, generation, candidate, evaluation, iteration, stop) is an immutable digest-checked record keyed by its position. A resumed job replays the records. A ledger attempt without a record is treated as uncertain: the run stops and does not dispatch again.
- **Diagnosis.** `service/optimization_diagnostics.py` derives an explanation from a verified plan and report on request (`GET /v1/provider-optimizations/{id}/diagnosis`). It is never stored and does not change the report digest. Published held-out reports of the recommended candidate are listed in it (`recommended-held-out-reported`), so it does not ask for another held-out run; held-out results never change the development report. Records without `offending_fields` are explained from their stored proposal with the semantics of the protocol that validated them.
- **Research history.** `service/research_history.py` serves `GET /v1/research-history?project_id=…&project_version=…` under the same project read scope as the reports. It is a derived read model, rebuilt on each request from the stored study, optimization and held-out records. Each report is read through its verifying loader. Nothing is written and no report changes. One entry per record gives:
  - the kind, status, outcome and evidence label;
  - the split and the exact suite, dataset and evaluator references;
  - the strategies with provider and model;
  - requests, model calls, and measured and ledger-accounted cost;
  - generation overhead;
  - baseline and candidate arm metrics.

  A record whose plan or report fails verification is listed with `integrity: failed` and no metrics. A missing report gives `unavailable`. Reports state no uncertain reservations, so `uncertain_usd` is always null and the dashboard shows it as not stated. Overview, Analytics and Experiment Memory read this one model, so the three views cannot disagree, and Analytics groups totals by evidence kind. The diagnosis uses the same `held_out_references` helper to list published held-out reports.
- **Next steps after evaluation.** For a candidate that was evaluated but not recommended, the diagnosis maps each eligibility reason to a fixed next step. Examples are the quality or reliability gate, a cost, latency or token ceiling, incomplete measurements, and a kept baseline. None suggests lowering a gate, changing ceilings or using held-out cases.
- **Report format.** Format 2 adds arm `input_tokens` and `output_tokens`, read from ledger receipts whose digests verify. Format 3 adds the error code of each case that did not execute. A run whose baseline has no measurable evidence stops with `baseline-unavailable` before any generation. `format_version` is omitted when it is 1, so format 1 reports keep their digests, and recovery rebuilds a report with its recorded format.
- **Selection.** `optimization/selection.py` applies the chosen profile, including `token-constrained`, with quality and reliability floors. The report recommends, preserves the baseline or abstains. Its `promotion` field is always `not-performed`.
- **Held-out independence.** A held-out plan needs the recommended candidate, a published dataset and evaluator with evaluation cases, no shared case IDs or inputs with development, and an approval ID different from the optimization's. Plans and reports carry digests and counts, never expected values or case text.
- **Playground.** One input, a preview digest, explicit confirmation and a cost ceiling. The receipt stores metadata. The output is returned to the caller and not retained, and a replay returns the receipt without the output.

Evidence kind follows the host mode: `synthetic-fixture` for fixture transports, `measured-provider` for the HTTPS transport, `unverified` otherwise. The Workstation labels it everywhere.

## Comparative evaluation

`service/comparative.py` freezes external or managed prompt finalists against a common classified task and exact-match development evaluator. It constructs a seeded paired schedule and relies on the existing worker, runtime gateway, credential vault and transactional reservations. Held-out case bodies are stored separately from exported plan summaries. `service/comparative_metrics.py` builds an independently versioned report. See the [API, custody and method details](research/comparative-prompt-optimization/IMPLEMENTATION.md).

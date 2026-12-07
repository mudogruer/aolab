# Provider integration and controlled smoke plans

Official references were consulted on 2026-11-29. The protected path
uses direct HTTPS JSON with system TLS verification, fixed destinations,
no redirects, no environment proxies and one transport attempt.
The request identity binds canonical body bytes, destination, method,
and timeout cap. The transport uses one monotonic budget for nonblocking
TCP connection, TLS handshake, writes, and response reads. Each socket wait
uses the remaining time, including waits between partial deliveries.
Timeout closes the local connection and does not retry. A request already
accepted remotely may still complete, so the ledger retains its
reservation when the result is uncertain.

System DNS and trust-store loading are synchronous platform operations.
They can delay the return past the deadline. An expired budget prevents
starting TCP after DNS and prevents sending a request after any preceding
stage. The transport starts no background resolver or HTTPS worker. This
is an elapsed-time budget for socket I/O subject to OS scheduling, not a
hard guarantee for blocking system calls. TLS framing, remote processing,
tokenization and retention are provider-specific. The existing historical adapters
retain the SDK path tested with OpenAI Python 3.60.0 and Anthropic
Python 2.14.0.

| Provider | Official sources and implemented contract | Account-specific verification |
| --- | --- | --- |
| OpenAI | Responses with `store=false`, Models and API bearer keys. [Responses](https://platform.openai.com/docs/api-reference/responses/create) · [Models](https://platform.openai.com/docs/api-reference/models/list) · [Authentication](https://developers.openai.com/api/reference/overview) | Verify returned snapshot, accepted reasoning effort, cache-write telemetry and standard pricing. Native tools are disabled. |
| Anthropic | Messages, Models and structured output. [Messages](https://platform.claude.com/docs/en/api/messages/create) · [Models](https://platform.claude.com/docs/en/api/models/list) · [Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) | Verify schema and account support. The initial path disables thinking and explicit cache creation. It normalizes uncached input, cached reads, and short and long writes. |
| Gemini | Developer API key, GenerateContent structured output and Models. [GenerateContent](https://aistudio.google.com/api-reference/generate-content) · [Models](https://aistudio.google.com/api-reference/models) · [Authentication](https://aistudio.google.com/docs/get-started) | Verify exact `modelVersion`, implicit cached input, and schema support. The initial path requires a known non-reasoning snapshot and handles safety blocks. |
| Mistral | Native Chat Completions with schema output, Models and API bearer keys. [Chat](https://docs.mistral.ai/api/endpoint/chat) · [Models](https://docs.mistral.ai/api/endpoint/models) · [API keys](https://docs.mistral.ai/admin/identity-access/api-keys) | Verify workspace permissions, returned snapshot and completeness of token readings. The initial path requires a known non-reasoning snapshot. |

OpenAI and Anthropic document service principals and workload identity.
Anthropic documents official OAuth beta and CLI sign-in. Mistral
documents service account API keys and workload federation. Google's
Vertex AI uses ADC and service accounts for the separate Vertex endpoint.
AOLAB's current connectors are API-key-only. [OpenAI federation](https://developers.openai.com/api/docs/guides/workload-identity-federation) · [Anthropic authentication](https://platform.claude.com/docs/en/manage-claude/authentication) · [Mistral service accounts](https://docs.mistral.ai/admin/identity-access/service-accounts) · [Vertex authentication](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/start/gcp-auth)

## Architecture decisions

Direct adapters preserve wire custody and provider-specific measurements.
A compatibility layer such as LiteLLM offers broader model support
and cost mapping. The proxy introduces another credential trust boundary,
and its automatically updated cost map differs from AOLAB's immutable
owner-verified pricing. Future adoption needs pinned dependencies,
license review and measurement-fidelity checks. The current
implementation shares request construction with the historical
adapters and keeps the protected transport small.
[LiteLLM cost map](https://docs.litellm.ai/docs/proxy/model_cost_map)

Estimates use owner-verified decimal USD rates. AOLAB reserves the
verified hard input bound, requested output and applicable maximum
rates, including configured caches. Separate reasoning billing and
tools can be represented in price records. The initial execution path
admits only tool-free work with bounded output and reasoning included
in that bound. Unknown or contradictory costs retain reservations.
Provider invoices and provider-side account caps remain authoritative.

## Controlled live smoke plans awaiting separate approval

Each plan uses one fictional request, zero retries, a 15-minute grant,
one model call, zero tools and a USD 0.50 ceiling. Choose a snapshot
whose verified full reservation fits, with its own connection,
credential revision, grant and reviewed request. Use the single
`answer` schema and set provider-side spending limits before approval.
A refused preflight leaves the plan unexecuted.

| Plan | Checks after the one admitted request |
| --- | --- |
| OpenAI Responses | Confirm snapshot, strict output, response ID, input/output, cache and reasoning counters where reported, and standard-tier accounting. |
| Anthropic Messages | Confirm snapshot, `end_turn`, strict output, uncached/read/create counters, and workspace accounting. |
| Gemini GenerateContent | Confirm model version, finish reason, strict output, cached and output counts, and Developer API billing applicability. |
| Mistral Chat Completions | Confirm snapshot, finish reason, strict output, prompt and completion usage, and workspace billing applicability. |

Preserve plan and receipt digests and a redacted result for independent
review. If the response is uncertain, look up the original identity
and retain its reservation. These smoke plans are unexecuted.

## Explicit combined-context evidence

The context-derived path admits an immutable OpenAI or Mistral snapshot only when its owner-registered model record includes a matching ContextBoundVerification. This record pins the model name, verified combined context ceiling, request contract, source and verification date. Both input/output inclusion and reasoning inclusion must be explicitly attested. Discovery and a documentation URL alone cannot supply this evidence. The request contract names the provider envelope and the output kind: `openai-responses-stateless-text-v1` or `-object-v1` for OpenAI Responses, and `mistral-chat-completions-stateless-text-v1` or `-object-v1` for Mistral Chat Completions. A text attestation cannot admit a structured-object request, or the reverse, and one provider's contract cannot admit another provider's request. Anthropic and Gemini models still need an explicit input bound.

An OpenAI request disables truncation and uses an explicit output limit with the configured supported reasoning effort of none. A Mistral request is admitted only for a model registered with `reasoning: false` and a strategy without a reasoning effort. Its Chat Completions body is unchanged and carries no truncation field; the explicit `max_tokens` bounds the output. The output limit must leave at least one token of the context for input. Reservation charges the entire combined ceiling at the maximum input/cache rate, plus the requested output at the maximum output rate. This intentionally reserves conservatively even though the combined response limit is smaller than the sum of those separate reservations. Connection and project admission still apply. Returned partial usage that contradicts a bound is invalid, and unknown or uncertain usage retains the reservation. Existing explicit input-bound profiles retain their admission behavior. The connection's `max_input_tokens` limit must be at least the combined context; otherwise the request is refused with `provider-context-bound-unavailable`.

The OpenAI implementation follows the documented output ceiling including reasoning and disabled truncation behavior. The Mistral path relies only on the owner's attestation and the post-call usage check: prompt plus completion tokens above the combined context, completion tokens above the output limit, or a total that differs from their sum is invalid usage and retains the reservation. Exact snapshot capabilities still require owner verification. The new tests use fictional snapshots and prices. In the provider setup wizard, a Mistral model can choose **Input bound: Verified combined context bound**. The wizard then records no input limit, asks for the combined context source and a confirmation that the bound covers prompt and completion tokens, and sets the connection input limit to the combined context. One profile attests one envelope, so the wizard registers two profiles for the snapshot with the same pricing: `<connection>-model` for text answer requests and `<connection>-model-object` for structured object requests such as the optimizer generator's. [Responses reference](https://developers.openai.com/api/reference/resources/responses/methods/create) ? [Reasoning and context](https://developers.openai.com/api/docs/guides/reasoning)

## Provider error categories

The HTTPS transport maps an unsuccessful response to an actionable code. The observed HTTP status and, where present, an allowlisted provider identifier (`error.code`, `error.type` or `error.status`, then top-level `code` or `type`; at most 64 characters of `[A-Za-z0-9_.-]`, non-numeric preferred) are kept in telemetry. Response messages are never kept, and a value equal to the credential is dropped.

| Observation | Code | Outcome |
| --- | --- | --- |
| 401 | `provider-authentication-failed` | Failed, not processed |
| 402, or `insufficient_quota` | `provider-billing-rejected` | Failed, not processed |
| 403 | `provider-permission-denied` | Failed |
| 404 | `provider-model-unavailable` | Failed |
| 413 | `provider-request-too-large` | Failed |
| 400 and 422 | `provider-invalid-request` | Failed |
| 429 | `provider-rate-limited` | Failed |
| 5xx | `provider-service-failure` | Uncertain: may have been processed |
| Other statuses | `provider-http-failure` | Uncertain |
| 408, or no complete response in time | `provider-timeout` | Uncertain |
| 3xx | `provider-redirect-refused` | Failed; redirects are never followed |

An uncertain outcome keeps the full reservation and is never retried. The dashboard labels it "No confirmed result · uncertain", and uses "Timed out" only for an actual timeout.

## Setup presets

A preset is versioned data in the dashboard that fills the setup form. It records the source URLs and the date the owner verified them against the provider's documentation. The owner still opens the sources and attests every value before registration, and the wizard warns when a preset is more than 30 days old. There are two presets, both verified 2026-12-06:
- Mistral `ministral-3b-2512` (preset v1): input and output USD 0.10 per million tokens, cached reads priced at the input rate because no cached rate is listed, and a 256K combined context read as 262,144 tokens.
- OpenAI `gpt-5.4-nano-2026-03-17` (preset v1): USD 0.20 input, 0.02 cached input and 1.25 output per million tokens, no cache-write rate, 400,000 context, an explicit 272,000 input bound and 128,000 maximum output. It is a reasoning model with efforts none, low, medium, high and xhigh; reasoning tokens are billed as output. Strategies pin the least effort (`none`). OpenAI marks the snapshot deprecated.

A preset is not evidence that the account can use the model; discovery and a reviewed request establish that. Both were used live on 2026-12-06 in an owner-authorized validation with fictional data.

## Credential rotation

A connection revision pins one credential revision, and only the current connection revision admits execution. Storing a replacement creates a new credential revision and supersedes the old one, so the enabled connection stops admitting requests until it is rotated. The Providers page guides the rotation from server records, so an interrupted rotation resumes:
1. store the replacement;
2. register a disabled connection revision that changes only the credential;
3. verify it with discovery;
4. activate it;
5. revoke the earlier credential revisions.

Strategies that pin an earlier connection or credential revision are listed as affected bindings and are never rebound automatically. In setup, a failed discovery leaves later steps Blocked until a replacement credential is stored and verified.

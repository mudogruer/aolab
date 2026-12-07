# Protected control plane

The offline optimizer and archived pilots use the local control plane
described below. The private operating service uses a separate durable
runtime ledger. It claims an exact scoped request and checks quota,
configuration and expiry in SQLite before a registered backend factory
can open. A replay returns metadata for the original claim. The durable
registry tracks owner-governed promotion and rollback separately from
research.

The prospective research executor independently binds the whole frozen
study to an authenticated approval, rights decision and reviewed prices.
It commits each planned slot's reservation before constructing an
adapter and retains interrupted dispatch state.

## Local control plane

The host owns `ProtectedControlPlane`, its `ControlPolicy`, the evaluator,
and the backend registered for each permitted provider, model, and deployment
configuration digest. Review one
`ExecutionIntent` and provide one `ExecutionApproval` bound to its digest and
policy version. The intent includes the deployment configuration, dataset and
evaluation protocol hashes, canonical visible input hash, strategy, scope,
case identity, iteration, and budget reservation. The optimizer-facing
`AuthorizedAdapter` can execute that operation once. Admission checks reject
missing and reused approvals, input substitution, disallowed identities,
expired approval, or exhausted resources before backend dispatch.

The host calculates the reservation before signing off on the intent. The
same lock protects attempt admission, in-flight reservations, settlement,
and ordered audit events. The control plane counts one dispatch and consumes
its permit before calling the backend. Backend telemetry separately reports
zero or one model call for the dispatch. The control plane records a settlement
breach for missing, malformed, excessive, or contradictory call counts, such
as zero accompanied by positive model-token usage. It preserves valid usage
measurements and blocks further dispatch. Already admitted calls can finish.
The control plane settles available costs from the trusted backend separately
and keeps the approved reservation when cost is unknown. Costs above the
reservation also block further dispatch. The ledger is local to one control
plane instance in one process. A second process or machine would need a shared
authoritative ledger. A restart requires the host to reestablish spending and
approval history before any live use.

The admission deadline is checked before dispatch. The backend receives the
lesser of its configured call timeout and the remaining approval time. The
trust boundary relies on the host's backend to apply that timeout at the
transport. An overrun is recorded on return and keeps its usage measurements.
Python cannot interrupt a blocking cooperative backend through this interface.

The host alone applies a `CandidateReview`. Promotion requires both an explicit
owner decision and a verifier installed by the host when it constructs the
control plane. `MemoryPromotionVerifier` resolves an exact experiment ID and
version, checks the serialized record digest and evaluated coverage, and
requires an owner-approved empirical `PASS` with a verified run. The strategy
ID, strategy version, deployment configuration, evaluation protocol, scope,
task family, dataset ID, digest and revision, and provider/model must match.
The verifier checks the raw bytes of every referenced artifact against the
record using artifact paths supplied by the host. Verification failure leaves
the active promotion and approval history intact. Rollback requires the active
configuration's digest and restores the preceding promotion for that scope.
Spending history, budget, and policy persist across promotions. The audit records
the bound evidence digest and decision reasons without artifact paths,
raw inputs, or credentials.

Keep host authority and backend references out of optimization-facing code.
The Python boundary is cooperative. Hidden calls by hostile backend code would
require system isolation and mediated I/O to detect or prevent. Hashes establish
byte identity. Evidence validity still depends on custody, provenance, and the
evaluation protocol.

# Provider custody and operations

Use the existing example service for the offline fixture workflow.
Install `.[api,multi-provider]` for the configured host. Its `serve`
and `work` commands share the same private SQLite state. The default
host listens on loopback and leaves provider network access disabled.

Set `AOLAB_VAULT_MASTER_KEY_FILE` to a protected file containing one
base64-encoded, randomly generated 32-byte key. Keep the key outside the
checkout, database and artifact directories. Restrict it to the
authorized service user. Use separate keys for separate trust
environments. Issue a scoped AOLAB bearer with the host's
`init --key-id` command and keep it in the operator secret store.
For example, run `python -m agent_optimizer_lab.service.host --state
<private-sqlite-path> serve` against the selected state file.

Provider management requires a global owner bearer and either direct
loopback or HTTPS. Configure Uvicorn to trust only the designated proxy
when using TLS termination. Keep ingress private and request-body
logging disabled.

1. Register a project and its permitted strategies and models.
2. Register a disabled connection, store its first credential revision,
   and set project and model permissions.
3. To send authenticated model-list requests, start the host with
   `--allow-model-discovery` and explicitly run diagnostics. Catalogues
   carry only facts returned by the provider.
4. Register verified pricing and capability profiles and an enabled
   connection revision. Use `provider-text-v1` and `provider-answer-v1`
   task contracts with the `provider-structured-text` adapter.
5. Register the immutable strategy with its provider binding and
   issue a matching scoped grant. The host requires
   `--allow-provider-inference` for provider dispatch. The Playground
   reviews the exact protected decision before submission.

For development studies, give the API and worker the same validated
`--synthetic-suite` file. Pin its digest and the independent exact-match
evaluator digest on the task. Study execution requires
`--allow-provider-research`, the inference flag on the worker, and a
separate owner approval of the exact frozen plan. Preflight checks the
whole schedule against one ledger snapshot. Project requests, model
calls, and USD and each connection's requests and USD use the same
lifetime accounting as dispatch. This includes unsettled reservations
and settled measurements when available.

Approval rechecks remaining capacity and commits together with queue
insertion under the SQLite write lock. A failed queue insertion rolls
back the approval. Replaying an already queued approval returns the
original receipt. Capacity checks do not hold quota for the study.
Other work can spend capacity after preflight, approval, or between
attempts. Dispatch still checks and reserves each attempt atomically.
Clients can request structured capacity refusals with
X-AOLAB-Capacity-Details: 1. Runtime and study refusals include actionable
project-local amounts. A global owner bearer is required to see exact
shared connection amounts. The default V1 error envelope stays compatible
with existing clients. The checks leave the schedule intact.

The worker lease exceeds the maximum one-hour plan lifetime. It checks
cancellation and deadline before each attempt and stops after an
uncertain dispatch or refusal. The dashboard reports job lifecycle and
scientific outcome separately. Attempted counts journaled dispositions
and can include refusals that never reached a provider. Scored counts
available exact-match verdicts, including incorrect answers. A study
with incomplete required evidence is inconclusive and abstains from
recommending a candidate.

A dead worker leaves an interrupted job at lease expiry. The protected
recovery endpoint reconstructs a terminal job's report from its
journal without dispatch. If an interruption separates a ledger
receipt from a journal write, that verdict remains unknown. Existing
published artifacts retain their original bytes and digest.

The existing V1 report, recovery, and progress routes keep their original
wire shapes. Report and recovery responses project the effective selection
into the V1 contract. Study report-view and recover-view responses expose
the effective outcome and selection alongside the separately labeled
recorded_artifact and its artifact_sha256. Verify the archived digest
against that recorded artifact. A historical recommendation is preserved
as recorded evidence, while an incomplete comparison has an effective
decision of abstain. The dashboard uses the view for decisions and labels
the recorded artifact as reference material. The progress-view route adds
disposition counts. Request include_comparison=true on report-view for
the additional per-arm display metrics. Input and output tokens come from
runtime receipts that match the recorded study intent and receipt digest.
Unavailable or incomplete arm metrics remain unknown. The opt-in response
does not alter the default report view, the artifact digest, or selection.

## Vault boundary and recovery

AES-256-GCM protects against plaintext disclosure when a database leaks
without the key. Credential ciphertext version 1 authenticates the
provider, connection, credential identity and revision. An authorized
runtime with the key can decrypt credentials. Compromise of that runtime
or both stores therefore defeats the vault boundary.
[Cryptography AEAD reference](https://cryptography.io/en/latest/hazmat/primitives/aead/)

Back up the key separately in the operator secret store. SQLite backups
may contain encrypted secrets. Restore into a new directory. The
restore program verifies the source archive and quarantines credentials
and study approvals before publishing the restored database. The
quarantine changes the restored bytes.

Reconcile revisions and external revocations against the provider and
latest custody records. Prefer provisioning a new key revision.
After explicit reconciliation, the host's `recover-credential` command
can unlock one current revision with the correct key and
`--confirm-reconciled-revocations`. Revoked revisions remain revoked.
Restored study approvals stay quarantined.

For master-key replacement, stop both services, back up the old state
and key independently, install the new file, and provision new provider
credential and connection revisions. Earlier ciphertext requires the
old key. Update affected strategy bindings, grants and plans. Provider
key rotation or disablement blocks new admissions against the old
binding. An already-dispatched HTTPS request may finish remotely.

## Container verification

The existing fixture Compose stack stays the default. Combine
`compose.yaml` and `compose.providers.yaml` for the configured host.
Set `AOLAB_VAULT_KEY_SOURCE` to a protected host file readable by
UID 10001. The override uses an optional hash-pinned vault build
and mounts the same key file into the API and worker, with
provider outbound flags omitted. The worker remains isolated from
the network. A reviewed provider research deployment needs explicit
worker network and suite configuration.

This configuration is verified in CI by `ci/docker_verification.sh`. The CI run used a disposable key, a separate image and project, and port 8082. On another Linux Docker host, use the same isolation:

```sh
export AOLAB_IMAGE=aolab:providers-review
export AOLAB_HTTP_PORT=18081
docker compose -f compose.yaml -f compose.providers.yaml -p aolab-providers-review config --quiet
docker compose -f compose.yaml -f compose.providers.yaml -p aolab-providers-review build api
docker compose -f compose.yaml -f compose.providers.yaml -p aolab-providers-review up -d --wait --no-build
curl --fail http://127.0.0.1:18081/ready
curl --fail http://127.0.0.1:18081/dashboard
```

Verify packaged assets and CSP, protected metadata over trusted HTTPS,
disposable vault writes, restart and backup/restore quarantine.
[Base deployment procedure](DEPLOYMENT.md)

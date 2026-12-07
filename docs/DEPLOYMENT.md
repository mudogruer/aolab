# Private single-host deployment

The Compose bundle runs the AOLAB API and a separate SQLite job worker. Both
services run as UID and GID `10001`, with read-only root filesystems and a
shared private data volume. The API listens on host loopback. The worker
has no network. The shipped host configuration registers the fictional CV
integration and runs its deterministic adapters and offline research jobs.

## Install and start

Use an existing Ubuntu server with Docker Engine, BuildKit, and the Docker
Compose plugin. Install Docker from its supported Ubuntu packages. Use a
dedicated host operator account with access to the selected Docker daemon.
Check out the private repository and pin an independently reviewed revision.

```sh
git clone "$AOLAB_REPOSITORY" agent-optimizer-lab
cd agent-optimizer-lab
git checkout --detach "$AOLAB_RELEASE_COMMIT"
docker version
docker compose version
docker compose -p aolab config --quiet
docker compose -p aolab build api
docker compose -p aolab up -d --wait --no-build
```

The build downloads the digest-pinned Python base image and SHA-256-pinned
wheels from public registries. The application image includes the API and
the worker. Set `AOLAB_IMAGE` to keep a named application image for each
release and `AOLAB_HTTP_PORT` to change the host port, which defaults to
`8080`. Use the same Compose project name for future operations on a
particular volume. Tags name a local build and should reference an exact
image when used for rollback.

On a network with an organizational PyPI trust root, build with a public
CA certificate bundle mounted for the dependency installation step. For
example, the Docker host can provide its system trust bundle.

```sh
docker build --secret id=pip_ca,src=/etc/ssl/certs/ca-certificates.crt \
  --tag aolab:local .
docker compose -p aolab up -d --wait --no-build
```

After the image is built, Compose starts it from the local image store. The
API and worker share the `aolab_data` volume for project and task definitions,
strategy history, scoped policies, research metadata, jobs, quota accounting,
and execution audit events. Compose initializes `/data` with owner-only
permissions. SQLite and any configured custody artifacts belong under `/data`.
Keep protected source material outside the image build context and restrict
access to the daemon, volume, configuration, and backups.

## Credentials and health

Set `AOLAB_KEY_FILE` to an unused path inside a private directory outside
the checkout. `exec` emits a newly issued bearer key to that file on the
host. Keep it in the application or operator secret store. AOLAB stores a
verifier in SQLite. Use the scoped `execute` role for the example client.

```sh
umask 077
test ! -e "$AOLAB_KEY_FILE" && \
  docker compose -p aolab exec -T api python -m agent_optimizer_lab.service.example \
    --state /data/aolab.sqlite3 init --key-id example-client --role execute \
    > "$AOLAB_KEY_FILE"
export AOLAB_KEY_FILE

curl --fail --silent --show-error http://127.0.0.1:8080/health
curl --fail --silent --show-error http://127.0.0.1:8080/ready
docker compose -p aolab ps
```

`/health` checks the application process. `/ready` checks the registry store.
API health in Compose uses readiness. The worker probe checks its local job
schema alongside Docker's process status. An interrupted job remains
inspectable and a potentially dispatched operation keeps its durable claim.

To rotate a key, issue a new key ID into an unused protected file, update the
client secret, verify the client connection, and revoke the old key ID.

```sh
test ! -e "$AOLAB_NEW_KEY_FILE" && \
  docker compose -p aolab exec -T api python -m agent_optimizer_lab.service.example \
    --state /data/aolab.sqlite3 init --key-id example-client-next --role execute \
    > "$AOLAB_NEW_KEY_FILE"

docker compose -p aolab exec -T api python -m agent_optimizer_lab.service.example \
  --state /data/aolab.sqlite3 revoke-key --key-id example-client
```

Issue an `operator`, `research`, or `owner` key only for the actions that role
requires. Protected registration and approval operations pass through the
service and its role checks. For a different application, install its
adapter and validated input/output contracts in the host configuration,
register its project/task/strategy versions, and issue scoped keys and
runtime authorizations. The supplied entry point handles the fictional
project and leaves live provider access outside the deployment.

## Connect an application

Install the AOLAB package from the same checkout in a Python 3.12+ virtual
environment. The typed SDK uses the standard library for HTTP. Run the
following locally against the loopback port to verify the example.

```python
import os
from pathlib import Path
from uuid import uuid4

from agent_optimizer_lab.sdk import AOLAB
from agent_optimizer_lab.service.example import (
    EXAMPLE_AUTHORIZATION_ID,
    example_request,
)

key = Path(os.environ["AOLAB_KEY_FILE"]).read_text(encoding="utf-8").strip()
client = AOLAB("http://127.0.0.1:8080", api_key=key, timeout=10)
request = example_request(f"deploy-check-{uuid4().hex}")
result = client.execute(request, authorization_id=EXAMPLE_AUTHORIZATION_ID)
assert result.status == "executed" and result.output is not None
print(request.request_id, result.output)
receipt = client.execution_status(
    request.scope, request.request_id, authorization_id=EXAMPLE_AUTHORIZATION_ID
)
assert receipt.state == "settled"
```

Keep the exact request identity and deadline for idempotent retries. The
receipt stores execution and resource metadata. The initial successful
response contains the output. Under metadata-only retention, a replay
returns the receipt with no saved output. The fixture measures model and
tool calls, estimated cost, and latency with explicit unknowns where a
measurement is unavailable.

## Private ingress and TLS

For local clients, leave the loopback port bound as shipped. For a remote
client, terminate HTTPS using a host reverse proxy with an owner-managed
certificate. Restrict the host firewall to the administration network and
the private application network or VPN. Permit only the required HTTPS and
administration ports. The Docker backend stays on loopback. An SSH port
forward is suitable for an operator's temporary private access.

For example, a host-level Nginx TLS virtual host can proxy the private API
hostname to the loopback port. Supply your own hostname and certificate paths.

```nginx
server {
    listen 443 ssl;
    server_name aolab.example;
    ssl_certificate /etc/ssl/aolab/fullchain.pem;
    ssl_certificate_key /etc/ssl/aolab/privkey.pem;
    client_max_body_size 1m;
    access_log off;

    location / {
        proxy_set_header Host $host;
        proxy_set_header Authorization $http_authorization;
        proxy_pass http://127.0.0.1:8080;
    }
}
```

Continue using scoped bearer authentication over TLS. Keep bearer values
out of URLs, command arguments, shell traces, reverse proxy logs, and
repository files. The API bridge publishes only to host loopback. Set
`AOLAB_API_INTERNAL=true` to limit the API bridge to an internal Docker
network. For a container-only installation, also omit the host `ports`
mapping. Access that instance through `docker compose exec` and its
container loopback. Any future remote provider or
network adapter requires explicit host permission and an egress policy for
its allowed destinations.

## Restart, upgrade, and rollback

Restart both services against the existing volume and then check readiness
and a previously issued receipt.

```sh
docker compose -p aolab restart
docker compose -p aolab ps
curl --fail --silent --show-error http://127.0.0.1:8080/ready
```

Before updating, retain the current image ID and checkout revision. Take and
verify a quiesced backup using the procedure below. Run the new image
against an isolated restored volume and validate the schema, readiness,
scoped access, and expected integration. AOLAB checks storage schema
versions on startup. A migration error calls for diagnosing the data and
image identities before proceeding.

When the isolated check passes, stop the API and worker, deploy the reviewed
checkout using a new `AOLAB_IMAGE` tag, and verify readiness and an existing
receipt. If rollback is needed, restore the pre-upgrade backup into a fresh
volume and bring up the old image against it. Use separate Compose project
names and host ports for validation instances. Keep the upgraded volume for
diagnosis. A rollback to an earlier backup omits later writes, so pause new
traffic during the upgrade and reconcile any accepted work before cutover.

## Troubleshooting

- If the API is healthy internally but the host port is unavailable, inspect
  `docker compose -p aolab port api 8000` and host loopback firewall rules.
- If data access fails, verify the named volume and its ownership from the
  configured service UID. The application needs write access to `/data` for
  SQLite transactions.
- If readiness fails, check the stopped or unhealthy service with
  `docker compose -p aolab ps` and `docker compose -p aolab logs api worker`.
  Inspect the schema and restored volume before considering recovery.
- If a job is interrupted, inspect its durable status and review any
  unresolved reservation. Submit a separately authorized replacement when
  the preceding attempt is understood.

Use one host and a local disk with reliable SQLite locks. Sustained write
contention, multiple hosts, or cross-host failover call for a managed
storage design and a separately verified migration.

## Verified backup and isolated restore

Use a new archive name each time. Quiesce both services before taking a
snapshot that includes the database and an artifact directory. The backup
command uses SQLite's backup API and records the copied files' sizes and
SHA-256 digests. Verification checks the manifest, file contents, and SQLite
integrity. Omit `--artifacts` for a database-only installation.

```sh
AOLAB_VOLUME_ARCHIVE="/data/aolab-backup-$(date -u +%Y%m%dT%H%M%SZ).zip"
docker compose -p aolab stop api worker
docker compose -p aolab run --rm --no-deps -T -e TMPDIR=/data \
  --entrypoint python api \
  -m agent_optimizer_lab.service.backup create \
  --state /data/aolab.sqlite3 --output "$AOLAB_VOLUME_ARCHIVE"
docker compose -p aolab run --rm --no-deps -T -e TMPDIR=/data \
  --entrypoint python api \
  -m agent_optimizer_lab.service.backup verify --backup "$AOLAB_VOLUME_ARCHIVE"
```

Set `AOLAB_BACKUP_FILE` to a new file in a protected directory on the host
before running the following commands. Keep the archive under the same
access controls as the active data volume.

```sh
umask 077
test ! -e "$AOLAB_BACKUP_FILE" && \
  docker compose -p aolab run --rm --no-deps -T --entrypoint cat api \
  "$AOLAB_VOLUME_ARCHIVE" > "$AOLAB_BACKUP_FILE"
docker compose -p aolab up -d --wait --no-build
```

Restore into a new Compose project's volume. Use the same application image
that created the backup until the restored state is verified. The import
over standard input supports rootless Docker without widening permissions on
the host archive. The verification command checks the archive before copying
its contents. Use a local volume with hard-link support.

```sh
: "${AOLAB_IMAGE:=aolab:local}"
export AOLAB_IMAGE
docker run --rm --network none -i -v aolab-restore_data:/data \
  --entrypoint python "$AOLAB_IMAGE" -c '
from pathlib import Path
from shutil import copyfileobj
from sys import stdin

with Path("/data/import.zip").open("xb") as archive:
    copyfileobj(stdin.buffer, archive)
' < "$AOLAB_BACKUP_FILE"
docker run --rm --network none -v aolab-restore_data:/data \
  --entrypoint python "$AOLAB_IMAGE" -m agent_optimizer_lab.service.backup \
  restore --backup /data/import.zip --output /data/restored
docker run --rm --network none -v aolab-restore_data:/data \
  --entrypoint python "$AOLAB_IMAGE" -c '
from pathlib import Path

data = Path("/data")
restored = data / "restored"
if any((data / name).exists() for name in ("artifacts", "aolab.sqlite3")):
    raise FileExistsError("destination volume already contains application data")
if (restored / "artifacts").is_dir():
    (restored / "artifacts").rename(data / "artifacts")
(restored / "aolab.sqlite3").rename(data / "aolab.sqlite3")
'
AOLAB_HTTP_PORT=8081 docker compose -p aolab-restore up -d --wait --no-build
curl --fail --silent --show-error http://127.0.0.1:8081/ready
```

Verify a known execution receipt and job status on the restored instance
before treating the archive as recoverable. Pause traffic and reconcile
authorization consumption and other accepted work since the snapshot before
using restored state for normal traffic. An old snapshot may lack durable
claims created after its capture.

## Local validation

A GitHub Actions run (`ubuntu-24.04`, Docker Engine 28.0.4, Compose v2.38.2) executed `ci/docker_verification.sh` for both shipped configurations. It checked:
- image build, Compose configuration and `up --wait`;
- health and readiness;
- UID 10001 with a read-only root, `/data` at mode 0700, and the worker on `network_mode: none`;
- an `execute`-role fictional request with its settled receipt;
- a worker job with a recent heartbeat;
- receipt and job persistence across restart;
- a quiesced backup with verification;
- restore into an isolated volume and project, where the receipt and job were recovered and the original was unchanged;
- with `compose.providers.yaml` and a disposable vault key: refusal of plain-HTTP provider management through the port mapping, an empty provider registry over container loopback, and persistence across restart;
- cleanup of every project and volume.

The same run's `linux-cli` job ran `ci/linux_cli_verification.py`, the managed `aolab` lifecycle for all three profiles on Linux. Clipboard sign-in was replaced by keys verified against the running API, because the runner has no desktop.

Earlier validation of the baseline:


The deployment was checked on Linux/amd64 with rootless Docker Engine
29.9.2 and Docker Compose 2.40.3. The image built from the pinned base and
package lock, and `python -m pip check` passed inside it. The installed
wheel contains the dashboard assets and backup CLI.

The API and worker passed their health checks. The typed SDK executed a
fictional CV request under its scoped key and received the expected output
and a settled receipt. The worker completed a synthetic experiment. The
receipt and job survived a Compose restart, and the same execution identity
returned the existing receipt.

With both services quiesced, the backup CLI created and verified an archive
that included a synthetic artifact. A fresh isolated Compose volume restored
the artifact hash, receipt, worker job, audit events, and authorization
usage. The restored service enforced project scope and returned the same
receipt on replay, with no additional recorded usage.

The 15 locked Python package versions returned no active advisories in
their public PyPI release metadata at verification. A targeted scan of six
deployment files found no common hardcoded credential patterns. These
checks cover the Python package lock and application deployment inputs.

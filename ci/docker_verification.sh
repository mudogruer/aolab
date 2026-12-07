#!/usr/bin/env bash
# Operational verification of both shipped Compose configurations on a
# disposable Linux Docker host (a GitHub Actions runner). Fictional data and
# keys only. No provider credential exists, so no provider request is made.
set -euo pipefail

cd "$(dirname "$0")/.."
WORK="$(mktemp -d)"
chmod 700 "$WORK"
BASE=aolab-ci
RESTORE=aolab-ci-restore
PROVIDERS=aolab-ci-providers
PROVIDER_FILES=(-f compose.yaml -f compose.providers.yaml)
export AOLAB_IMAGE=aolab:ci

step() { printf '\n== %s\n' "$*"; }

cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    for project in "$BASE" "$RESTORE"; do
      docker compose -p "$project" ps -a || true
      docker compose -p "$project" logs --no-color --tail 80 || true
    done
    AOLAB_VAULT_KEY_SOURCE="$WORK/vault.key" AOLAB_IMAGE=aolab:ci-providers \
      docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" logs --no-color --tail 80 || true
  fi
  docker compose -p "$BASE" down -v --remove-orphans >/dev/null 2>&1 || true
  docker compose -p "$RESTORE" down -v --remove-orphans >/dev/null 2>&1 || true
  AOLAB_VAULT_KEY_SOURCE="$WORK/vault.key" AOLAB_IMAGE=aolab:ci-providers \
    docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" down -v --remove-orphans \
    >/dev/null 2>&1 || true
  sudo rm -rf "$WORK"
  exit "$status"
}
trap cleanup EXIT

ready() { curl --fail --silent --show-error "http://127.0.0.1:$1/ready"; echo; }

non_root() {
  local project=$1; shift
  for service in api worker; do
    uid=$(docker compose "$@" -p "$project" exec -T "$service" id -u)
    test "$uid" = 10001 || { echo "$service runs as uid $uid"; exit 1; }
    if docker compose "$@" -p "$project" exec -T "$service" touch /opt/aolab/probe 2>/dev/null; then
      echo "$service root filesystem is writable"; exit 1
    fi
  done
  mode=$(docker compose "$@" -p "$project" exec -T api stat -c '%u %a' /data)
  test "$mode" = "10001 700" || { echo "/data is $mode"; exit 1; }
  network=$(docker inspect -f '{{.HostConfig.NetworkMode}}' \
    "$(docker compose "$@" -p "$project" ps -q worker)")
  test "$network" = none || { echo "worker network is $network"; exit 1; }
  echo "$project: api and worker uid 10001, read-only root, /data 0700, worker network none"
}

issue() {  # project key-id role output [compose files...]
  local project=$1 key=$2 role=$3 output=$4; shift 4
  (umask 077; docker compose "$@" -p "$project" exec -T api \
    python -m agent_optimizer_lab.service.example \
    --state /data/aolab.sqlite3 init --key-id "$key" --role "$role" > "$output")
}

step "Base configuration: build and start"
docker compose -p "$BASE" config --quiet
docker compose -p "$BASE" build api
docker compose -p "$BASE" up -d --wait --no-build
curl --fail --silent --show-error http://127.0.0.1:8080/health; echo
ready 8080
non_root "$BASE"

step "Protected fictional request, receipt and worker job"
issue "$BASE" ci-execute execute "$WORK/execute.key"
issue "$BASE" ci-owner owner "$WORK/owner.key"
python ci/operations_client.py execute http://127.0.0.1:8080 "$WORK/execute.key" "$WORK/state.json"
python ci/operations_client.py job http://127.0.0.1:8080 "$WORK/owner.key" "$WORK/state.json"

step "Persistence after restart"
docker compose -p "$BASE" restart
docker compose -p "$BASE" up -d --wait --no-build
ready 8080
python ci/operations_client.py verify http://127.0.0.1:8080 "$WORK/owner.key" "$WORK/state.json"

step "Quiesced backup and verification"
ARCHIVE="/data/aolab-backup-ci.zip"
docker compose -p "$BASE" stop api worker
docker compose -p "$BASE" run --rm --no-deps -T -e TMPDIR=/data --entrypoint python api \
  -m agent_optimizer_lab.service.backup create --state /data/aolab.sqlite3 --output "$ARCHIVE"
docker compose -p "$BASE" run --rm --no-deps -T -e TMPDIR=/data --entrypoint python api \
  -m agent_optimizer_lab.service.backup verify --backup "$ARCHIVE"
(umask 077; docker compose -p "$BASE" run --rm --no-deps -T --entrypoint cat api "$ARCHIVE" \
  > "$WORK/backup.zip")
docker compose -p "$BASE" up -d --wait --no-build
ready 8080

step "Restore into an isolated volume"
docker run --rm --network none -i -v "${RESTORE}_data:/data" --entrypoint python "$AOLAB_IMAGE" -c '
from pathlib import Path
from shutil import copyfileobj
from sys import stdin

with Path("/data/import.zip").open("xb") as archive:
    copyfileobj(stdin.buffer, archive)
' < "$WORK/backup.zip"
docker run --rm --network none -v "${RESTORE}_data:/data" --entrypoint python "$AOLAB_IMAGE" \
  -m agent_optimizer_lab.service.backup restore --backup /data/import.zip --output /data/restored
docker run --rm --network none -v "${RESTORE}_data:/data" --entrypoint python "$AOLAB_IMAGE" -c '
from pathlib import Path

data = Path("/data")
restored = data / "restored"
if any((data / name).exists() for name in ("artifacts", "aolab.sqlite3")):
    raise FileExistsError("destination volume already contains application data")
if (restored / "artifacts").is_dir():
    (restored / "artifacts").rename(data / "artifacts")
(restored / "aolab.sqlite3").rename(data / "aolab.sqlite3")
'
AOLAB_HTTP_PORT=8081 docker compose -p "$RESTORE" up -d --wait --no-build
ready 8081
non_root "$RESTORE"
issue "$RESTORE" ci-restore-owner owner "$WORK/restore-owner.key"
python ci/operations_client.py verify http://127.0.0.1:8081 "$WORK/restore-owner.key" "$WORK/state.json"
# The original instance is untouched by the restore.
python ci/operations_client.py verify http://127.0.0.1:8080 "$WORK/owner.key" "$WORK/state.json"

step "Provider configuration with a disposable fictional vault key"
python -c 'import base64, os; print(base64.b64encode(os.urandom(32)).decode())' > "$WORK/vault.key"
sudo chown 10001:10001 "$WORK/vault.key"
sudo chmod 0400 "$WORK/vault.key"
export AOLAB_VAULT_KEY_SOURCE="$WORK/vault.key"
(
  export AOLAB_IMAGE=aolab:ci-providers AOLAB_HTTP_PORT=8082
  docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" config --quiet
  docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" build api
  docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" up -d --wait --no-build
  ready 8082
  curl --fail --silent --show-error -o /dev/null http://127.0.0.1:8082/dashboard
  non_root "$PROVIDERS" "${PROVIDER_FILES[@]}"
  (umask 077; docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" exec -T api \
    python -m agent_optimizer_lab.service.host --state /data/aolab.sqlite3 \
    init --key-id ci-provider-owner --role owner > "$WORK/provider-owner.key")
  python ci/operations_client.py workstation http://127.0.0.1:8082 "$WORK/provider-owner.key"
  # Inside the container the client is true loopback: management is allowed
  # and the registry is empty, so no provider can be called.
  docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" exec -T api python -c '
import json, sys
from urllib.request import Request, urlopen
key = sys.stdin.read().strip()
request = Request("http://127.0.0.1:8000/v1/provider-connections",
                  headers={"Authorization": "Bearer " + key})
with urlopen(request, timeout=10) as response:
    connections = json.load(response)
assert connections == [], connections
print("container loopback: provider registry empty")
' < "$WORK/provider-owner.key"
  docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" restart
  docker compose "${PROVIDER_FILES[@]}" -p "$PROVIDERS" up -d --wait --no-build
  ready 8082
  python ci/operations_client.py workstation http://127.0.0.1:8082 "$WORK/provider-owner.key"
)

step "PASS: Docker operational verification"

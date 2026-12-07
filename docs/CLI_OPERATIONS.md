# Local AOLAB operations

## Installation and daily use

Create the checkout's virtual environment once. These Windows commands avoid the Store alias. On Linux, create a Python 3.12 or newer virtual environment and use `.venv/bin/`.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\Activate.ps1
```

If activation is unavailable, substitute `.\.venv\Scripts\aolab.exe` for `aolab`.

```powershell
aolab init
aolab init --profile provider-fixture
aolab start
aolab start --profile provider-fixture
aolab status --all
aolab doctor --profile provider-fixture
aolab login --profile provider-fixture --role owner
```

The first login requires an explicit role. The CLI verifies the key with the selected API, copies it to the clipboard, and opens that dashboard. Paste it into the **API key** field, select **Connect**, and clear the clipboard. Subsequent `aolab login --profile provider-fixture` rotates the existing local key. If different roles or project scopes exist, run `aolab key list` and provide the public ID with `aolab login --key-id ID`.

Use `--workspace PATH` to select a separate directory. The default is the current directory. Use `--profile NAME` to select a managed profile. The default is `fixture`. Both flags work before or after a management command. Run `aolab help key renew` for command-specific help.

| Command | Behavior |
| --- | --- |
| `aolab init [--port PORT] [--ttl-hours HOURS] [--no-worker]` | Create the named owner-private profile. Repeating it preserves existing state. |
| `aolab start` | Start the configured API and worker, or verify an already healthy instance. |
| `aolab stop` and `aolab restart` | Cooperatively stop or restart only the selected profile. Running research jobs are protected. |
| `aolab status [--all]` | Read API readiness and independent worker heartbeat. |
| `aolab open` | Open the verified loopback dashboard. |
| `aolab logs [--role api|worker] [--lines N]` | Read the selected process log. |
| `aolab doctor --profile NAME` | Check dependencies, configuration, database, vault file, port, readiness, heartbeat, assets and execution mode. |
| `aolab backup --output PATH` and `aolab backup --verify PATH` | Create or verify a SQLite archive with any managed research artifacts. Put archives in a private directory. |
| `aolab restore ARCHIVE --workspace NEW --profile NAME --yes` | Restore into a previously absent profile for the matching fixture type. |
| `aolab test`, `aolab version`, `aolab help` | Run checkout pytest, show the installed distribution version, or print command help. |

An explicit `--base-url` retains legacy remote `doctor` behavior when no workspace or profile is specified. The existing `server`, configuration, and SDK-backed commands retain their arguments.

## Profiles

| Profile | Default port | Default key lifetime | Execution |
| --- | --- | --- | --- |
| `fixture` | 8780 | 24 hours | Offline research and deterministic optimizer |
| `provider-fixture` | 8781 | 24 hours | Fictional provider discovery and inference |
| `research` | 8782 | 8 hours | Live providers over fixed HTTPS destinations. Starts empty; nothing is called until the owner configures and approves it. |

Each profile has its own SQLite database, process leases and readiness records, worker configuration, logs, artifacts, and vault key where applicable. Profile policy lives under `.aolab/workstation/PROFILE/profile.json`. Edit the non-secret profile policy only while the profile is stopped. Ports 8765 and 8766 are reserved. Production keys and provider configuration are outside this local issuer.

### Research profile

```powershell
aolab init --profile research
aolab start --profile research
aolab doctor --profile research
aolab login --profile research --role owner
aolab stop --profile research
```

`init` creates an empty database and a new random 32-byte vault key, `.aolab/workstation/research/vault.key`, inside the owner-only profile directory. It seeds no project, provider, model, or price, and it refuses `--adopt-state` and `--legacy-fixture-vault`, so neither fictional capabilities nor fictional prices can enter it. `start` runs the API and worker with the fixed HTTPS provider destinations. Starting sends no provider request.

Provider use stays an explicit owner action in the Workstation: add a credential, run discovery, attest the exact model and its context bound, enter pricing with its source, activate the model, then approve each budgeted study, optimization, held-out evaluation, or playground execution. `doctor` reports `execution_mode: live-research`, the vault state, and `active_provider_models`, the number of enabled current models on enabled connections. Backups exclude the vault key. A restored research archive cannot be adopted into a research profile, so restored credentials never become active implicitly.

Paid provider calls are never part of the fixtures. Live use needs your own credential, verified pricing, an activated model and an approved budget in the `research` profile.

## API keys and runtime authority

```powershell
aolab key create --role owner --ttl 24h --copy
aolab key list
aolab key copy
aolab key renew KEY_ID --ttl 8h --copy
aolab key revoke KEY_ID
aolab login --key-id KEY_ID --profile provider-fixture
```

Fixture overrides accept durations such as `30m`, `8h`, and `1d`, bounded from 5 minutes to 7 days. The research profile has an 8-hour default and a 24-hour ceiling. Use repeated `--project ID` flags for scoped roles. An execution key also requires `--runtime-authorization ID` for its exact project. Key listings print public IDs, role, scope, issuance, expiration and revocation metadata. They omit the bearer.

`key copy`, `key renew` and reconnection with `login` generate a replacement. AOLAB stores the bearer digest and grant metadata, so it cannot redisplay the old key. Renewal preserves role, project scope and runtime-authorization binding. `key renew --keep-previous` explicitly allows overlap. A failed clipboard handoff revokes the replacement and preserves the prior key. An expired dashboard key can be renewed through this local authority. An expired runtime grant still requires explicit owner review and replacement in Playground. Dashboard renewal changes no runtime budget, lease, or authorization lifetime.

The trusted authority is the OS account that owns the private workspace. Windows requires a protected owner-only ACL. Linux requires the owning UID and directory mode 0700. Software running as the same user and administrators are inside the OS trust boundary. The CLI verifies a per-start response to a random challenge before sending a bearer over the same loopback connection. The browser continues to keep its bearer in memory.

Windows excludes clipboard entries from history and cloud sync. Linux requires `wl-copy` on Wayland or `xclip` on X11. Desktop clipboard managers can retain copied content on Linux, so use a trusted desktop and clear the clipboard after pasting. [Microsoft clipboard format reference](https://learn.microsoft.com/en-us/windows/win32/dataxchg/clipboard-formats)

## Process recovery and backups

Managed processes hold separate OS file leases and publish per-generation identity records. Stop sends a private request to the current generation, with no PID-based termination. Stale records without a live lease are ignored. Port conflicts fail before anything is stopped. Startup failures request cleanup for that generation and preserve logs. If a worker is draining, wait and retry.

Backups include database credential digests and can include encrypted provider records. They exclude the separate vault key. A restored profile revokes copied dashboard keys and quarantines restored provider credentials and affected study state. Configure fresh custody before provider use.

## Upgrade the legacy Windows acceptance worktree

Use the separate `aolab-workstation` checkout. Stop its legacy API and worker processes after any running job finishes and back up both original databases. The managed CLI will use ports 8770 and 8771 and adopt copies of the old state.

```powershell
git fetch origin
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed' }
$branch = 'refs/remotes/origin/feature/v1-research-platform-ui'
$changes = git status --porcelain=v1
if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Acceptance worktree is not clean' }
git merge-base --is-ancestor HEAD $branch
if ($LASTEXITCODE -ne 0) { throw 'Acceptance worktree has diverged' }
$target = git rev-parse --verify $branch
if ($LASTEXITCODE -ne 0) { throw 'UI branch is unavailable' }
git switch --detach $target
if ($LASTEXITCODE -ne 0 -or (git rev-parse HEAD) -cne $target) { throw 'Checkout verification failed' }
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
.\.venv\Scripts\Activate.ps1
aolab init --profile fixture --port 8770 --adopt-state .aolab\workstation-offline\fixture.sqlite3
aolab init --profile provider-fixture --port 8771 --adopt-state .aolab\task071-browser-workstation-provider\fixture.sqlite3 --legacy-fixture-vault
aolab start --profile fixture
aolab start --profile provider-fixture
aolab status --all
```

Legacy adoption takes an integrity-checked copy, revokes copied dashboard keys, and leaves original state in place. The legacy fixture vault option is for the synthetic provider fixture from the old acceptance setup. Confirm both managed workers, then run `aolab login --profile fixture --role owner` or `aolab login --profile provider-fixture --role owner`. Paste before copying the other profile's key.

The browser and clipboard workflow was exercised on Windows. The Linux process and clipboard paths were not exercised in this release.

## Windows release verification

The fixture verification used Windows, Python 3.14.6, Node 24.18.0, and Chromium 157. Pydantic 2.14.4, FastAPI 0.165.1, Uvicorn 0.55.0, cryptography 50.0.2, pytest 9.2.0, Ruff 0.17.6 and mypy 2.4.1 were installed.

- `aolab test` ran the offline pytest suite. **1,176 passed, 7 skipped, 6 deselected.**
- `python -m pip check`, `python -m ruff check .`, `python -m ruff format --check .`, and `python -m mypy src` passed through the checkout virtual environment. Ruff checked formatting on 340 files and mypy checked 132 source files.
- `node --check` passed for the dashboard app and Chromium test runner. Git whitespace and redacted Gitleaks checks passed before publication.
- All existing Chromium fixture workflows passed with the default command, `--providers`, `--providers --study-capacity`, and `--uat`.
- `node tests/browser/control_center.mjs --cli-workstation` passed real Windows key copying and browser sign-in, a protected offline request, receipt recovery after restart, key rotation, archive verification, fresh-profile restore, and managed stop.
- Offline regressions covered invalid profile JSON, invalid lifetimes, clipboard failure, ambiguous local roles, expired authentication, port conflicts, stale metadata, partial startup cleanup, and a stop request while research was running.

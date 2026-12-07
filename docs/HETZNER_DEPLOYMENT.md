# Hetzner deployment guidance

**Guidance only. Nobody has applied or verified it on Hetzner, and this repository has not accessed or changed any owner infrastructure.** It adapts the verified single-host Compose bundle in [DEPLOYMENT.md](DEPLOYMENT.md) to one Hetzner Cloud server with private access. Check every command against current Hetzner and Docker documentation before use.

## Server

- One Hetzner Cloud server in the owner's project, running a current Ubuntu LTS image. Two vCPUs and 4 GB of memory are ample for one API, one worker and SQLite.
- Register an SSH key at creation. Disable password login and root SSH login. Do all work as a dedicated operator account.
- Turn on unattended security updates. Install Docker Engine and the Compose plugin from Docker's Ubuntu packages, as [DEPLOYMENT.md](DEPLOYMENT.md#install-and-start) describes.
- Keep `/var/lib/docker` on the server disk, or on an attached Hetzner Volume if the data must survive server replacement.

## Private access

Pick one of these. Leave the AOLAB API bound to host loopback, as shipped, in every case.

1. **SSH port forward (simplest).** The Hetzner Cloud Firewall allows inbound TCP 22 only from the administrator's address. Operators run `ssh -L 8080:127.0.0.1:8080 operator@server` and open `http://127.0.0.1:8080/dashboard` locally. No certificate is needed.
2. **Private network or VPN.** Join the server to a WireGuard or equivalent overlay. Allow inbound traffic only on the overlay interface, and terminate HTTPS on the overlay address with an owner-managed certificate.
3. **TLS reverse proxy.** Use the Nginx example in [DEPLOYMENT.md](DEPLOYMENT.md#private-ingress-and-tls). Restrict inbound 443 in the Hetzner Cloud Firewall to known client networks. Keep bearer keys out of URLs and proxy logs.

Never expose port 8000 or 8080 directly. Bearer authentication is the application control, and the firewall is the network control. Use both.

## Fixture and offline research

`compose.yaml` and `compose.providers.yaml` run unchanged. Both are verified in CI; see [DEPLOYMENT.md](DEPLOYMENT.md#local-validation). The worker keeps `network_mode: none`, and the providers override keeps outbound provider access disabled. Supply the vault key through `AOLAB_VAULT_KEY_SOURCE`, from a root-owned `0600` file outside the checkout.

## Live research (unverified sketch)

Live research needs outbound HTTPS from **both** the API and the worker. The API handles discovery and reviewed inference; the worker runs studies, optimizations and held-out evaluations. The shipped files do not enable this. An owner-reviewed override would:

- add `--allow-model-discovery --allow-provider-inference --allow-provider-research` before the subcommand in both services' `command`;
- replace the worker's `network_mode: none` with a dedicated egress network;
- keep the vault key as a Compose secret.

The provider transport connects directly to its four fixed hostnames (`api.openai.com`, `api.anthropic.com`, `generativelanguage.googleapis.com`, `api.mistral.ai`) and does not use an HTTP proxy. A hostname allowlist therefore cannot be enforced through a proxy. Limit outbound traffic to TCP 443 and DNS at the host firewall, and rely on the application's fixed destinations. Docker or Compose has not exercised this override. Treat it as unverified until it is tested in an isolated Linux environment.

Live provider use still needs every owner step in the Workstation: credential, discovery, attestation, verified pricing, activation and budget approval. Paid calls need separate owner approval.

## Backups

- Quiesce both services and run the backup CLI as in [DEPLOYMENT.md](DEPLOYMENT.md#verified-backup-and-isolated-restore). Encrypt each archive and copy it off the server, for example to an owner-controlled Storage Box.
- Back up the vault key separately from the archive, in the owner's secret store. An archive alone cannot decrypt provider credentials, and restored credentials stay quarantined until custody is reconfigured.
- Hetzner server snapshots add whole-machine recovery. Because they capture SQLite while it is running, they do not replace verified application archives.

## Operations checklist

- Pin the release commit and image digest, and record them with each upgrade.
- Before any upgrade: `docker compose -p aolab ps`, back up, verify the archive, then upgrade.
- Watch the API `/ready` endpoint and the worker heartbeat in the dashboard's Control Plane.
- Rotate dashboard keys at their expiry and revoke unused ones.
- On a suspected credential compromise: disable the connection in the Workstation, revoke the key at the provider, then rotate the vault key and re-enter custody.

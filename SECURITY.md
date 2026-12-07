# Security policy

## Reporting a vulnerability

Report suspected vulnerabilities privately through GitHub: **Security → Report a vulnerability** on this repository. Do not open a public issue for a vulnerability.

Do not include credentials, provider payloads, SQLite files or sensitive data in a report. Describe the affected version or commit, the platform, the impact and a minimal reproduction using fixture data.

## Supported versions

This is a beta. Security fixes are made on the latest release only. There is no production support commitment.

## Security model

- **Access.** AOLAB uses scoped API keys, exact runtime authorization, immutable bindings and budget admission.
- **Local workspaces.** Managed workspaces live in an owner-private directory and bind to loopback. Software running as the same OS account, and local administrators, are trusted.
- **Code boundary.** The Python process boundary assumes cooperating code. Untrusted plugins need process isolation, which this release does not provide.
- **Live use.** Keep live execution, credential custody and deployment configuration under separate governance. Never commit credentials or `.env` files.

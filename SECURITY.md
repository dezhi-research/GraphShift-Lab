# Security policy

GraphShift-Lab is a local, CPU-first research app. The default demo uses
synthetic data, requires no secrets, and does not send telemetry. Optional
Planetoid data loading makes outbound downloads through PyTorch Geometric.

## Supported versions

| Version | Supported |
| --- | --- |
| 0.8.x | Yes |
| < 0.8.0 | Best effort |

## Reporting a vulnerability

Please **do not open a public issue** for an unresolved vulnerability or a
credential leak. Use GitHub's private vulnerability reporting:

<https://github.com/dezhi-research/GraphShift-Lab/security/advisories/new>

Include a concise description, affected version/file, reproduction steps if
available, and the impact you believe it has. We will acknowledge reports on a
best-effort basis and coordinate disclosure after a fix or mitigation.

## Deployment notes

- The provided Dockerfile runs as non-root `appuser` and binds Streamlit inside
  the container. It has no built-in authentication, TLS termination, rate
  limiting, or multi-tenant isolation.
- If you expose the app to the public internet, put it behind an authenticated
  reverse proxy/service and TLS; do not expose host secrets or private datasets
  to untrusted users.
- Never commit `.env`, credentials, Streamlit secrets, downloaded raw datasets,
  cached tensors or experiment outputs. They are ignored in `.gitignore` and
  excluded from the Docker build context by `.dockerignore`.
- Dependencies are pinned for reproducibility. If you discover a vulnerable
  pinned dependency, report it through the private channel above; do not include
  exploit payloads or secrets in public issues.

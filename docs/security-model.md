# Security model

This is a local development simulator, not a hardened device service.

- Bind web or control services to `127.0.0.1` only.
- Do not expose guest ports, QEMU networking, or Docker to untrusted networks.
- Do not run untrusted `.rknn` models. Model parsing and task execution are
  not designed as a security boundary.
- Treat kernel images, modules, Docker images, and model files as untrusted
  unless you have verified their source.

## Credentials

This repository contains no production credentials. Applications integrated
with the simulator must provide secrets through environment variables or a
secret manager. Do not commit passwords, tokens, cookies, serial numbers, or
private keys.

## Reporting

Open a private security report to the maintainers before disclosing a
vulnerability publicly. Include the affected commit, a minimal reproduction,
and the expected impact. Do not include personal data or proprietary models.

# Security Policy

## Supported versions

The project is in alpha. Security fixes are applied to the current `main`
branch and the latest release tag when practical.

## Reporting a vulnerability

Please use the repository's private security reporting channel and do not open
a public issue containing exploit details, credentials, personal data, or a
proprietary model.

Include:

- affected commit or release;
- minimal reproduction;
- expected and observed behavior;
- whether the issue affects the QEMU model, guest runtime, scripts, or Docker
  setup;
- any relevant logs with secrets and personal data removed.

## Scope

The simulator executes untrusted guest code and models on the host through
Docker. Keep the control surfaces local. Reports about host compromise,
container escapes, path injection, authentication bypass in optional
integration code, or unsafe handling of model files are in scope.

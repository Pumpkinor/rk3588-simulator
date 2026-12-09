# Contributing

## Before opening a pull request

- Use a clean checkout of the public repository.
- Do not include proprietary models, vendor binaries, real documents,
  credentials, or customer data.
- Do not add application-specific login secrets or endpoints.
- If a change touches QEMU code, keep the source under GPL-2.0-or-later and
  preserve upstream copyright and SPDX notices.
- If a change touches openrknn patches, keep the MIT terms and patch against
  the pinned upstream commit.

## Commit sign-off

Use the Developer Certificate of Origin:

```text
Signed-off-by: Your Name <your-public-email@example.com>
```

Add it with `git commit -s`. By signing off you confirm that you have the right
to submit the contribution under the project's license.

## Tests

For changes to the device model or runtime:

- build QEMU from a clean tree;
- run the minimal runner with a user-supplied model;
- include or describe a non-proprietary regression fixture;
- verify `rknn_init`, `run`, `outputs_get`, and finite output values;
- run the change twice to check deterministic behavior.

Do not put models or real images in the pull request. Use generated fixtures
or describe how a maintainer can reproduce with their own model.

## Style

- Match the existing C and shell style.
- Keep public scripts portable between Linux and Git Bash where possible.
- Use environment variables for machine-specific paths; no absolute paths in
  committed scripts or documentation.
- Add comments for hardware behavior that is not obvious from register names.

## Licensing

By contributing you agree that your contribution is licensed under
GPL-2.0-or-later for the repository as a whole and under the applicable
third-party license for patched upstream files.

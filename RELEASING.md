# Releasing

This checklist is for maintainers preparing a public source release.

## Scope

- Verify that no models, ONNX files, training data, real images, vendor
  kernels, modules, or SDK binaries are present.
- Verify that no private application code, login constants, endpoints, or
  customer names are present.
- Verify that the release works with a user-supplied model and synthetic
  fixtures only.

## Licensing

- Keep `LICENSE`, `COPYING`, `NOTICE`, and `LICENSES/` current.
- Confirm every third-party source has compatible terms.
- Do not redistribute a vendor kernel or model unless you have explicit
  redistribution rights.
- Do not add a permissively licensed label to QEMU-derived code.

## Security and provenance

```bash
gitleaks detect --source . --redact
git fsck --full
git count-objects -vH
git ls-tree -r -l HEAD | sort -k4 -nr | head -20
```

- Confirm no large binary blobs or credentials are in history.
- Confirm the release commit author identity is the intended public identity.
- Confirm the repository has no private remotes.

## Reproduce from a clean checkout

1. Clone the release candidate into an empty directory.
2. Build QEMU from the public upstream tag.
3. Build the builder image from the committed Dockerfile.
4. Build a minimal initrd with a user-supplied test model.
5. Run the model and check `rknn_init`, `run`, outputs, and `TEST_EXIT=0`.
6. Repeat the run to check deterministic behavior.

## Release contents

Publish source only by default. Do not attach models, vendor kernels, disk
images, initrds, or Docker images containing proprietary assets.

Tag with a semantic version, for example `v0.1.0`, and include the supported
QEMU tag, openrknn commit, and known limitations in the release notes.

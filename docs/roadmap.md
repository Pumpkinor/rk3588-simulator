# Roadmap

## v0.1 - public source preview

- RK3588 QEMU machine and NPU/IOMMU model.
- Pinned openrknn build and MIT patch.
- Minimal CLI model runner.
- Generic hardware shims and documentation.
- No models, vendor binaries, or application code.

## v0.2 - generic web runner

- Local-only web page for selecting a user-supplied model and running a raw
  input tensor.
- Output statistics and raw tensor download.
- No proprietary preprocessing, OCR fields, or login integration.
- Runnable without any private application.

## v0.3 - adapter interface

- Documented interface for external device applications.
- Configurable trigger/result/login endpoints supplied by the integrator.
- No secrets or private endpoints in the public tree.

## Later

- More operator/task-field coverage for quantized models.
- CI with a small non-proprietary test model or generated regcmd fixtures.
- Performance profiling documentation.
- Reproducible vendor-kernel setup with pinned versions and checksums.

Items are accepted when they can be tested without proprietary models or
customer data.

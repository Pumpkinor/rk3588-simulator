# Changelog

## v0.1.0 - alpha

Initial public-source candidate.

- QEMU `orangepi5plus` machine model for RK3588.
- Three-core RK3588 NPU device model with regcmd parsing, task chaining,
  IOMMU translation, and FP16 convolution/DPU/PPU execution.
- Version-pinned openrknn build with MIT patches.
- Minimal guest runner for user-supplied `.rknn` models.
- Generic V4L2, GPIO, thermal, and sysfs user-space shims.
- Build and run documentation.

Not included:

- models, training weights, or ONNX files;
- vendor kernel or module binaries;
- proprietary applications or production consoles;
- real document or camera data.

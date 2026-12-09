# openrknn patch

The single patch `0001-openrknn-runtime.patch` is generated against:

```text
https://github.com/widgetii/orangepi5plus-npu
commit 63a1e99cddc9e50da828db33c8ac3c33bf518368
```

It contains the runtime changes for DRM submission, multi-input models,
CPU-fallback operators, tensor metadata records, and the other fixes used by
the simulator.

The upstream repository keeps openrknn under `openrknn/`; apply from its root:

```bash
git apply --ignore-whitespace npu/patches/0001-openrknn-runtime.patch
```

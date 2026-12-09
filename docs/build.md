# Build

## Prerequisites

- Docker
- Git Bash on Windows, or a POSIX shell on Linux
- `git`
- enough disk space for QEMU, a vendor kernel package, and an initrd

All paths in commands are relative to the repository root.

## 1. Build the QEMU device model

```bash
bash npu/scripts/build-qemu.sh
```

This performs:

1. build the `rk3588-qemu-builder` Docker image;
2. clone QEMU `v10.2.0`, unless `.npu-build/qemu-src/VERSION` already exists
   (an unpacked source tree);
3. copy the RK3588 machine and NPU/IOMMU sources;
4. patch the QEMU build system;
5. configure and build `qemu-system-aarch64`.

Output:

```text
.npu-build/qemu-src/build/qemu-system-aarch64
```

A release build can be created separately:

```bash
QEMU_RELEASE=1 bash npu/scripts/build-qemu.sh
```

Output:

```text
.npu-build/qemu-src/build-fast/qemu-system-aarch64
```

The release build uses host-native optimization and LTO and is host specific.

## 2. Fetch the vendor kernel

```bash
bash npu/scripts/fetch-vendor-kernel.sh
```

This downloads an Armbian vendor kernel package and extracts:

```text
.npu-build/qemu-boot/Image-vendor
.npu-build/qemu-boot/modules-vendor/
```

The kernel is not redistributed by this repository. If you have a vendor
kernel from another authorized source, place its image at the path above and
provide matching modules if needed.

## 3. Supply a model

No model files are distributed. Place a model you have the right to use:

```text
models/model.rknn
```

The model must target RK3588 and match the emulated FP16 task profile. See
[../models/README.md](../models/README.md).

## 4. Build the guest initrd

```bash
MODEL="$PWD/models/model.rknn" \
INPUT="$PWD/models/input.bin" \
bash npu/scripts/build-rknn-initrd.sh
```

The script downloads the pinned openrknn source, applies the patches, compiles
the static guest runner, downloads a public BusyBox image, and packs an
initrd:

```text
.npu-build/qemu-boot/initrd-rknn.gz
```

## 5. Run

```bash
bash npu/scripts/run-vendor-test.sh
```

Serial output:

```text
.npu-build/qemu-boot/serial-rknn.log
```

Useful environment variables:

| Variable | Meaning |
|---|---|
| `WORK` | Build/staging root (default `./.npu-build`) |
| `MODEL` | Absolute path to a user-supplied `.rknn` |
| `INPUT` | Optional raw input tensor |
| `ORKNN_DIR` | Already-patched openrknn tree |
| `QEMU_BUILD_DIR` | `build` or `build-fast` |
| `QEMU_RELEASE` | Set to `1` for the optimized QEMU build |

## Clean rebuild

```bash
rm -rf .npu-build
```

The directory is ignored by Git and contains no source of record.

# RK3588 NPU Simulator

A QEMU-based RK3588 NPU emulator that runs user-supplied **real `.rknn`
models** through a vendor Linux kernel and the `rknpu` DRM driver.

The simulator models the NPU register interface, regcmd/task streams,
IOMMU translation, and the FP16 convolution/DPU/PPU data path. It is intended
for development, validation, CI, and demonstrations where physical RK3588
hardware is unavailable.

> Status: **alpha / developer preview**. This is not a silicon-accurate or
> bit-exact replacement for an RK3588 SoC. The first release is a core +
> command-line runner; a generic web runner and device adapter are planned
> but not part of the initial source drop.

## What is included

- QEMU RK3588 machine model (`orangepi5plus`);
- RK3588 NPU and IOMMU device models;
- a pinned, reproducible QEMU build script;
- MIT-licensed openrknn patches for the DRM task path and CPU fallbacks;
- a minimal guest runner that initializes and runs a `.rknn` model;
- generic camera, GPIO, thermal, and sysfs user-space shims;
- build, test, and debugging documentation.

## What is not included

This repository intentionally contains **no**:

- compiled or trained models (`.rknn`, `.pt`, `.onnx`, etc.);
- vendor kernel images or loadable modules;
- RKNN Toolkit or vendor SDK binaries;
- proprietary application code;
- real documents, camera frames, or personal data;
- device-specific production console or service integration.

The build scripts fetch public upstream sources and, for the vendor kernel,
point users at Armbian for a locally supplied kernel. Model files are
bring-your-own.

## Requirements

- Linux, or Windows with Git Bash and Docker Desktop;
- Docker with Linux containers;
- `git`, `bash`, and the standard QEMU build dependencies (the builder image
  installs them);
- a `.rknn` model you are allowed to use.

## Quick start

### 1. Build QEMU

```bash
bash npu/scripts/build-qemu.sh
```

For a host-native optimized build (recommended for benchmarks):

```bash
QEMU_RELEASE=1 bash npu/scripts/build-qemu.sh
```

The release binary is written to `.npu-build/qemu-src/build-fast/` and is
specific to the build host.

### 2. Fetch a vendor kernel

The project does not redistribute the vendor kernel:

```bash
bash npu/scripts/fetch-vendor-kernel.sh
```

This downloads an Armbian `linux-image-vendor-rk35xx` package for local
testing. You may instead provide an RK3588 vendor `Image` at
`.npu-build/qemu-boot/Image-vendor` yourself. Review the kernel's license and
source-distribution obligations before redistributing any built image.

### 3. Provide a model

Place a model you have the right to use at `models/model.rknn`. No model is
included in this repository. See [models/README.md](models/README.md).

### 4. Build a minimal guest initrd

```bash
MODEL="$PWD/models/model.rknn" \
INPUT="$PWD/models/input.bin" \
bash npu/scripts/build-rknn-initrd.sh
```

The script clones openrknn at the pinned commit, applies the MIT-licensed
patches in `npu/patches/`, cross-compiles `test_rknn`, and packs an initrd.

### 5. Run the model

```bash
bash npu/scripts/run-vendor-test.sh
```

The serial log is written to `.npu-build/qemu-boot/serial-rknn.log`. The
minimal runner prints output tensor shapes, statistics, and the first values.
`SIM_OUT_DISK` can be used to write raw outputs to an attached disk when the
runner is launched directly.

## Repository layout

```text
npu/
├─ qemu/          QEMU RK3588 machine and NPU/IOMMU device models
├─ patches/       openrknn MIT patch series
├─ guest/         minimal guest runner and RKNNLite wrapper
└─ scripts/       QEMU, kernel, initrd, and run scripts
runtime/shim/     generic user-space hardware simulation shims
docs/             architecture, build, testing, and security notes
models/           user-supplied models (ignored by Git)
examples/         minimal model-runner usage
```

## Emulation scope

The validated models use the FP16 task path. The NPU model implements:

- three NPU cores with per-core register files;
- regcmd parsing, task chaining, and IRQ delivery;
- IOMMU page-table translation;
- FP16 convolution, depthwise convolution, DPU/PPU, LUT activation, and
  CPU-fallback records used by the runtime;
- deterministic software execution for reproducibility.

Not implemented or not validated:

- a full RK3588 SoC (GPU, VPU, ISP, USB, full power/clock model);
- every INT8/quantized lowering;
- all RKNN Toolkit operator families;
- instruction-level cycle accuracy or bit-exact hardware equivalence.

## Private integrations

Applications remain separate. A private integration can import this project
as a vendor dependency and supply its own adapter for login, camera, and
trigger endpoints. Do not add application-specific credentials, models, or
customer data to this repository.

## Security

Run the simulator locally. The console and guest services have no production
security model and must not be exposed to the internet. See
[SECURITY.md](SECURITY.md).

## License

The project is distributed under **GPL-2.0-or-later**. QEMU is GPL-2.0; see
[COPYING](COPYING) and [LICENSE](LICENSE). openrknn patches are MIT; see
[LICENSES/MIT.txt](LICENSES/MIT.txt) and [NOTICE](NOTICE).

No proprietary models, vendor binaries, or kernels are redistributed by this
repository.

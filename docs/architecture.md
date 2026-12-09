# Architecture

```text
Host
└─ Docker
   └─ QEMU orangepi5plus
      ├─ vendor ARM64 Linux kernel
      ├─ built-in rknpu DRM driver
      ├─ /dev/dri/renderD128
      └─ rockchip-npu device model
         ├─ three NPU cores
         ├─ PC / CNA / CORE / DPU / RDMA MMIO
         ├─ regcmd and task-chain parser
         ├─ rockchip IOMMU translation
         └─ FP16 convolution / DPU / PPU execution
```

The guest application uses the normal RKNN API surface. `openrknn` provides
the `librknn_api` implementation and submits DRM jobs to the rknpu kernel
driver. The kernel programs the NPU MMIO registers; QEMU intercepts those
writes, fetches the regcmd/task buffer from guest RAM, and executes the task
on the host CPU.

## Key components

### QEMU machine model

`npu/qemu/hw/arm/rk3588.c` defines the `orangepi5plus` machine, CPU topology,
GIC, UART, RAM map, and NPU/IOMMU MMIO windows.

### NPU device model

`npu/qemu/hw/misc/rockchip-npu.c` implements:

- register file persistence across compact tasks;
- PC/CNA/CORE/DPU/RDMA register parsing;
- task chaining using `PC_TASK_CON` and next-regcmd pointers;
- tensor metadata records for CPU-fallback tensors;
- FP16 convolution, depthwise convolution, DPU activation stages, PPU, and
  DMA copies;
- deferred IRQ delivery.

`rockchip-iommu.c` translates IOVAs through the page table programmed by the
guest driver.

### openrknn runtime

The build downloads the upstream openrknn tree at a pinned commit and applies
patches under `npu/patches/`. The patches implement:

- input/output layout conversion used by the board models;
- DRM submit compatibility and task chaining;
- multi-input model support;
- CPU fallbacks for operators whose regcmd lowering is not modeled;
- tensor metadata records that keep the emulator's stride cache current.

### Guest runner

`npu/guest/test_rknn.c` is deliberately small: it loads a model, queries
input/output attributes, submits inputs, runs inference, reads outputs, and
prints statistics. It is the primary public example.

### Hardware shims

`runtime/shim/` provides user-space stand-ins for camera V4L2 nodes, GPIO,
thermal zones, and CPU serial information. These are optional tools for
application compatibility; the NPU test runner does not require them.

## Execution model

Tasks execute synchronously inside the `PC_OPERATION_ENABLE` MMIO write. A
virtual timer provides a short deferred IRQ, allowing the guest kernel's
submission path to complete before the fence is signaled.

Multiple NPU cores have independent register files and MMIO regions. TCG and
the QEMU memory API remain the authoritative execution environment; the model
is deterministic for a fixed host and build.

## Non-goals

This project does not attempt to emulate undefined NPU instructions or
undocumented regcmd variants. Unsupported task layouts fail loudly or are
documented in `docs/testing.md`. Model accuracy is the responsibility of the
model supplier and the application using it.

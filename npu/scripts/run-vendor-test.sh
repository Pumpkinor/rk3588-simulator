#!/bin/bash
# Boot the vendor kernel in QEMU and run the minimal openrknn .rknn test.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$PWD/.npu-build}"
BOOT="$WORK/qemu-boot"
if [ -z "${QEMU_BIN:-}" ]; then
    if [ -s "$WORK/qemu-src/build-fast/qemu-system-aarch64" ]; then
        QEMU_BIN=/qemu/build-fast/qemu-system-aarch64
    else
        QEMU_BIN=/qemu/build/qemu-system-aarch64
    fi
fi
LOG_ARGS=""
if [ "${QEMU_DEBUG_LOG:-0}" = "1" ]; then
    LOG_ARGS="-d unimp -D /boot/qemu-unimp.log"
fi
rm -f "$BOOT/serial-rknn.log" "$BOOT/qemu-unimp.log"

MSYS_NO_PATHCONV=1 docker run --rm \
    -e QEMU_BIN="$QEMU_BIN" -e QEMU_LOG_ARGS="$LOG_ARGS" \
    -e QEMU_NPU_THREADS="${QEMU_NPU_THREADS:-6}" \
    -v "$WORK/qemu-src:/qemu" -v "$BOOT:/boot" \
    rk3588-qemu-builder bash -lc '
timeout 300 "$QEMU_BIN" \
  -M orangepi5plus -m 2G -smp 4 \
  -kernel /boot/Image-vendor -initrd /boot/initrd-rknn.gz \
  -append "console=ttyS0,1500000 earlycon panic=10 cma=64M" \
  -serial file:/boot/serial-rknn.log -display none $QEMU_LOG_ARGS
echo "qemu_exit=$?"
if [ -n "$QEMU_LOG_ARGS" ]; then
  echo "OP_ENABLE=$(grep -ac OP_ENABLE /boot/qemu-unimp.log || true)"
  echo "convs=$(grep -ac rockchip-npu:.*conv /boot/qemu-unimp.log || true)"
fi
grep -E "rknn_init|run ret|outputs_get|out[0-9]+ size|TEST_EXIT" /boot/serial-rknn.log
'
if ! grep -q "TEST_EXIT=0" "$BOOT/serial-rknn.log"; then
    echo "model run failed; see $BOOT/serial-rknn.log" >&2
    exit 1
fi

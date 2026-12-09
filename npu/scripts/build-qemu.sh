#!/bin/bash
# Build QEMU v10.2.0 with the RK3588 NPU device model.
# Run from Git Bash / Linux. Requires Docker.
# QEMU_RELEASE=1 selects build-fast/ with host-native O3 + LTO (release).
# The native binary is specific to the build host; rebuild after moving hosts.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
NPU_DIR="$(dirname "$HERE")"
WORK="${WORK:-$PWD/.npu-build}"
QEMU_DIR="$WORK/qemu-src"
QEMU_VERSION="v10.2.0"

mkdir -p "$WORK"
echo "==> builder image"
docker build -t rk3588-qemu-builder -f "$HERE/Dockerfile.qemu-builder" "$HERE"

if [ ! -d "$QEMU_DIR/.git" ]; then
    if [ -f "$QEMU_DIR/VERSION" ]; then
        echo "==> using pre-populated QEMU source at $QEMU_DIR"
    else
        echo "==> clone QEMU $QEMU_VERSION"
        git clone --depth 1 --branch "$QEMU_VERSION" https://gitlab.com/qemu-project/qemu.git "$QEMU_DIR"
    fi
fi

echo "==> copy NPU sources"
cp "$NPU_DIR/qemu/hw/misc/rockchip-npu.c" "$QEMU_DIR/hw/misc/"
cp "$NPU_DIR/qemu/hw/misc/rockchip-npu.h" "$QEMU_DIR/hw/misc/"
cp "$NPU_DIR/qemu/hw/misc/rockchip-iommu.c" "$QEMU_DIR/hw/misc/"
cp "$NPU_DIR/qemu/hw/misc/rockchip-iommu.h" "$QEMU_DIR/hw/misc/"
mkdir -p "$QEMU_DIR/include/hw/misc"
cp "$NPU_DIR/qemu/hw/misc/rockchip-npu.h" "$QEMU_DIR/include/hw/misc/"
cp "$NPU_DIR/qemu/hw/misc/rockchip-iommu.h" "$QEMU_DIR/include/hw/misc/"
cp "$NPU_DIR/qemu/hw/arm/rk3588.c" "$QEMU_DIR/hw/arm/"
cp "$NPU_DIR/qemu/include/hw/arm/rk3588.h" "$QEMU_DIR/include/hw/arm/"
cp "$NPU_DIR/qemu/tests/npu_test.c" "$QEMU_DIR/tests/"
cp "$NPU_DIR/qemu/tests/npu_conv_tests.c" "$QEMU_DIR/tests/"

echo "==> patch build system"
if ! grep -q ORANGEPI5PLUS "$QEMU_DIR/hw/arm/Kconfig"; then
    cat >> "$QEMU_DIR/hw/arm/Kconfig" <<'KCONFIG'

config ORANGEPI5PLUS
    bool
    default y
    depends on TCG && AARCH64
    select ARM_GICV3
    select SERIAL
    select UNIMP
    select ROCKCHIP_NPU
KCONFIG
fi
if ! grep -q rk3588 "$QEMU_DIR/hw/arm/meson.build"; then
    echo "arm_ss.add(when: 'CONFIG_ORANGEPI5PLUS', if_true: files('rk3588.c'))" >> "$QEMU_DIR/hw/arm/meson.build"
fi
if ! grep -q ROCKCHIP_NPU "$QEMU_DIR/hw/misc/Kconfig"; then
    cat >> "$QEMU_DIR/hw/misc/Kconfig" <<'KCONFIG'

config ROCKCHIP_NPU
    bool
KCONFIG
fi
if ! grep -q rockchip-npu "$QEMU_DIR/hw/misc/meson.build"; then
    echo "system_ss.add(when: 'CONFIG_ROCKCHIP_NPU', if_true: files('rockchip-npu.c', 'rockchip-iommu.c'))" >> "$QEMU_DIR/hw/misc/meson.build"
fi

echo "==> normalize LF / symlinks"
MSYS_NO_PATHCONV=1 docker run --rm \
    -v "$QEMU_DIR:/qemu" \
    -v "$HERE/fix_qemu_tree.py:/fix.py:ro" \
    python:3.10-slim python /fix.py

echo "==> configure + build"
BUILD_DIR="${QEMU_BUILD_DIR:-build}"
OPT_FLAGS=""
if [ "${QEMU_RELEASE:-0}" = "1" ]; then
    BUILD_DIR="${QEMU_BUILD_DIR:-build-fast}"
    OPT_FLAGS="--enable-lto --extra-cflags=-march=native -Dbuildtype=release -Doptimization=3 -Ddebug=false --disable-debug-info --disable-werror"
fi
case "$BUILD_DIR" in
    build|build-fast) ;;
    *) echo "QEMU_BUILD_DIR must be build or build-fast" >&2; exit 1 ;;
esac
MSYS_NO_PATHCONV=1 docker run --rm -v "$QEMU_DIR:/qemu" -w /qemu \
    -e BUILD_DIR="$BUILD_DIR" -e OPT_FLAGS="$OPT_FLAGS" rk3588-qemu-builder \
    bash -lc 'rm -rf "$BUILD_DIR" && mkdir "$BUILD_DIR" && cd "$BUILD_DIR" && ../configure --target-list=aarch64-softmmu --disable-docs --enable-slirp --enable-plugins $OPT_FLAGS >/tmp/conf.log 2>&1 && ninja -j"$(nproc)" qemu-system-aarch64 >/tmp/ninja.log 2>&1; rc=$?; tail -20 /tmp/conf.log; tail -20 /tmp/ninja.log; exit $rc'

echo "==> done: $QEMU_DIR/$BUILD_DIR/qemu-system-aarch64"

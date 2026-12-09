#!/bin/bash
# Cross-compile the minimal openrknn test and pack a vendor-kernel initrd.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NPU_DIR="$(dirname "$HERE")"
WORK="${WORK:-$PWD/.npu-build}"
BOOT="$WORK/qemu-boot"
# ORKNN_DIR points directly at an already-patched openrknn source tree (skips
# clone/patch).  ORKNN_REPO selects where the upstream repository is cloned.
REPO="${ORKNN_REPO:-$WORK/orangepi5plus-npu}"
ORKNN_SRC="${ORKNN_DIR:-$REPO/openrknn}"
ORKNN_COMMIT="${ORKNN_COMMIT:-63a1e99cddc9e50da828db33c8ac3c33bf518368}"
MODEL="${MODEL:?set MODEL=/absolute/path/to/model.rknn}"
INPUT="${INPUT:-}"
OUT_INITRD="${OUT_INITRD:-$BOOT/initrd-rknn.gz}"
BUILDER_IMAGE="${BUILDER_IMAGE:-rk3588-qemu-builder}"

# Docker Desktop needs Windows paths for bind mounts in Git Bash.
to_host_path() {
    if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf "%s" "$1"; fi
}
mkdir -p "$BOOT"

if [ -z "${ORKNN_DIR:-}" ]; then
    if [ ! -d "$REPO/.git" ]; then
        git -c core.autocrlf=false clone \
            https://github.com/widgetii/orangepi5plus-npu.git "$REPO"
    fi
    git -C "$REPO" config core.autocrlf false
    git -C "$REPO" fetch --depth 1 origin "$ORKNN_COMMIT"
    git -C "$REPO" checkout -f --detach "$ORKNN_COMMIT"
    # Patches add files such as openrknn_cpu.c; checkout alone leaves those
    # untracked files behind.  The clone under WORK is managed by this script.
    git -C "$REPO" clean -fdx >/dev/null
    for PATCH in "$NPU_DIR"/patches/*.patch; do
        if ! git -C "$REPO" apply --ignore-whitespace --check "$PATCH"; then
            echo "failed to apply $(basename "$PATCH")" >&2
            exit 1
        fi
        git -C "$REPO" apply --ignore-whitespace "$PATCH"
        echo "applied $(basename "$PATCH")"
    done
fi
[ -d "$ORKNN_SRC/src" ] || {
    echo "openrknn source not found at $ORKNN_SRC/src" >&2
    exit 1
}

if [ ! -f "$BOOT/busybox" ]; then
    docker pull --platform linux/arm64 busybox:stable-musl >/dev/null
    CID=$(docker create --platform linux/arm64 busybox:stable-musl)
    docker cp "$CID:/bin/busybox" "$BOOT/busybox"
    docker rm "$CID" >/dev/null
    chmod +x "$BOOT/busybox"
fi

echo "==> cross-compiling test_rknn"
MSYS_NO_PATHCONV=1 docker run --rm \
    -v "$(to_host_path "$WORK"):/work" -v "$(to_host_path "$NPU_DIR"):/npu:ro" \
    -v "$(to_host_path "$ORKNN_SRC"):/openrknn:ro" \
    $BUILDER_IMAGE bash -lc "
set -e
cd /work
aarch64-linux-gnu-gcc -static -O2 -Wall -I/openrknn/include \
  -I/openrknn/src -o /work/qemu-boot/test_rknn \
  /npu/guest/test_rknn.c \
  /openrknn/src/openrknn_api.c \
  /openrknn/src/openrknn_proxy.c \
  /openrknn/src/openrknn_model.c \
  /openrknn/src/openrknn_flatbuf.c \
  /openrknn/src/openrknn_query.c \
  /openrknn/src/openrknn_drm.c \
  /openrknn/src/openrknn_memory.c \
  /openrknn/src/openrknn_input.c \
  /openrknn/src/openrknn_run.c \
  /openrknn/src/openrknn_output.c \
  /openrknn/src/openrknn_cpu.c -ldl -lm
"

echo "==> packing initrd"
ROOT=$(mktemp -d)
mkdir -p "$ROOT"/{bin,lib,dev,proc,sys,tmp}
cp "$BOOT/busybox" "$ROOT/bin/busybox"
for cmd in sh cat ls mount sleep ln dmesg mknod grep head uname insmod poweroff; do ln -sf busybox "$ROOT/bin/$cmd"; done
cp "$BOOT/test_rknn" "$ROOT/bin/"
cp "$MODEL" "$ROOT/model.rknn"
if [ -n "${EXTRA_MODULES:-}" ]; then
    mkdir -p "$ROOT/modules"
    for m in $EXTRA_MODULES; do cp "$m" "$ROOT/modules/"; done
fi
if [ -n "$INPUT" ] && [ -f "$INPUT" ]; then cp "$INPUT" "$ROOT/input.bin"; fi
cp "$NPU_DIR/guest/rootfs-rknn-init" "$ROOT/init"
chmod +x "$ROOT/init" "$ROOT/bin/busybox"
if command -v cpio >/dev/null 2>&1; then
    (cd "$ROOT" && find . | cpio -o -H newc 2>/dev/null | gzip > "$OUT_INITRD")
else
    MSYS_NO_PATHCONV=1 docker run --rm \
        -v "$(to_host_path "$ROOT"):/root:ro" \
        -v "$(to_host_path "$(dirname "$OUT_INITRD")"):/out" \
        -e OUT_NAME="$(basename "$OUT_INITRD")" \
        "$BUILDER_IMAGE" bash -lc 'cd /root && find . | cpio -o -H newc 2>/dev/null | gzip > "/out/$OUT_NAME"'
fi
rm -rf "$ROOT"
ls -lh "$OUT_INITRD"

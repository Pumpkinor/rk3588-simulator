#!/bin/bash
# Download the Armbian vendor kernel (6.1.115-rk35xx) and extract Image-vendor + modules.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NPU_DIR="$(dirname "$HERE")"
WORK="${WORK:-$PWD/.npu-build}"
BOOT="$WORK/qemu-boot"
mkdir -p "$BOOT"

MSYS_NO_PATHCONV=1 docker run --rm -v "$BOOT:/out" rk3588-qemu-builder bash -lc '
set -e
POOL="https://apt.armbian.com/pool/main/l/linux-6.1.115/"
DEB=$(curl -sSL "$POOL" | grep -o "linux-image-vendor-rk35xx_[^\"]*_arm64[^\"]*\.deb" | sort -V | tail -1)
echo "vendor package: $DEB"
cd /tmp
curl -sSL --retry 3 -o k.deb "$POOL$DEB"
rm -rf ext
dpkg-deb -x k.deb ext
cp ext/boot/vmlinuz-* /out/Image-vendor
rm -rf /out/modules-vendor
cp -a ext/lib/modules /out/modules-vendor
ls -lh /out/Image-vendor
find /out/modules-vendor -name "virtio_net.ko" -o -name "virtio_blk.ko" -o -name "rknpu.ko" | head
'
echo "kernel: $BOOT/Image-vendor"

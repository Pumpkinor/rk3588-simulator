"""Create the fake sysfs/frames/GPIO state used by the guest runtime.

SIM_CAMERA_MODE picks the hardware the application detects: "single" exposes
one camera (device version v1: the first video node is used as it is), "dual"
four video nodes (v2: LeftCam and RightCam are stitched), which is what
camera.device_version() concludes from the number of /dev/video* nodes.
"""
import os
import shutil
from pathlib import Path

nodes = [0, 1, 2, 3] if os.environ.get("SIM_CAMERA_MODE", "single") == "dual" else [0]
root = Path(os.environ.get("SIM_SYS_DIR", "/run/sim/sys"))
shutil.rmtree(root / "video4linux", ignore_errors=True)
(root / "video4linux").mkdir(parents=True, exist_ok=True)
for n in nodes:
    dev = root / "video4linux" / f"video{n}"
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "index").write_text("0\n")
    (dev / "name").write_text(f"SIM Camera {n}\n")
    usb = root / "usb" / f"1-1.{n + 1}"
    iface = usb / f"1-1.{n + 1}:1.0"
    iface.mkdir(parents=True, exist_ok=True)
    (usb / "busnum").write_text(f"{1 + n}\n")
    (usb / "devnum").write_text(f"{2 + n}\n")
    link = dev / "device"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(iface)

# thermal zones as the board reports them (system_monitor: the zone type
# selects the sensor, temp is in millidegrees); the application enumerates
# /sys/class/thermal and the shim leads its reads here
thermal = root / "thermal"
for n, (kind, temp) in enumerate((("soc-thermal", 51000), ("npu-thermal", 48000))):
    zone = thermal / f"thermal_zone{n}"
    zone.mkdir(parents=True, exist_ok=True)
    (zone / "type").write_text(kind + "\n")
    (zone / "temp").write_text(f"{temp}\n")

frames = Path(os.environ.get("SIM_VIDEO_DIR", "/run/sim/frames"))
frames.mkdir(parents=True, exist_ok=True)
# the single-camera device shows a whole page on its only camera
left = "video0.jpg" if nodes == [0, 1, 2, 3] else "single.jpg"
for name, target in ((left, "video0.jpg"), ("video2.jpg", "video2.jpg")):
    dst = frames / target
    if dst.exists():
        continue
    src = Path("/opt/sim/frames") / name
    if src.exists():
        shutil.copyfile(src, dst)

Path(os.environ.get("SIM_GPIO_STATE", "/run/sim/gpio.json")).write_text(
    '{"outputs":{"5":0,"7":0},"inputs":{"0":1,"1":1,"2":1,"8":1}}'
)
print("simulator sysfs/frames ready (cameras: %s)" % ", ".join("video%d" % n for n in nodes))

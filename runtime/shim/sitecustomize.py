"""Runtime compatibility shims for a demo application in the simulator.

Loaded with PYTHONPATH=/opt/sim.  It redirects the sysfs/proc paths used by
the simulated hardware and keeps the application's own files untouched.
"""
import builtins
import glob
import io
import json
import os
import os.path as _op
import subprocess

_FAKE_SYS = os.environ.get("SIM_SYS_DIR", "/opt/sim/sys")
_REAL_OPEN = builtins.open
_REAL_LISTDIR = os.listdir
_REAL_REALPATH = os.path.realpath
_REAL_GLOB = glob.glob
_FAKE_SERIAL = os.environ.get("SIM_CPU_SERIAL", "SIMULATED-CPU-0001")

# Keep idempotence if sitecustomize is imported more than once.
if not getattr(builtins, "_sim_path_shim_installed", False):
    def _map_sys(path):
        path = os.fspath(path)
        if path == "/sys/class/video4linux" or path.startswith("/sys/class/video4linux/"):
            return path.replace("/sys/class/video4linux", _FAKE_SYS + "/video4linux", 1)
        if path.startswith("/sys/class/thermal"):
            return path.replace("/sys/class/thermal", _FAKE_SYS + "/thermal", 1)
        return path

    def _sim_open(file, mode="r", *args, **kwargs):
        try:
            path = os.fspath(file)
        except TypeError:
            return _REAL_OPEN(file, mode, *args, **kwargs)
        if path == "/proc/cpuinfo":
            text = "processor\t: 0\nSerial\t\t: " + _FAKE_SERIAL + "\n"
            if "b" in mode:
                return io.BytesIO(text.encode())
            return io.StringIO(text)
        return _REAL_OPEN(_map_sys(path), mode, *args, **kwargs)

    def _sim_listdir(path="."):
        if os.fspath(path).rstrip("/") == "/sys/class/video4linux":
            return _REAL_LISTDIR(_FAKE_SYS + "/video4linux")
        return _REAL_LISTDIR(path)

    def _sim_glob(pathname, *args, **kwargs):
        # glob scans the directory itself (scandir), so redirect the pattern
        if isinstance(pathname, str) and pathname.startswith("/sys/class/thermal"):
            real = _FAKE_SYS + "/thermal" + pathname[len("/sys/class/thermal"):]
            return [p.replace(_FAKE_SYS + "/thermal", "/sys/class/thermal", 1)
                    for p in _REAL_GLOB(real, *args, **kwargs)]
        return _REAL_GLOB(pathname, *args, **kwargs)

    def _sim_realpath(path, *args, **kwargs):
        return _REAL_REALPATH(_map_sys(path), *args, **kwargs)

    builtins.open = _sim_open
    os.listdir = _sim_listdir
    os.path.realpath = _sim_realpath
    glob.glob = _sim_glob
    builtins._sim_path_shim_installed = True

_REAL_SUBPROCESS_RUN = subprocess.run

_V4L2_CONTROLS = {
    "brightness": ("int", 0, 255, 1, 128),
    "contrast": ("int", 0, 255, 1, 128),
    "saturation": ("int", 0, 255, 1, 128),
    "hue": ("int", -2000, 2000, 1, 0),
    "sharpness": ("int", 0, 255, 1, 128),
    "gamma": ("int", 100, 300, 1, 100),
    "gain": ("int", 0, 255, 1, 0),
    "exposure_auto": ("menu", 1, 3, 1, 3),
    "exposure_absolute": ("int", 1, 5000, 1, 150),
    "white_balance_temperature": ("int", 2800, 6500, 1, 4600),
    "white_balance_automatic": ("bool", 0, 1, 1, 1),
    "white_balance_temperature_auto": ("bool", 0, 1, 1, 1),
    "focus": ("int", 0, 255, 1, 128),
    "focus_auto": ("bool", 0, 1, 1, 1),
    "focus_automatic_continuous": ("bool", 0, 1, 1, 1),
    "power_line_frequency": ("menu", 0, 2, 1, 1),
    "backlight_compensation": ("int", 0, 2, 1, 1),
}


def _v4l2_stdout(cmd):
    text = " ".join(str(c) for c in cmd)
    if "--list-formats-ext" in text:
        return ("[0]: 'MJPG' (Motion-JPEG, compressed)\n"
                "\tSize: Discrete 3840x3104\n"
                "\t\tInterval: Discrete 0.067s (15.000 fps)\n")
    if "-l" in cmd or "--list-ctrls" in cmd:
        lines = []
        for name, (typ, mn, mx, step, default) in _V4L2_CONTROLS.items():
            lines.append(f"{name} 0x00980900 ({typ}) min={mn} max={mx} step={step} default={default} value={default}")
        return "\n".join(lines) + "\n"
    keys = []
    for arg in cmd:
        if str(arg).startswith("--get-ctrl="):
            keys.extend(str(arg).split("=", 1)[1].split(","))
    if keys:
        out = []
        for key in keys:
            default = _V4L2_CONTROLS.get(key, ("int", 0, 1, 1, 1))[4]
            out.append(f"{key}: {default}")
        return "\n".join(out) + "\n"
    return ""


def _sim_subprocess_run(cmd, *args, **kwargs):
    if isinstance(cmd, (list, tuple)) and cmd and os.path.basename(str(cmd[0])) == "v4l2-ctl":
        return subprocess.CompletedProcess(cmd, 0, _v4l2_stdout(cmd), "")
    return _REAL_SUBPROCESS_RUN(cmd, *args, **kwargs)


if not getattr(subprocess, "_sim_v4l2_shim_installed", False):
    subprocess.run = _sim_subprocess_run
    subprocess._sim_v4l2_shim_installed = True

# The application derives its advertised URL from a UDP probe to
# 10.255.255.255.  Inside Docker that yields the bridge IP, which a browser on
# the host cannot reach.  Make the probe fail so the app falls back to
# 127.0.0.1; compose publishes the app port on the host as well.
import socket

_REAL_SOCKET_CONNECT = socket.socket.connect


def _sim_socket_connect(self, address):
    if isinstance(address, tuple) and address[:2] == ("10.255.255.255", 1):
        raise OSError("simulator: local IP probe disabled")
    return _REAL_SOCKET_CONNECT(self, address)


if not getattr(socket, "_sim_probe_shim_installed", False):
    socket.socket.connect = _sim_socket_connect
    socket._sim_probe_shim_installed = True

# Optional frame-read tracing: shows whether the application's background
# reader observes newly uploaded camera frames.
if os.environ.get("SIM_CAMERA_DEBUG") == "1":
    try:
        import cv2

        _REAL_CAP_READ = cv2.VideoCapture.read

        def _sim_cap_read(self):
            ret, frame = _REAL_CAP_READ(self)
            try:
                mean = round(float(frame.mean()), 1) if ret and frame is not None else None
                import hashlib
                digest = hashlib.md5(frame.tobytes()).hexdigest()[:8] if ret and frame is not None else None
            except Exception:
                mean = digest = None
            print(f"[camera-sim] read ret={ret} shape={None if frame is None else frame.shape} "
                  f"mean={mean} hash={digest}", flush=True)
            return ret, frame

        cv2.VideoCapture.read = _sim_cap_read
    except Exception as _exc:  # pragma: no cover - diagnostics only
        print("[camera-sim] cv2 read patch failed:", _exc)

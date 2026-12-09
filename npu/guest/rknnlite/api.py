"""RKNNLite-compatible wrapper around openrknn's librknn_api.so.

The application expects the board's Python ``rknnlite`` package.  This module
provides the same small API surface and calls the real RKNN C API
(``rknn_init``/``rknn_query``/``rknn_inputs_set``/``rknn_run``/
``rknn_outputs_get``), which openrknn implements and submits to the RKNPU
driver.  The .rknn models are parsed and executed as .rknn, not converted to
ONNX.

Contexts are cached per (model, core mask) so the application's many OCR pools
share a few NPU contexts.  The emulated NPU keeps one register file per core
and a model's task stream omits registers it wrote in an earlier task, so runs
of different contexts on one core must not interleave: by default every
inference (inputs_set → run → outputs_get → release) is serialized process
wide (RKNNLITE_SERIALIZE=0 restores per-context locks only).

RKNNLITE_VERBOSE=1 prints one timing line per inference on the console.
"""
import ctypes
import hashlib
import os
import threading
import time

import numpy as np

os.environ.setdefault("ORKNN_OWN", "init,query,input,run,outputs")

_LIB_PATH = os.environ.get("RKNN_LIB_PATH", "/usr/lib/librknn_api.so")
_lib = ctypes.CDLL(_LIB_PATH)

c_uint32 = ctypes.c_uint32
c_int = ctypes.c_int
c_int8 = ctypes.c_int8
c_uint8 = ctypes.c_uint8
c_float = ctypes.c_float
c_void_p = ctypes.c_void_p
c_uint64 = ctypes.c_uint64

RKNN_QUERY_IN_OUT_NUM = 0
RKNN_QUERY_INPUT_ATTR = 1
RKNN_QUERY_OUTPUT_ATTR = 2

RKNN_TENSOR_FLOAT32 = 0
RKNN_TENSOR_UINT8 = 3
RKNN_TENSOR_NCHW = 0
RKNN_TENSOR_NHWC = 1

# Per-core execution scheduler: RK3588 has three independent NPU cores
# (masks 1, 2, 4), each with its own register file.  Instead of serializing
# every inference process-wide, serialize only per core and dispatch models
# cached on multiple cores (like rec.pt across cores 0/1/2) to whichever
# core is currently free.  Set RKNNLITE_SERIALIZE=1 to force global serial.
_serialize = os.environ.get("RKNNLITE_SERIALIZE", "0") == "1"
_verbose = os.environ.get("RKNNLITE_VERBOSE", "0") == "1"
_run_lock = threading.Lock()
_sched_lock = threading.Lock()
_sched_cond = threading.Condition(_sched_lock)
_busy_cores = set()


class _Log:
    def e(self, *args, **kwargs):
        print("[rknnlite]", *args)

    def w(self, *args, **kwargs):
        pass

    def i(self, *args, **kwargs):
        pass


class _InputOutputNum(ctypes.Structure):
    _fields_ = [("n_input", c_uint32), ("n_output", c_uint32)]


class _TensorAttr(ctypes.Structure):
    _fields_ = [
        ("index", c_uint32),
        ("n_dims", c_uint32),
        ("dims", c_uint32 * 16),
        ("name", ctypes.c_char * 256),
        ("n_elems", c_uint32),
        ("size", c_uint32),
        ("fmt", c_int),
        ("type", c_int),
        ("qnt_type", c_int),
        ("fl", c_int8),
        ("zp", ctypes.c_int32),
        ("scale", c_float),
        ("w_stride", c_uint32),
        ("size_with_stride", c_uint32),
        ("pass_through", c_uint8),
        ("h_stride", c_uint32),
    ]


class _Input(ctypes.Structure):
    _fields_ = [
        ("index", c_uint32),
        ("buf", c_void_p),
        ("size", c_uint32),
        ("pass_through", c_uint8),
        ("type", c_int),
        ("fmt", c_int),
    ]


class _Output(ctypes.Structure):
    _fields_ = [
        ("want_float", c_uint8),
        ("is_prealloc", c_uint8),
        ("index", c_uint32),
        ("buf", c_void_p),
        ("size", c_uint32),
    ]


_lib.rknn_init.argtypes = [ctypes.POINTER(c_uint64), c_void_p, c_uint32, c_uint32, c_void_p]
_lib.rknn_init.restype = c_int
_lib.rknn_query.argtypes = [c_uint64, c_int, c_void_p, c_uint32]
_lib.rknn_query.restype = c_int
_lib.rknn_inputs_set.argtypes = [c_uint64, c_uint32, ctypes.POINTER(_Input)]
_lib.rknn_inputs_set.restype = c_int
_lib.rknn_run.argtypes = [c_uint64, c_void_p]
_lib.rknn_run.restype = c_int
_lib.rknn_outputs_get.argtypes = [c_uint64, c_uint32, ctypes.POINTER(_Output), c_void_p]
_lib.rknn_outputs_get.restype = c_int
_lib.rknn_outputs_release.argtypes = [c_uint64, c_uint32, ctypes.POINTER(_Output)]
_lib.rknn_outputs_release.restype = c_int
_lib.rknn_destroy.argtypes = [c_uint64]
_lib.rknn_destroy.restype = c_int
_lib.rknn_set_core_mask.argtypes = [c_uint64, c_int]
_lib.rknn_set_core_mask.restype = c_int


class _Entry:
    def __init__(self, ctx, n_input, n_output, out_attrs, model_buf, mask, digest):
        self.ctx = ctx
        self.n_input = n_input
        self.n_output = n_output
        self.out_attrs = out_attrs
        self.model_buf = model_buf
        self.mask = int(mask)
        self.digest = digest
        self.refs = 0
        self.lock = threading.Lock()


_cache = {}
_cache_by_digest = {}
_cache_lock = threading.Lock()


def _query_attr(ctx, index, output):
    attr = _TensorAttr()
    attr.index = index
    cmd = RKNN_QUERY_OUTPUT_ATTR if output else RKNN_QUERY_INPUT_ATTR
    ret = _lib.rknn_query(ctx, cmd, ctypes.byref(attr), ctypes.sizeof(attr))
    return ret, attr


def _create_entry(data, mask, digest):
    buf = ctypes.create_string_buffer(bytes(data))
    ctx = c_uint64(0)
    ret = _lib.rknn_init(ctypes.byref(ctx), buf, len(data), 0, None)
    if ret != 0:
        raise RuntimeError(f"rknn_init failed: {ret}")
    cm = _lib.rknn_set_core_mask(ctx.value, int(mask))
    if cm != 0:
        print(f"[rknnlite] rknn_set_core_mask(0x{int(mask):x}) failed: {cm}")
    num = _InputOutputNum()
    ret = _lib.rknn_query(ctx.value, RKNN_QUERY_IN_OUT_NUM, ctypes.byref(num), ctypes.sizeof(num))
    if ret != 0:
        _lib.rknn_destroy(ctx.value)
        raise RuntimeError(f"rknn_query(IN_OUT_NUM) failed: {ret}")
    out_attrs = []
    for i in range(num.n_output):
        r, attr = _query_attr(ctx.value, i, True)
        out_attrs.append(attr if r == 0 else None)
    return _Entry(ctx.value, num.n_input, num.n_output, out_attrs, buf, mask, digest)


_digest_memo = []


def _digest(data):
    """sha256 of the model bytes, memoized per object: rknnpool hands the same
    (cached) bytes object to every context of a model, so hash it once."""
    for obj, value in _digest_memo:
        if obj is data:
            return value
    value = hashlib.sha256(data).hexdigest()
    _digest_memo.append((data, value))
    return value


def _get_entry(data, mask):
    digest = _digest(data)
    key = f"{digest}:{int(mask)}"
    with _cache_lock:
        entry = _cache.get(key)
        if entry is None:
            entry = _create_entry(data, mask, digest)
            _cache[key] = entry
            _cache_by_digest.setdefault(digest, []).append(entry)
            print(f"[rknnlite] rknn_init ok ctx={entry.ctx} mask=0x{int(mask):x} "
                  f"in={entry.n_input} out={entry.n_output}")
        entry.refs += 1
        return key, entry


def _acquire_core_entry(preferred):
    """Pick a free NPU core among cached single-core contexts for the same
    model, so concurrent pool workers spread across cores 0/1/2."""
    with _cache_lock:
        cands = [e for e in _cache_by_digest.get(preferred.digest, (preferred,))
                 if e.mask in (1, 2, 4)]
    if preferred not in cands:
        cands.insert(0, preferred)
    else:
        cands.remove(preferred)
        cands.insert(0, preferred)
    with _sched_cond:
        while True:
            for cand in cands:
                if cand.mask not in _busy_cores:
                    _busy_cores.add(cand.mask)
                    return cand
            _sched_cond.wait()


def _release_core_entry(entry):
    with _sched_cond:
        _busy_cores.discard(entry.mask)
        _sched_cond.notify_all()


class RKNNLite:
    NPU_CORE_0 = 1
    NPU_CORE_1 = 2
    NPU_CORE_2 = 4
    NPU_CORE_0_1 = 3
    NPU_CORE_0_1_2 = 7
    NPU_CORE_AUTO = 0

    def __init__(self, *args, **kwargs):
        self.rknn_data = None
        self.rknn_log = _Log()
        self._key = None
        self._entry = None
        self._mask = 0

    def load_rknn(self, path):
        if path is None:
            return -1
        if isinstance(path, (bytes, bytearray, memoryview)):
            self.rknn_data = bytes(path)
            return 0
        try:
            with open(path, "rb") as f:
                self.rknn_data = f.read()
            return 0
        except OSError as exc:
            self.rknn_log.e("load_rknn failed:", exc)
            return -1

    def init_runtime(self, *args, **kwargs):
        if self.rknn_data is None:
            self.rknn_log.e("init_runtime called without model bytes")
            return -1
        try:
            mask = int(kwargs.get("core_mask", 0) or 0)
        except (TypeError, ValueError):
            mask = 0
        try:
            # NPU_CORE_AUTO is pinned to core 0: the emulated cores keep one
            # register file each, and a model's task stream must stay on it
            mask = int(mask) or 1
            self._mask = int(mask)
            self._key, self._entry = _get_entry(self.rknn_data, mask)
        except Exception as exc:
            self.rknn_log.e(f"init_runtime failed: {exc}")
            return -1
        return 0

    @staticmethod
    def _reshape(buf, attr):
        arr = np.frombuffer(buf, dtype=np.float32).copy()
        if attr is not None and attr.n_dims > 0:
            shape = [int(attr.dims[i]) for i in range(attr.n_dims)]
            if shape and int(np.prod(shape)) == arr.size:
                return arr.reshape(shape)
        return arr

    def inference(self, inputs=None, data_format=None, data_type=None):
        if not self._entry:
            raise RuntimeError("RKNN runtime has not been initialized")
        if not inputs:
            raise ValueError("inference requires at least one input")
        entry = self._entry
        if isinstance(data_format, str):
            data_format = [data_format]
        arrays = [np.ascontiguousarray(x) for x in inputs[: entry.n_input]]
        structs = (_Input * len(arrays))()
        for i, arr in enumerate(arrays):
            structs[i].index = i
            structs[i].buf = arr.ctypes.data_as(c_void_p)
            structs[i].size = arr.nbytes
            structs[i].pass_through = 0
            structs[i].type = RKNN_TENSOR_UINT8 if arr.dtype == np.uint8 else RKNN_TENSOR_FLOAT32
            # same default as rknn-toolkit-lite2: NHWC unless told otherwise
            fmt = data_format[i] if data_format and i < len(data_format) else "nhwc"
            structs[i].fmt = RKNN_TENSOR_NCHW if str(fmt).lower() == "nchw" else RKNN_TENSOR_NHWC

        started = time.time()
        if _serialize:
            chosen = entry
            _run_lock.acquire()
        else:
            chosen = _acquire_core_entry(entry)
        try:
            ret = _lib.rknn_inputs_set(chosen.ctx, len(arrays), structs)
            if ret != 0:
                raise RuntimeError(f"rknn_inputs_set failed: {ret}")
            ret = _lib.rknn_run(chosen.ctx, None)
            if ret != 0:
                raise RuntimeError(f"rknn_run failed: {ret}")
            outs = (_Output * chosen.n_output)()
            for i in range(chosen.n_output):
                outs[i].want_float = 1
                outs[i].is_prealloc = 0
                outs[i].index = i
            ret = _lib.rknn_outputs_get(chosen.ctx, chosen.n_output, outs, None)
            if ret != 0:
                raise RuntimeError(f"rknn_outputs_get failed: {ret}")
            results = []
            for i in range(chosen.n_output):
                if outs[i].buf and outs[i].size:
                    n_f = outs[i].size // 4
                    arr = np.ctypeslib.as_array((c_float * n_f).from_address(outs[i].buf)).copy()
                    attr = chosen.out_attrs[i]
                    if attr is not None and attr.n_dims > 0:
                        shape = [int(attr.dims[d]) for d in range(attr.n_dims)]
                        if shape and int(np.prod(shape)) == arr.size:
                            arr = arr.reshape(shape)
                    results.append(arr)
                else:
                    results.append(np.empty((0,), dtype=np.float32))
            _lib.rknn_outputs_release(chosen.ctx, chosen.n_output, outs)
        finally:
            if _serialize:
                _run_lock.release()
            else:
                _release_core_entry(chosen)
        if _verbose:
            shapes = [list(r.shape) for r in results]
            print(f"[rknnlite] inference ctx={chosen.ctx} mask=0x{chosen.mask:x} "
                  f"{(time.time() - started) * 1000:.0f} ms outputs={shapes}", flush=True)
        return results

    def release(self):
        if self._entry is None:
            return 0
        with _cache_lock:
            entry = self._entry
            entry.refs -= 1
            if entry.refs <= 0:
                _lib.rknn_destroy(entry.ctx)
                _cache.pop(self._key, None)
                lst = _cache_by_digest.get(entry.digest)
                if lst and entry in lst:
                    lst.remove(entry)
        self._entry = None
        self._key = None
        return 0

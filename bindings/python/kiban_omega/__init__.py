"""Pure-Python ctypes bindings for Kiban-Omega (`libkiban_omega_ffi`)."""

from __future__ import annotations

import array
import ctypes
import itertools
import json
import math
import os
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple


class KibanOmegaError(RuntimeError):
    """Raised when a Kiban-Omega FFI call returns a non-OK status."""


class _KoMemoryId(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]


class _KoDurabilityToken(ctypes.Structure):
    _fields_ = [("lane_id", ctypes.c_uint16), ("lsn", ctypes.c_uint64)]


class _KoTopEntry(ctypes.Structure):
    _fields_ = [
        ("rank_or_score", ctypes.c_uint64),
        ("stamp", ctypes.c_uint64),
        ("locator", ctypes.c_uint64),
    ]


class _KoStats(ctypes.Structure):
    _fields_ = [
        ("logical_writes", ctypes.c_uint64),
        ("logical_bytes", ctypes.c_uint64),
        ("device_bytes", ctypes.c_uint64),
        ("exact_dedup_hits", ctypes.c_uint64),
        ("near_dup_hits", ctypes.c_uint64),
        ("frames_healed_on_open", ctypes.c_uint64),
        ("write_amplification", ctypes.c_double),
    ]


@dataclass(frozen=True, slots=True)
class MemoryId:
    lo: int
    hi: int

    def to_hex(self) -> str:
        return f"{self.hi:016x}{self.lo:016x}"

    @classmethod
    def from_hex(cls, s: str) -> "MemoryId":
        if len(s) != 32:
            raise ValueError("MemoryId hex must be 32 hex chars")
        return cls(lo=int(s[16:], 16), hi=int(s[:16], 16))


@dataclass(frozen=True, slots=True)
class DurabilityToken:
    lane_id: int
    lsn: int


class CausalTokenVec:
    """Multi-lane causal dependency vector (join = elementwise max)."""

    __slots__ = ("lsns",)

    def __init__(self, num_lanes: int = 16) -> None:
        self.lsns = [0] * num_lanes

    def record(self, token: DurabilityToken) -> None:
        lsns = self.lsns
        lane = token.lane_id
        if lane < len(lsns) and token.lsn > lsns[lane]:
            lsns[lane] = token.lsn

    def join(self, other: "CausalTokenVec") -> "CausalTokenVec":
        out = CausalTokenVec(max(len(self.lsns), len(other.lsns)))
        for i in range(len(out.lsns)):
            a = self.lsns[i] if i < len(self.lsns) else 0
            b = other.lsns[i] if i < len(other.lsns) else 0
            out.lsns[i] = max(a, b)
        return out


@dataclass(frozen=True, slots=True)
class TopEntry:
    rank_or_score: int
    stamp: int
    locator: int


class _KoCognitiveHit(ctypes.Structure):
    _fields_ = [
        ("memory_id", _KoMemoryId),
        ("score", ctypes.c_float),
        ("semantic_score", ctypes.c_float),
        ("lexical_score", ctypes.c_float),
        ("graph_score", ctypes.c_float),
        ("temporal_score", ctypes.c_float),
        ("superseded", ctypes.c_int),
    ]


class _KoCognitiveChange(ctypes.Structure):
    _fields_ = [
        ("before", _KoMemoryId),
        ("after", _KoMemoryId),
        ("changed_at", ctypes.c_double),
        ("drift", ctypes.c_float),
        ("score", ctypes.c_float),
    ]


class _KoHyperbolicHit(ctypes.Structure):
    _fields_ = [
        ("memory_id", _KoMemoryId),
        ("distance", ctypes.c_float),
        ("score", ctypes.c_float),
        ("radius", ctypes.c_float),
    ]


class _KoEmbeddingDim(ctypes.Structure):
    _fields_ = [
        ("memory_id", _KoMemoryId),
        ("agent_id", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
    ]


_IS_LITTLE_ENDIAN = sys.byteorder == "little"
_NATIVE_F32_TYPESTRS = ("<f4", "=f4") if _IS_LITTLE_ENDIAN else (">f4", "=f4")
_NATIVE_F32_DTYPE = "<f4" if _IS_LITTLE_ENDIAN else ">f4"
_SIZE_T_SIZE = ctypes.sizeof(ctypes.c_size_t)
_SIZE_T_CODE = "Q" if _SIZE_T_SIZE == 8 else "I"

_STRUCT_MEM_ID = struct.Struct("QQ")
_STRUCT_DUR_TOK = struct.Struct("HQ")
_STRUCT_TOP_ENTRY = struct.Struct("QQQ")
_STRUCT_COG_HIT = struct.Struct("QQfffffi")
_STRUCT_HYP_HIT = struct.Struct("QQfff0Q")
_STRUCT_EMB_DIM = struct.Struct("QQII")

_MEM_ID_SIZE = ctypes.sizeof(_KoMemoryId)
_DUR_TOK_SIZE = ctypes.sizeof(_KoDurabilityToken)
_TOP_ENTRY_SIZE = ctypes.sizeof(_KoTopEntry)
_COG_HIT_SIZE = ctypes.sizeof(_KoCognitiveHit)
_HYP_HIT_SIZE = ctypes.sizeof(_KoHyperbolicHit)
_EMB_DIM_SIZE = ctypes.sizeof(_KoEmbeddingDim)

assert _STRUCT_MEM_ID.size == _MEM_ID_SIZE
assert _STRUCT_DUR_TOK.size == _DUR_TOK_SIZE
assert _STRUCT_TOP_ENTRY.size == _TOP_ENTRY_SIZE
assert _STRUCT_COG_HIT.size == _COG_HIT_SIZE
assert _STRUCT_HYP_HIT.size == _HYP_HIT_SIZE
assert _STRUCT_EMB_DIM.size == _EMB_DIM_SIZE

_HIT_UNPACK_FROM = _STRUCT_COG_HIT.unpack_from
_TOP_UNPACK_FROM = _STRUCT_TOP_ENTRY.unpack_from
_HYP_UNPACK_FROM = _STRUCT_HYP_HIT.unpack_from
_EMB_DIM_UNPACK_FROM = _STRUCT_EMB_DIM.unpack_from
_MEM_ID_UNPACK_FROM = _STRUCT_MEM_ID.unpack_from
_DUR_TOK_UNPACK_FROM = _STRUCT_DUR_TOK.unpack_from

_ARRAY = array.array
_C_CHAR_FROM_BUF = ctypes.c_char.from_buffer
_ADDRESSOF = ctypes.addressof
_BYREF = ctypes.byref

_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_LIB_CACHE_LOCK = threading.Lock()
_F32_STRUCT_CACHE: dict[int, struct.Struct] = {}


def _get_f32_struct(dim: int) -> struct.Struct:
    st = _F32_STRUCT_CACHE.get(dim)
    if st is None:
        st = struct.Struct(f"={dim}f")
        if len(_F32_STRUCT_CACHE) >= 64:
            _F32_STRUCT_CACHE.clear()
        _F32_STRUCT_CACHE[dim] = st
    return st


class _ThreadScratch:
    """Per-thread reusable ctypes scratch buffers (eliminates per-call allocs & frees)."""

    __slots__ = (
        "out_id",
        "out_id_ref",
        "out_tok",
        "out_tok_ref",
        "out_len",
        "out_len_ref",
        "out_int",
        "out_int_ref",
        "out_float",
        "out_float_ref",
        "hit_cap",
        "hit_arr",
        "hit_ptr",
        "top_cap",
        "top_arr",
        "top_ptr",
        "gate_cap",
        "gate_arr",
        "gate_ptr",
    )

    def __init__(self) -> None:
        self.out_id = _KoMemoryId()
        self.out_id_ref = _BYREF(self.out_id)
        self.out_tok = _KoDurabilityToken()
        self.out_tok_ref = _BYREF(self.out_tok)
        self.out_len = ctypes.c_size_t()
        self.out_len_ref = _BYREF(self.out_len)
        self.out_int = ctypes.c_int()
        self.out_int_ref = _BYREF(self.out_int)
        self.out_float = ctypes.c_float()
        self.out_float_ref = _BYREF(self.out_float)

        self.hit_cap = 64
        self.hit_arr = (_KoCognitiveHit * 64)()
        self.hit_ptr = _ADDRESSOF(self.hit_arr)

        self.top_cap = 32
        self.top_arr = (_KoTopEntry * 32)()
        self.top_ptr = _ADDRESSOF(self.top_arr)

        self.gate_cap = 16
        self.gate_arr = (ctypes.c_uint64 * 16)()
        self.gate_ptr = _ADDRESSOF(self.gate_arr)

    def ensure_hit_buf(self, needed: int) -> Tuple[Any, int, int]:
        if needed > self.hit_cap:
            cap = max(needed, self.hit_cap * 2)
            self.hit_arr = (_KoCognitiveHit * cap)()
            self.hit_ptr = _ADDRESSOF(self.hit_arr)
            self.hit_cap = cap
        return self.hit_arr, self.hit_ptr, self.hit_cap

    def ensure_top_buf(self, needed: int) -> Tuple[Any, int, int]:
        if needed > self.top_cap:
            cap = max(needed, self.top_cap * 2)
            self.top_arr = (_KoTopEntry * cap)()
            self.top_ptr = _ADDRESSOF(self.top_arr)
            self.top_cap = cap
        return self.top_arr, self.top_ptr, self.top_cap

    def ensure_gate_buf(self, needed: int) -> Tuple[Any, int]:
        if needed > self.gate_cap:
            cap = max(needed, self.gate_cap * 2)
            self.gate_arr = (ctypes.c_uint64 * cap)()
            self.gate_ptr = _ADDRESSOF(self.gate_arr)
            self.gate_cap = cap
        return self.gate_arr, self.gate_ptr


_TLS = threading.local()


def _get_scratch() -> _ThreadScratch:
    s = getattr(_TLS, "s", None)
    if s is None:
        s = _ThreadScratch()
        _TLS.s = s
    return s


def _as_f32_buf(vec: Any) -> Tuple[Any, int, Any]:
    """Convert a 1D float vector to ``(c_void_p_arg, count, keepalive_owner)``.

    Zero-copy for ``array('f')``, writable contiguous float32 NumPy arrays,
    4-byte-aligned ``bytes``/``bytearray``/``memoryview`` buffers, and ``ctypes.c_float`` arrays.
    Fast C-loop conversion via struct or array for Python ``list``/``tuple``/iterables.
    """
    if vec is None:
        return None, 0, None

    t = type(vec)
    if t is _ARRAY:
        if vec.typecode == "f":
            pin = memoryview(vec)
            addr, n = vec.buffer_info()
            return (addr, n, pin) if n else (None, 0, None)
        buf = _ARRAY("f", vec)
        addr, n = buf.buffer_info()
        return (addr, n, buf) if n else (None, 0, None)

    if t is list or t is tuple:
        n = len(vec)
        if n == 0:
            return None, 0, None
        if n <= 16384:
            raw = _get_f32_struct(n).pack(*vec)
            return raw, n, raw
        buf = _ARRAY("f", vec)
        addr, n = buf.buffer_info()
        return addr, n, buf

    if t is bytes:
        nbytes = len(vec)
        if nbytes == 0:
            return None, 0, None
        if nbytes & 3:
            raise ValueError("float32 bytes length must be a multiple of 4")
        return vec, nbytes >> 2, vec

    if t is bytearray:
        view = memoryview(vec)
        nbytes = view.nbytes
        if nbytes == 0:
            return None, 0, None
        if nbytes & 3:
            raise ValueError("float32 bytearray length must be a multiple of 4")
        pin = _C_CHAR_FROM_BUF(vec)
        addr = _ADDRESSOF(pin)
        if (addr & 3) == 0:
            return addr, nbytes >> 2, pin
        buf = _ARRAY("f")
        buf.frombytes(vec)
        addr, n = buf.buffer_info()
        return addr, n, buf

    if t is memoryview:
        nbytes = vec.nbytes
        if nbytes == 0:
            return None, 0, None
        fmt = vec.format
        if fmt in ("f", "=f", "@f", "B", "b", "c"):
            if nbytes & 3:
                raise ValueError("float32 memoryview byte length must be a multiple of 4")
            if vec.c_contiguous:
                if not vec.readonly:
                    pin = _C_CHAR_FROM_BUF(vec)
                    addr = _ADDRESSOF(pin)
                    if (addr & 3) == 0:
                        return addr, nbytes >> 2, pin
                elif type(vec.obj) is bytes and len(vec.obj) == nbytes:
                    return vec.obj, nbytes >> 2, vec.obj
            raw = vec.tobytes()
            return raw, nbytes >> 2, raw
        buf = _ARRAY("f", vec)
        addr, n = buf.buffer_info()
        return (addr, n, buf) if n else (None, 0, None)

    ai = getattr(vec, "__array_interface__", None)
    if ai is not None:
        # Export the actual storage instead of trusting an address supplied by
        # __array_interface__. The export stays alive while ctypes releases the GIL.
        if ai.get("typestr") not in _NATIVE_F32_TYPESTRS:
            vec = vec.astype(_NATIVE_F32_DTYPE, copy=False)
        view = memoryview(vec)
        if view.format not in ("f", "=f", "@f") or view.itemsize != 4:
            raise ValueError("expected a native float32 buffer")
        return _as_f32_buf(view)

    if isinstance(vec, ctypes.Array) and vec._type_ is ctypes.c_float:
        n = len(vec)
        return (_ADDRESSOF(vec), n, vec) if n else (None, 0, None)

    buf = _ARRAY("f", vec)
    addr, n = buf.buffer_info()
    return (addr, n, buf) if n else (None, 0, None)


def _as_f32_matrix(
    embeddings: Any,
    expected_rows: int,
    embedding_dim: Optional[int] = None,
) -> Tuple[Any, int, Any]:
    """Convert a batch of embeddings (2D array, flat 1D buffer, or sequence of vectors)
    into ``(c_void_p_arg, dim, keepalive_owner)`` for ``expected_rows`` items."""
    if embeddings is None:
        return None, 0, None

    t = type(embeddings)
    # 1. NumPy 2D or flat 1D array
    ai = getattr(embeddings, "__array_interface__", None)
    if ai is not None:
        shape = ai["shape"]
        if len(shape) == 2:
            rows, dim = shape
            if rows != expected_rows:
                raise ValueError(f"expected {expected_rows} embeddings, got {rows}")
            if embedding_dim is not None and embedding_dim != dim:
                raise ValueError(f"embedding_dim={embedding_dim} does not match array shape {shape}")
            if rows == 0 or dim == 0:
                return None, dim, None
            ptr, total, owner = _as_f32_buf(embeddings)
            if total != rows * dim:
                raise ValueError("embedding buffer size mismatch")
            return ptr, dim, owner
        if len(shape) == 1:
            if expected_rows == 0:
                if shape[0] != 0:
                    raise ValueError("non-empty embeddings for 0 items")
                return None, 0, None
            if embedding_dim is None:
                raise ValueError("embedding_dim is required for a flat 1D embeddings buffer")
            if shape[0] != expected_rows * embedding_dim:
                raise ValueError(
                    f"flat embeddings length {shape[0]} != {expected_rows} * {embedding_dim}"
                )
            if embedding_dim == 0:
                return None, 0, None
            ptr, total, owner = _as_f32_buf(embeddings)
            if total != expected_rows * embedding_dim:
                raise ValueError("embedding buffer size mismatch")
            return ptr, embedding_dim, owner

    # 2. Flat 1D buffer (array('f'), bytes, bytearray, memoryview)
    if t in (_ARRAY, bytes, bytearray, memoryview):
        if t is memoryview and embeddings.ndim == 2:
            rows, dim = embeddings.shape
            if rows != expected_rows:
                raise ValueError(f"expected {expected_rows} embeddings, got {rows}")
            if embedding_dim is not None and embedding_dim != dim:
                raise ValueError(f"embedding_dim={embedding_dim} does not match shape {embeddings.shape}")
            if rows == 0 or dim == 0:
                return None, dim, None
            ptr, total, owner = _as_f32_buf(embeddings)
            if total != rows * dim:
                raise ValueError("embedding buffer size mismatch")
            return ptr, dim, owner
        ptr, total, owner = _as_f32_buf(embeddings)
        if expected_rows == 0:
            if total != 0:
                raise ValueError("non-empty embeddings for 0 items")
            return None, 0, None
        if embedding_dim is None:
            if total == 0:
                return None, 0, None
            raise ValueError("embedding_dim is required for a flat 1D embeddings buffer")
        if total != expected_rows * embedding_dim:
            raise ValueError(
                f"flat embeddings length {total} != {expected_rows} * {embedding_dim}"
            )
        return (ptr, embedding_dim, owner) if embedding_dim else (None, 0, None)

    # 3. Sequence of per-item vectors (list[list[float]], list[array('f')], etc.)
    n_rows = len(embeddings)
    if n_rows != expected_rows:
        raise ValueError("need one embedding for each item, all of the same length")
    if n_rows == 0:
        return None, 0, None
    first = embeddings[0]
    dim = 0 if first is None else len(first)
    if embedding_dim is not None and embedding_dim != dim:
        raise ValueError(f"embedding_dim={embedding_dim} does not match vector length {dim}")
    if dim == 0:
        for e in embeddings:
            if e is not None and len(e) != 0:
                raise ValueError("need one embedding for each item, all of the same length")
        return None, 0, None
    first_t = type(first)
    if (first_t is list or first_t is tuple) and dim <= 16384:
        st = _get_f32_struct(dim)
        pack_into = st.pack_into
        step = dim * 4
        buf = bytearray(n_rows * step)
        off = 0
        for e in embeddings:
            if e is None or len(e) != dim:
                raise ValueError("need one embedding for each item, all of the same length")
            pack_into(buf, off, *e)
            off += step
        if off != len(buf):
            raise ValueError("embedding row count changed")
        addr = _ADDRESSOF(_C_CHAR_FROM_BUF(buf))
        if (addr & 3) == 0:
            return addr, dim, buf
        raw = bytes(buf)
        return raw, dim, raw
    flat = _ARRAY("f")
    extend = flat.extend
    for e in embeddings:
        if e is None or len(e) != dim:
            raise ValueError("need one embedding for each item, all of the same length")
        extend(e)
    if len(flat) != expected_rows * dim:
        raise ValueError("embedding buffer size mismatch")
    addr, _ = flat.buffer_info()
    return addr, dim, flat


def _pack_memory_ids(ids: Sequence[MemoryId]) -> Tuple[Any, int, Any]:
    n = len(ids)
    if n == 0:
        return None, 0, None
    arr = _ARRAY("Q")
    append = arr.append
    for m in ids:
        append(m.lo)
        append(m.hi)
    if len(arr) != 2 * n:
        raise ValueError("memory ID count changed")
    addr, _ = arr.buffer_info()
    return addr, n, arr


def _pack_utf8_sequence(items: Sequence[str], expected: int) -> Tuple[bytes, array.array, int]:
    encoded = [s.encode("utf-8") for s in items]
    if len(encoded) != expected:
        raise ValueError("string count changed")
    offsets = _ARRAY(_SIZE_T_CODE, itertools.accumulate(map(len, encoded), initial=0))
    buf = b"".join(encoded)
    off_addr, _ = offsets.buffer_info()
    return buf, offsets, off_addr


def _pack_f64_sequence(vals: Sequence[float], expected: int, name: str) -> Tuple[int, Any]:
    if len(vals) != expected:
        raise ValueError(f"{name} length {len(vals)} != {expected}")
    if type(vals) is _ARRAY and vals.typecode == "d":
        pin = memoryview(vals)
        if len(pin) != expected:
            raise ValueError(f"{name} length changed")
        addr, _ = vals.buffer_info()
        return addr, pin
    arr = _ARRAY("d", vals)
    if len(arr) != expected:
        raise ValueError(f"{name} length changed")
    addr, _ = arr.buffer_info()
    return addr, arr


def _unpack_cognitive_hits_buf(buf: Any, count: int) -> list[dict]:
    if count == 0:
        return []
    unpack = _HIT_UNPACK_FROM
    step = _COG_HIT_SIZE
    mem_cls = MemoryId
    out: list[dict] = []
    append = out.append
    off = 0
    for _ in range(count):
        lo, hi, score, sem, lex, graph, temp, sup = unpack(buf, off)
        append(
            {
                "memory_id": mem_cls(lo, hi),
                "score": score,
                "semantic_score": sem,
                "lexical_score": lex,
                "graph_score": graph,
                "temporal_score": temp,
                "superseded": bool(sup),
            }
        )
        off += step
    return out


def _unpack_top_entries_buf(buf: Any, count: int) -> List[TopEntry]:
    if count == 0:
        return []
    unpack = _TOP_UNPACK_FROM
    step = _TOP_ENTRY_SIZE
    entry_cls = TopEntry
    out: List[TopEntry] = []
    append = out.append
    off = 0
    for _ in range(count):
        rank, stamp, loc = unpack(buf, off)
        append(entry_cls(rank, stamp, loc))
        off += step
    return out


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    candidates: List[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("KIBAN_OMEGA_LIB")
    if env_path:
        candidates.append(Path(env_path))
    name = "libkiban_omega_ffi" + (".dylib" if sys.platform == "darwin" else ".so")
    here = Path(__file__).resolve()
    candidates.append(here.parent / name)  # An installed wheel brings its own.
    if len(here.parents) > 3:
        candidates.extend(
            here.parents[3] / "target" / d / name for d in ("release", "ci-release", "debug")
        )
    for c in candidates:
        if c.exists():
            resolved = c.resolve()
            with _LIB_CACHE_LOCK:
                cached = _LIB_CACHE.get(resolved)
                if cached is not None:
                    return cached
                lib = ctypes.CDLL(str(resolved))
                _bind_signatures(lib)
                _LIB_CACHE[resolved] = lib
                return lib
    raise FileNotFoundError(
        f"{name} not found. `pip install kiban-omega` brings it for Linux and macOS (on Windows, "
        "use WSL). In a checkout, run `cargo build --release -p kiban-omega-ffi`"
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.ko_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ko_open.restype = ctypes.c_int

    lib.ko_open_flags.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ko_open_flags.restype = ctypes.c_int

    lib.ko_open_secure.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ko_open_secure.restype = ctypes.c_int

    lib.ko_close.argtypes = [ctypes.c_void_p]
    lib.ko_close.restype = None

    lib.ko_put_new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KoMemoryId),
        ctypes.POINTER(_KoDurabilityToken),
    ]
    lib.ko_put_new.restype = ctypes.c_int

    lib.ko_put_key.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KoDurabilityToken),
    ]
    lib.ko_put_key.restype = ctypes.c_int

    lib.ko_get_id.argtypes = [
        ctypes.c_void_p,
        _KoMemoryId,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_get_id.restype = ctypes.c_int

    lib.ko_get_key.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_get_key.restype = ctypes.c_int

    lib.ko_free_buf.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    lib.ko_free_buf.restype = None

    lib.ko_top_important.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(_KoTopEntry)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_top_important.restype = ctypes.c_int

    lib.ko_top_important_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_top_important_into.restype = ctypes.c_int

    lib.ko_recent_for_agent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(_KoTopEntry)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_recent_for_agent.restype = ctypes.c_int

    lib.ko_recent_for_agent_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_recent_for_agent_into.restype = ctypes.c_int

    lib.ko_free_entries.argtypes = [ctypes.POINTER(_KoTopEntry), ctypes.c_size_t]
    lib.ko_free_entries.restype = None

    lib.ko_output_gate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.ko_output_gate.restype = ctypes.c_int

    lib.ko_commit.argtypes = [ctypes.c_void_p, _KoDurabilityToken, ctypes.c_int]
    lib.ko_commit.restype = ctypes.c_int

    lib.ko_sync_all.argtypes = [ctypes.c_void_p]
    lib.ko_sync_all.restype = ctypes.c_int

    lib.ko_compact.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.ko_compact.restype = ctypes.c_int

    lib.ko_delete_memory.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        _KoMemoryId,
        ctypes.POINTER(_KoDurabilityToken),
    ]
    lib.ko_delete_memory.restype = ctypes.c_int

    lib.ko_purge_deleted.argtypes = [ctypes.c_void_p]
    lib.ko_purge_deleted.restype = ctypes.c_int

    lib.ko_memory_id_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(_KoMemoryId),
    ]
    lib.ko_memory_id_at.restype = ctypes.c_int

    lib.ko_set_embeddings.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_set_embeddings.restype = ctypes.c_int

    lib.ko_embedding_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(_KoEmbeddingDim)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_embedding_dims.restype = ctypes.c_int
    lib.ko_free_embedding_dims.argtypes = [ctypes.POINTER(_KoEmbeddingDim), ctypes.c_size_t]
    lib.ko_free_embedding_dims.restype = None

    lib.ko_is_superseded.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        _KoMemoryId,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.ko_is_superseded.restype = ctypes.c_int

    lib.ko_on_llm_wait_hint.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.ko_on_llm_wait_hint.restype = ctypes.c_int

    lib.ko_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KoStats)]
    lib.ko_stats.restype = ctypes.c_int

    lib.ko_put_memory_cognitive.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_char_p,
        ctypes.POINTER(_KoMemoryId),
        ctypes.POINTER(_KoDurabilityToken),
    ]
    lib.ko_put_memory_cognitive.restype = ctypes.c_int

    lib.ko_put_memories_cognitive_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_void_p,  # texts_buf
        ctypes.c_void_p,  # text_offsets
        ctypes.c_void_p,  # embs_buf
        ctypes.c_size_t,  # emb_dim
        ctypes.c_void_p,  # entities_buf
        ctypes.c_void_p,  # entity_offsets
        ctypes.c_void_p,  # lambdas
        ctypes.c_double,  # default_lambda
        ctypes.c_void_p,  # importances
        ctypes.c_double,  # default_importance
        ctypes.c_void_p,  # ts_secs
        ctypes.c_double,  # default_ts_secs
        ctypes.c_void_p,  # fact_keys_buf
        ctypes.c_void_p,  # fact_key_offsets
        ctypes.c_void_p,  # out_ids
        ctypes.c_void_p,  # out_tokens
    ]
    lib.ko_put_memories_cognitive_batch.restype = ctypes.c_int

    lib.ko_search_cognitive.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.POINTER(ctypes.POINTER(_KoCognitiveHit)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_cognitive.restype = ctypes.c_int

    lib.ko_search_cognitive_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_cognitive_into.restype = ctypes.c_int

    lib.ko_put_memory_bitemporal.argtypes = list(lib.ko_put_memory_cognitive.argtypes[:11]) + [
        ctypes.c_double,  # valid_from
        ctypes.c_double,  # valid_to
        ctypes.c_double,  # tx_time
        ctypes.POINTER(_KoMemoryId),
        ctypes.POINTER(_KoDurabilityToken),
    ]
    lib.ko_put_memory_bitemporal.restype = ctypes.c_int
    lib.ko_put_memory_scoped.argtypes = (
        list(lib.ko_put_memory_bitemporal.argtypes[:2])
        + [ctypes.c_char_p]  # scope
        + list(lib.ko_put_memory_bitemporal.argtypes[2:])
    )
    lib.ko_put_memory_scoped.restype = ctypes.c_int

    lib.ko_search_cognitive_tt.argtypes = list(lib.ko_search_cognitive.argtypes[:9]) + [
        ctypes.c_float,  # w_semantic (negative = default)
        ctypes.c_float,  # w_lexical
        ctypes.c_float,  # w_graph
        ctypes.c_float,  # w_temporal
        ctypes.c_double,  # as_of_valid (NaN = unset)
        ctypes.c_double,  # as_of_tx
        ctypes.c_double,  # valid_between lo
        ctypes.c_double,  # valid_between hi
        ctypes.POINTER(ctypes.POINTER(_KoCognitiveHit)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_cognitive_tt.restype = ctypes.c_int

    lib.ko_search_cognitive_tt_into.argtypes = list(lib.ko_search_cognitive.argtypes[:9]) + [
        ctypes.c_float,  # w_semantic
        ctypes.c_float,  # w_lexical
        ctypes.c_float,  # w_graph
        ctypes.c_float,  # w_temporal
        ctypes.c_double,  # as_of_valid
        ctypes.c_double,  # as_of_tx
        ctypes.c_double,  # valid_between lo
        ctypes.c_double,  # valid_between hi
        ctypes.c_void_p,  # out_buf
        ctypes.c_size_t,  # cap
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_cognitive_tt_into.restype = ctypes.c_int

    lib.ko_search_cognitive_changes_into.argtypes = list(lib.ko_search_cognitive.argtypes[:8]) + [
        ctypes.c_double,  # between lo
        ctypes.c_double,  # between hi
        ctypes.POINTER(_KoCognitiveChange),
        ctypes.c_size_t,  # cap
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_cognitive_changes_into.restype = ctypes.c_int

    lib.ko_free_cognitive_hits.argtypes = [ctypes.POINTER(_KoCognitiveHit), ctypes.c_size_t]
    lib.ko_free_cognitive_hits.restype = None

    lib.ko_record_cognitive_feedback.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.ko_record_cognitive_feedback.restype = ctypes.c_int

    lib.ko_set_cognitive_static_offset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.ko_set_cognitive_static_offset.restype = ctypes.c_int

    lib.ko_put_memory_cognitive_with_context.argtypes = (
        list(lib.ko_put_memory_cognitive.argtypes[:11])
        + [
            ctypes.c_char_p,  # channel
            ctypes.c_char_p,  # kind
            ctypes.c_int,  # is_external
            ctypes.c_char_p,  # typed_entities_lines
            ctypes.c_char_p,  # speakers_csv
            ctypes.POINTER(_KoMemoryId),
            ctypes.POINTER(_KoDurabilityToken),
        ]
    )
    lib.ko_put_memory_cognitive_with_context.restype = ctypes.c_int

    lib.ko_search_cognitive_sessions.argtypes = (
        list(lib.ko_search_cognitive.argtypes[:9])
        + [
            ctypes.c_size_t,  # prefix_k
            ctypes.c_size_t,  # pool_size
            ctypes.c_char_p,  # target_entity_type
            ctypes.c_int,  # allow_external
            ctypes.c_double,  # gap_secs
            ctypes.POINTER(ctypes.POINTER(_KoCognitiveHit)),
            ctypes.POINTER(ctypes.c_size_t),
        ]
    )
    lib.ko_search_cognitive_sessions.restype = ctypes.c_int

    lib.ko_set_cognitive_constraint_schema.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,  # predicates_lines
        ctypes.c_char_p,  # roles_lines
        ctypes.c_char_p,  # excluded_kinds_csv
        ctypes.c_int,  # use_default_stopwords
    ]
    lib.ko_set_cognitive_constraint_schema.restype = ctypes.c_int

    lib.ko_search_cognitive_with_abstention.argtypes = (
        list(lib.ko_search_cognitive.argtypes[:9])
        + [
            ctypes.c_float,  # cosine_threshold
            ctypes.POINTER(ctypes.c_int),  # out_decision
            ctypes.POINTER(ctypes.c_float),  # out_max_cosine
            ctypes.POINTER(ctypes.POINTER(_KoCognitiveHit)),
            ctypes.POINTER(ctypes.c_size_t),
        ]
    )
    lib.ko_search_cognitive_with_abstention.restype = ctypes.c_int

    lib.ko_put_memory_cognitive_hyperbolic.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_float,  # abstraction_radius (< 0 = None)
        ctypes.c_char_p,  # entities_csv
        ctypes.c_double,  # lambda
        ctypes.c_double,  # s0
        ctypes.c_double,  # t0
        ctypes.c_char_p,  # fact_key
        ctypes.POINTER(_KoMemoryId),
        ctypes.POINTER(_KoDurabilityToken),
    ]
    lib.ko_put_memory_cognitive_hyperbolic.restype = ctypes.c_int

    lib.ko_search_cognitive_hyperbolic.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_float,  # query_radius (< 0 = None)
        ctypes.c_float,  # min_radius (< 0 = None)
        ctypes.c_float,  # max_radius (< 0 = None)
        ctypes.c_size_t,  # k
        ctypes.c_size_t,  # rerank_candidates
        ctypes.POINTER(ctypes.POINTER(_KoHyperbolicHit)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_cognitive_hyperbolic.restype = ctypes.c_int

    lib.ko_free_hyperbolic_hits.argtypes = [ctypes.POINTER(_KoHyperbolicHit), ctypes.c_size_t]
    lib.ko_free_hyperbolic_hits.restype = None

    lib.ko_put_memory_with_provenance.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,  # scope
        ctypes.c_char_p,  # text_ptr
        ctypes.c_size_t,  # text_len
        ctypes.c_void_p,  # emb_ptr
        ctypes.c_size_t,  # emb_len
        ctypes.c_char_p,  # entities_csv
        ctypes.c_double,  # lambda
        ctypes.c_double,  # s0
        ctypes.c_double,  # t0
        ctypes.c_char_p,  # fact_key
        ctypes.c_double,  # valid_from
        ctypes.c_double,  # valid_to
        ctypes.c_double,  # tx_time
        ctypes.c_uint8,   # trust_tier
        ctypes.c_uint64,  # branch_id
        ctypes.c_char_p,  # source_utf8
        ctypes.POINTER(_KoMemoryId),
        ctypes.POINTER(_KoDurabilityToken),
        ctypes.c_void_p,  # out_commitment_32
    ]
    lib.ko_put_memory_with_provenance.restype = ctypes.c_int

    lib.ko_blame_memory_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        _KoMemoryId,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_blame_memory_json.restype = ctypes.c_int

    lib.ko_scrub_text_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_scrub_text_json.restype = ctypes.c_int

    lib.ko_diff_memory_branch_detailed_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_diff_memory_branch_detailed_json.restype = ctypes.c_int

    lib.ko_fork_memory_branch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.ko_fork_memory_branch.restype = ctypes.c_int

    lib.ko_put_memory_on_branch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint8,
        ctypes.c_char_p,
        ctypes.POINTER(_KoMemoryId),
        ctypes.c_void_p,
    ]
    lib.ko_put_memory_on_branch.restype = ctypes.c_int

    lib.ko_search_memory_branch_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_memory_branch_into.restype = ctypes.c_int

    lib.ko_diff_memory_branch_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_diff_memory_branch_json.restype = ctypes.c_int

    lib.ko_merge_memory_branch_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_merge_memory_branch_json.restype = ctypes.c_int

    lib.ko_discard_memory_branch.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.ko_discard_memory_branch.restype = ctypes.c_int

    lib.ko_list_memory_branches_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_list_memory_branches_json.restype = ctypes.c_int

    lib.ko_forget_fact_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_forget_fact_json.restype = ctypes.c_int

    lib.ko_fact_history_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_fact_history_json.restype = ctypes.c_int


_SECRET_GUARD_MODES = {"off": 0, "redact": 1, "reject": 2}
_TRUST_TIERS = {
    "untrusted_external": 0,
    "tainted_session": 1,
    "verified_agent": 2,
    "human_signed": 3,
}



def _check_u32(value: int, name: str = "agent_id") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 0xFFFF_FFFF:
        raise ValueError(f"{name} must be an integer in 0..=4294967295, got {value!r}")
    return value


def _check_u16(value: int, name: str = "lane_id") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 0xFFFF:
        raise ValueError(f"{name} must be an integer in 0..=65535, got {value!r}")
    return value


class KibanOmega:
    """Embedded Kiban-Omega storage engine handle.

    Keep borrowed input buffers unchanged while calls are in progress. Wait for
    pending calls to finish before closing this handle.
    """

    def __init__(
        self,
        path: str | Path,
        num_lanes: int = 4,
        enable_parity: bool = True,
        lib_path: Optional[str] = None,
        low_memory: bool = False,
        secret_guard: str = "redact",
        signing_key: Optional[Tuple[str, bytes]] = None,
    ) -> None:
        """``low_memory`` keeps values and embeddings in an unnamed file next to the store instead
        of in RAM. ``secret_guard`` controls pre-WAL credential protection (``'redact'``,
        ``'reject'``, or ``'off'``). ``signing_key`` is an optional ``(signer_id, key_32_bytes)``
        tuple for keyed BLAKE3 ``KPR1`` provenance commitments."""
        if secret_guard not in _SECRET_GUARD_MODES:
            raise ValueError(f"secret_guard must be one of {sorted(_SECRET_GUARD_MODES)}")
        lib = _load_lib(lib_path)
        self._lib = lib
        self._ptr = ctypes.c_void_p()
        flags = (1 if enable_parity else 0) | (2 if low_memory else 0)
        if secret_guard == "redact" and signing_key is None:
            rc = lib.ko_open_flags(
                str(path).encode("utf-8"),
                num_lanes,
                flags,
                _BYREF(self._ptr),
            )
        else:
            signer_id_b: Optional[bytes] = None
            key_b: Optional[bytes] = None
            if signing_key is not None:
                sid, raw_key = signing_key
                if not sid or len(raw_key) != 32:
                    raise ValueError("signing_key must be (non_empty_id, 32_bytes)")
                signer_id_b = sid.encode("utf-8")
                key_b = bytes(raw_key)
            rc = lib.ko_open_secure(
                str(path).encode("utf-8"),
                num_lanes,
                flags,
                _SECRET_GUARD_MODES[secret_guard],
                signer_id_b,
                key_b,
                _BYREF(self._ptr),
            )
        if rc != 0:
            raise KibanOmegaError(f"ko_open failed with status {rc}")

        # Pre-bind hot FFI callables directly on the instance to avoid attribute lookups.
        self._fn_put_new = lib.ko_put_new
        self._fn_put_key = lib.ko_put_key
        self._fn_get_id = lib.ko_get_id
        self._fn_get_key = lib.ko_get_key
        self._fn_free_buf = lib.ko_free_buf
        self._fn_top_important_into = lib.ko_top_important_into
        self._fn_recent_for_agent_into = lib.ko_recent_for_agent_into
        self._fn_output_gate = lib.ko_output_gate
        self._fn_put_cog = lib.ko_put_memory_cognitive
        self._fn_put_cog_bt = lib.ko_put_memory_bitemporal
        self._fn_put_cog_batch = lib.ko_put_memories_cognitive_batch
        self._fn_search_cog_into = lib.ko_search_cognitive_into
        self._fn_search_cog_tt_into = lib.ko_search_cognitive_tt_into

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and ptr.value:
            self._lib.ko_close(ptr)
            self._ptr = ctypes.c_void_p()

    def __enter__(self) -> "KibanOmega":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def put_new(
        self,
        agent_id: int,
        value: bytes,
        importance: float = 1.0,
        ts_secs: Optional[float] = None,
    ) -> Tuple[MemoryId, DurabilityToken]:
        _check_u32(agent_id, 'agent_id')
        ts = time.time() if ts_secs is None else ts_secs
        s = _get_scratch()
        rc = self._fn_put_new(
            self._ptr,
            agent_id,
            importance,
            ts,
            value,
            len(value),
            s.out_id_ref,
            s.out_tok_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_new failed: {rc}")
        return MemoryId(s.out_id.lo, s.out_id.hi), DurabilityToken(s.out_tok.lane_id, s.out_tok.lsn)

    def put_key(self, key: bytes, value: bytes, lane_id: int = 0) -> DurabilityToken:
        _check_u16(lane_id, 'lane_id')
        s = _get_scratch()
        rc = self._fn_put_key(
            self._ptr,
            lane_id,
            key,
            len(key),
            value,
            len(value),
            s.out_tok_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_key failed: {rc}")
        return DurabilityToken(s.out_tok.lane_id, s.out_tok.lsn)

    def get_id(self, mem_id: MemoryId) -> Optional[bytes]:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        s = _get_scratch()
        rc = self._fn_get_id(
            self._ptr,
            _KoMemoryId(mem_id.lo, mem_id.hi),
            _BYREF(out_ptr),
            s.out_len_ref,
        )
        if rc == 1:
            return None
        if rc != 0:
            raise KibanOmegaError(f"ko_get_id failed: {rc}")
        n = s.out_len.value
        try:
            return ctypes.string_at(out_ptr, n)
        finally:
            self._fn_free_buf(out_ptr, n)

    def get_key(self, key: bytes) -> Optional[bytes]:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        s = _get_scratch()
        rc = self._fn_get_key(
            self._ptr, key, len(key), _BYREF(out_ptr), s.out_len_ref
        )
        if rc == 1:
            return None
        if rc != 0:
            raise KibanOmegaError(f"ko_get_key failed: {rc}")
        n = s.out_len.value
        try:
            return ctypes.string_at(out_ptr, n)
        finally:
            self._fn_free_buf(out_ptr, n)

    def top_important(self, agent_id: int, k: int = 10) -> List[TopEntry]:
        _check_u32(agent_id, 'agent_id')
        if k <= 0:
            return []
        s = _get_scratch()
        buf, ptr, cap = s.ensure_top_buf(k)
        rc = self._fn_top_important_into(self._ptr, agent_id, k, ptr, cap, s.out_len_ref)
        if rc != 0:
            raise KibanOmegaError(f"ko_top_important failed: {rc}")
        return _unpack_top_entries_buf(buf, s.out_len.value)

    def recent_for_agent(self, agent_id: int, k: int = 10) -> List[TopEntry]:
        _check_u32(agent_id, 'agent_id')
        if k <= 0:
            return []
        s = _get_scratch()
        buf, ptr, cap = s.ensure_top_buf(k)
        rc = self._fn_recent_for_agent_into(self._ptr, agent_id, k, ptr, cap, s.out_len_ref)
        if rc != 0:
            raise KibanOmegaError(f"ko_recent_for_agent failed: {rc}")
        return _unpack_top_entries_buf(buf, s.out_len.value)

    def output_gate(self, causal: CausalTokenVec) -> bool:
        lsns = causal.lsns
        n = len(lsns)
        s = _get_scratch()
        if n > 0:
            gate_arr, gate_ptr = s.ensure_gate_buf(n)
            for i in range(n):
                gate_arr[i] = lsns[i]
        else:
            gate_ptr = None
        rc = self._fn_output_gate(self._ptr, gate_ptr, n, s.out_int_ref)
        if rc != 0:
            raise KibanOmegaError(f"ko_output_gate failed: {rc}")
        return bool(s.out_int.value)

    def commit(self, token: DurabilityToken, full: bool = True) -> None:
        """Wait until the write behind ``token``, and every earlier one of its lane, survives a
        power failure, or with ``full=False`` a crash of this process, even SIGKILL. The latter
        does not wait for the disk, and a power failure can take the last few milliseconds."""
        rc = self._lib.ko_commit(
            self._ptr, _KoDurabilityToken(token.lane_id, token.lsn), 2 if full else 1
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_commit failed: {rc}")

    def sync_all(self) -> None:
        rc = self._lib.ko_sync_all(self._ptr)
        if rc != 0:
            raise KibanOmegaError(f"ko_sync_all failed: {rc}")

    def compact(self) -> bool:
        s = _get_scratch()
        rc = self._lib.ko_compact(self._ptr, s.out_int_ref)
        if rc != 0:
            raise KibanOmegaError(f"ko_compact failed: {rc}")
        return bool(s.out_int.value)

    def delete_memory(self, agent_id: int, mem_id: MemoryId) -> Optional[DurabilityToken]:
        """Delete a memory from reads and search. ``None`` if the agent has none with this id.
        Call :meth:`purge_deleted` to also take the text off the disk."""
        _check_u32(agent_id, 'agent_id')
        s = _get_scratch()
        rc = self._lib.ko_delete_memory(
            self._ptr,
            agent_id,
            _KoMemoryId(mem_id.lo, mem_id.hi),
            s.out_tok_ref,
        )
        if rc == 1:
            return None
        if rc != 0:
            raise KibanOmegaError(f"ko_delete_memory failed: {rc}")
        return DurabilityToken(s.out_tok.lane_id, s.out_tok.lsn)

    def purge_deleted(self) -> None:
        """Remove the text of all memories deleted so far from the store's files."""
        rc = self._lib.ko_purge_deleted(self._ptr)
        if rc != 0:
            raise KibanOmegaError(f"ko_purge_deleted failed: {rc}")

    def memory_id_at(self, locator: int) -> Optional[MemoryId]:
        """The id of the memory a :class:`TopEntry` points to, unless deleted since."""
        s = _get_scratch()
        rc = self._lib.ko_memory_id_at(self._ptr, locator, s.out_id_ref)
        if rc == 1:
            return None
        if rc != 0:
            raise KibanOmegaError(f"ko_memory_id_at failed: {rc}")
        return MemoryId(s.out_id.lo, s.out_id.hi)

    def set_embeddings(
        self,
        agent_id: int,
        mem_ids: Sequence[MemoryId],
        embeddings: Any,
        *,
        embedding_dim: Optional[int] = None,
    ) -> int:
        """Replace the embeddings of memories stored earlier, durably. Empty ones take them
        away. To change the length, take all of an agent's away first. Returns how many
        memories changed: ids the agent has no memory for are skipped.

        ``embeddings`` may be a sequence of per-memory float sequences/arrays, a 2D contiguous
        float32 array (e.g. NumPy ``ndarray``), or a flat 1D buffer with ``embedding_dim`` set.
        """
        _check_u32(agent_id, 'agent_id')
        if embeddings is None:
            raise ValueError("need one embedding for each id")
        n_ids = len(mem_ids)
        emb_ptr, dim, _emb_keep = _as_f32_matrix(embeddings, n_ids, embedding_dim)
        ids_ptr, packed_count, _ids_keep = _pack_memory_ids(mem_ids)
        if packed_count != n_ids:
            raise ValueError("memory ID count changed")
        s = _get_scratch()
        rc = self._lib.ko_set_embeddings(
            self._ptr,
            agent_id,
            ids_ptr,
            n_ids,
            emb_ptr,
            dim,
            s.out_len_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_set_embeddings failed: {rc}")
        return s.out_len.value

    def embedding_dims(self) -> List[Tuple[int, MemoryId, int]]:
        """Every memory that search knows, as (agent, id, length of its embedding or 0)."""
        out_ptr = ctypes.POINTER(_KoEmbeddingDim)()
        s = _get_scratch()
        rc = self._lib.ko_embedding_dims(self._ptr, _BYREF(out_ptr), s.out_len_ref)
        if rc != 0:
            raise KibanOmegaError(f"ko_embedding_dims failed: {rc}")
        count = s.out_len.value
        try:
            if count == 0:
                return []
            raw = ctypes.string_at(out_ptr, count * _EMB_DIM_SIZE)
            unpack = _EMB_DIM_UNPACK_FROM
            step = _EMB_DIM_SIZE
            mem_cls = MemoryId
            out: List[Tuple[int, MemoryId, int]] = []
            append = out.append
            off = 0
            for _ in range(count):
                lo, hi, agent_id, dim = unpack(raw, off)
                append((agent_id, mem_cls(lo, hi), dim))
                off += step
            return out
        finally:
            self._lib.ko_free_embedding_dims(out_ptr, count)

    def is_superseded(self, agent_id: int, mem_id: MemoryId) -> bool:
        """Whether a newer memory with the same ``fact_key`` has replaced this one."""
        _check_u32(agent_id, 'agent_id')
        s = _get_scratch()
        rc = self._lib.ko_is_superseded(
            self._ptr,
            agent_id,
            _KoMemoryId(mem_id.lo, mem_id.hi),
            s.out_int_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_is_superseded failed: {rc}")
        return bool(s.out_int.value)

    def on_llm_wait_hint(self, agent_id: int) -> None:
        _check_u32(agent_id, 'agent_id')
        self._lib.ko_on_llm_wait_hint(self._ptr, agent_id)

    def stats(self) -> dict:
        """Write counters and deduplication cache statistics.

        ``logical_writes`` and ``logical_bytes`` count cognitive memory writes and, when
        the deduplication cache is fed, its writes. The cache is off by default, so device
        bytes and dedup hit counters remain 0."""
        st = _KoStats()
        rc = self._lib.ko_stats(self._ptr, _BYREF(st))
        if rc != 0:
            raise KibanOmegaError(f"ko_stats failed: {rc}")
        return {
            "logical_writes": st.logical_writes,
            "logical_bytes": st.logical_bytes,
            "device_bytes": st.device_bytes,
            "exact_dedup_hits": st.exact_dedup_hits,
            "near_dup_hits": st.near_dup_hits,
            "frames_healed_on_open": st.frames_healed_on_open,
            "write_amplification": st.write_amplification,
        }

    def put_memory_cognitive(
        self,
        agent_id: int,
        text: str,
        embedding: Any = None,
        entities: Optional[Sequence[str]] = None,
        decay_lambda: float = 1e-5,
        importance: float = 1.0,
        ts_secs: Optional[float] = None,
        fact_key: Optional[str] = None,
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        tx_time: Optional[float] = None,
        scope: Optional[str] = None,
    ) -> Tuple[MemoryId, DurabilityToken]:
        """Store a cognitive memory. Bitemporal: ``valid_from``/``valid_to`` bound when the fact is
        true in the world (default ``[ts_secs, +inf)``); ``tx_time`` is when it was learned
        (default ``ts_secs``). Writes sharing a ``fact_key`` form a version chain.

        ``scope`` names the project it belongs to, for an agent that works on several. Searches
        still cover all of them, but those with an embedding rank near copies lower and prefer
        the projects that a question is about.

        ``embedding`` accepts ``None``, ``array('f')``, ``memoryview``, raw float32 ``bytes`` /
        ``bytearray``, float32 NumPy ``ndarray`` (zero-copy when writable and C-contiguous), or Python ``list[float]``.
        """
        _check_u32(agent_id, 'agent_id')
        ts = time.time() if ts_secs is None else ts_secs
        text_b = text.encode("utf-8")
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(embedding)
        ent_csv = ",".join(entities).encode("utf-8") if entities else None
        fk_b = fact_key.encode("utf-8") if fact_key else None
        s = _get_scratch()
        if scope:
            rc = self._lib.ko_put_memory_scoped(
                self._ptr,
                agent_id,
                scope.encode("utf-8"),
                text_b,
                len(text_b),
                emb_ptr,
                emb_len,
                ent_csv,
                decay_lambda,
                importance,
                ts,
                fk_b,
                ts if valid_from is None else valid_from,
                math.inf if valid_to is None else valid_to,
                ts if tx_time is None else tx_time,
                s.out_id_ref,
                s.out_tok_ref,
            )
        elif valid_from is None and valid_to is None and tx_time is None:
            rc = self._fn_put_cog(
                self._ptr,
                agent_id,
                text_b,
                len(text_b),
                emb_ptr,
                emb_len,
                ent_csv,
                decay_lambda,
                importance,
                ts,
                fk_b,
                s.out_id_ref,
                s.out_tok_ref,
            )
        else:
            rc = self._fn_put_cog_bt(
                self._ptr,
                agent_id,
                text_b,
                len(text_b),
                emb_ptr,
                emb_len,
                ent_csv,
                decay_lambda,
                importance,
                ts,
                fk_b,
                ts if valid_from is None else valid_from,
                math.inf if valid_to is None else valid_to,
                ts if tx_time is None else tx_time,
                s.out_id_ref,
                s.out_tok_ref,
            )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_memory_cognitive failed: {rc}")
        return MemoryId(s.out_id.lo, s.out_id.hi), DurabilityToken(s.out_tok.lane_id, s.out_tok.lsn)

    def put_memory_with_provenance(
        self,
        agent_id: int,
        text: str,
        *,
        trust: str = "verified_agent",
        source: str = "agent",
        branch_id: int = 0,
        scope: Optional[str] = None,
        embedding: Any = None,
        entities: Optional[Sequence[str]] = None,
        decay_lambda: float = 1e-5,
        importance: float = 1.0,
        ts_secs: Optional[float] = None,
        fact_key: Optional[str] = None,
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        tx_time: Optional[float] = None,
    ) -> Tuple[MemoryId, DurabilityToken, str]:
        """Store a cognitive memory with sealed ``KPR1`` provenance and return
        ``(memory_id, durability_token, commitment_hex)``."""
        _check_u32(agent_id, 'agent_id')
        if trust not in _TRUST_TIERS:
            raise ValueError(f"trust must be one of {sorted(_TRUST_TIERS)}")
        ts = time.time() if ts_secs is None else ts_secs
        text_b = text.encode("utf-8")
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(embedding)
        ent_csv = ",".join(entities).encode("utf-8") if entities else None
        fk_b = fact_key.encode("utf-8") if fact_key else None
        scope_b = scope.encode("utf-8") if scope else None
        source_b = source.encode("utf-8") if source else None
        commit_buf = (ctypes.c_uint8 * 32)()
        s = _get_scratch()
        rc = self._lib.ko_put_memory_with_provenance(
            self._ptr,
            agent_id,
            scope_b,
            text_b,
            len(text_b),
            emb_ptr,
            emb_len,
            ent_csv,
            decay_lambda,
            importance,
            ts,
            fk_b,
            ts if valid_from is None else valid_from,
            math.inf if valid_to is None else valid_to,
            ts if tx_time is None else tx_time,
            _TRUST_TIERS[trust],
            branch_id,
            source_b,
            s.out_id_ref,
            s.out_tok_ref,
            _ADDRESSOF(commit_buf),
        )
        if rc == -4:
            raise PermissionError("secret guard rejected memory write before WAL")
        if rc != 0:
            raise KibanOmegaError(f"ko_put_memory_with_provenance failed: {rc}")
        return (
            MemoryId(s.out_id.lo, s.out_id.hi),
            DurabilityToken(s.out_tok.lane_id, s.out_tok.lsn),
            bytes(commit_buf).hex(),
        )

    def blame_memory(self, agent_id: int, mem_id: MemoryId) -> Optional[dict]:
        """Inspect ``mem_id`` and check its ``KPR1`` commitment (`kiban why`).

        ``verified`` is only true if ``verification`` is ``"signed"``: made with this store's
        signing key for exactly this text. The other values are ``"unsigned"`` (the hash matches,
        but anybody can make one), ``"key_unavailable"``, ``"mismatch"`` and ``"none"``. Even then
        the commitment says nothing about the ``unverified_fields``."""
        _check_u32(agent_id, 'agent_id')
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_blame_memory_json(
            self._ptr,
            agent_id,
            _KoMemoryId(mem_id.lo, mem_id.hi),
            _BYREF(out_ptr),
            _BYREF(out_len),
        )
        if rc == 1:
            return None
        if rc != 0:
            raise KibanOmegaError(f"ko_blame_memory_json failed: {rc}")
        try:
            raw = ctypes.string_at(out_ptr, out_len.value)
        finally:
            self._fn_free_buf(out_ptr, out_len.value)
        return json.loads(raw.decode("utf-8"))

    def scrub_text(self, text: str) -> dict:
        """What the secret guard makes of ``text``, without storing it: ``action`` (``"pass"``,
        ``"redact"`` or ``"reject"``), ``text`` as a write would store it (``None`` if rejected)
        and the ``rules`` that found something. Ask this before a text goes anywhere else, such as
        to an embedding model. Writes go through the guard anyway."""
        raw = text.encode("utf-8")
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_scrub_text_json(
            self._ptr, raw, len(raw), _BYREF(out_ptr), _BYREF(out_len)
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_scrub_text_json failed: {rc}")
        try:
            out = ctypes.string_at(out_ptr, out_len.value)
        finally:
            self._fn_free_buf(out_ptr, out_len.value)
        return json.loads(out.decode("utf-8"))

    def fork_memory_branch(self, agent_id: int, name: str = "fork") -> int:
        """Fork an O(1) copy-on-write speculative memory branch for ``agent_id``."""
        _check_u32(agent_id, 'agent_id')
        out_id = ctypes.c_uint64()
        rc = self._lib.ko_fork_memory_branch(
            self._ptr, agent_id, name.encode("utf-8"), _BYREF(out_id)
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_fork_memory_branch failed: {rc}")
        return int(out_id.value)

    def fork(self, agent_id: int, name: str = "fork") -> "MemoryBranch":
        """Context-managed O(1) CoW memory branch (auto-discards unless ``.merge()`` is called)."""
        _check_u32(agent_id, 'agent_id')
        return MemoryBranch(self, self.fork_memory_branch(agent_id, name))

    def put_memory_on_branch(
        self,
        branch_id: int,
        text: str,
        *,
        trust: str = "verified_agent",
        source: str = "branch",
        scope: Optional[str] = None,
        embedding: Any = None,
        entities: Optional[Sequence[str]] = None,
        decay_lambda: float = 1e-5,
        importance: float = 1.0,
        ts_secs: Optional[float] = None,
        fact_key: Optional[str] = None,
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        tx_time: Optional[float] = None,
    ) -> Tuple[MemoryId, str]:
        if trust not in _TRUST_TIERS:
            raise ValueError(f"trust must be one of {sorted(_TRUST_TIERS)}")
        ts = time.time() if ts_secs is None else ts_secs
        text_b = text.encode("utf-8")
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(embedding)
        ent_csv = ",".join(entities).encode("utf-8") if entities else None
        fk_b = fact_key.encode("utf-8") if fact_key else None
        scope_b = scope.encode("utf-8") if scope else None
        source_b = source.encode("utf-8") if source else None
        commit_buf = (ctypes.c_uint8 * 32)()
        s = _get_scratch()
        rc = self._lib.ko_put_memory_on_branch(
            self._ptr,
            branch_id,
            scope_b,
            text_b,
            len(text_b),
            emb_ptr,
            emb_len,
            ent_csv,
            decay_lambda,
            importance,
            ts,
            fk_b,
            ts if valid_from is None else valid_from,
            math.inf if valid_to is None else valid_to,
            ts if tx_time is None else tx_time,
            _TRUST_TIERS[trust],
            source_b,
            s.out_id_ref,
            _ADDRESSOF(commit_buf),
        )
        if rc == -4:
            raise PermissionError("secret guard or branch policy rejected write")
        if rc == 1:
            raise KeyError(f"unknown branch_id {branch_id}")
        if rc != 0:
            raise KibanOmegaError(f"ko_put_memory_on_branch failed: {rc}")
        return MemoryId(s.out_id.lo, s.out_id.hi), bytes(commit_buf).hex()

    def search_memory_branch(
        self,
        branch_id: int,
        query_text: str,
        query_embedding: Any = None,
        now_t: Optional[float] = None,
        k: int = 10,
    ) -> list[dict]:
        if k <= 0:
            return []
        ts = time.time() if now_t is None else now_t
        q_b = query_text.encode("utf-8") if query_text else b""
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(query_embedding)
        s = _get_scratch()
        hit_buf, hit_ptr, hit_cap = s.ensure_hit_buf(k)
        rc = self._lib.ko_search_memory_branch_into(
            self._ptr,
            branch_id,
            q_b,
            len(q_b),
            emb_ptr,
            emb_len,
            ts,
            k,
            hit_ptr,
            hit_cap,
            s.out_len_ref,
        )
        if rc == 1:
            raise KeyError(f"unknown branch_id {branch_id}")
        if rc != 0:
            raise KibanOmegaError(f"ko_search_memory_branch_into failed: {rc}")
        return _unpack_cognitive_hits_buf(hit_buf, s.out_len.value)

    def _read_json_call(self, fn: Any, arg: int) -> Any:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t()
        rc = fn(self._ptr, arg, _BYREF(out_ptr), _BYREF(out_len))
        if rc == -4:
            raise PermissionError("branch operation denied by policy")
        if rc == 1:
            raise KeyError(f"unknown branch_id {arg}")
        if rc != 0:
            raise KibanOmegaError(f"branch FFI call failed: {rc}")
        try:
            raw = ctypes.string_at(out_ptr, out_len.value)
        finally:
            self._fn_free_buf(out_ptr, out_len.value)
        return json.loads(raw.decode("utf-8"))

    def diff_memory_branch(self, branch_id: int) -> dict:
        return self._read_json_call(self._lib.ko_diff_memory_branch_json, branch_id)

    def diff_memory_branch_detailed(self, branch_id: int) -> dict:
        """``diff_memory_branch`` with ``before`` (on main now) and ``after`` (on the branch) in
        every entry. ``None`` where a side does not have the memory. The digest is the same."""
        return self._read_json_call(self._lib.ko_diff_memory_branch_detailed_json, branch_id)

    def merge_memory_branch(self, branch_id: int) -> dict:
        return self._read_json_call(self._lib.ko_merge_memory_branch_json, branch_id)

    def discard_memory_branch(self, branch_id: int) -> None:
        rc = self._lib.ko_discard_memory_branch(self._ptr, branch_id)
        if rc == 1:
            raise KeyError(f"unknown branch_id {branch_id}")
        if rc != 0:
            raise KibanOmegaError(f"ko_discard_memory_branch failed: {rc}")

    def list_memory_branches(self, agent_id: int) -> list[dict]:
        _check_u32(agent_id, 'agent_id')
        return self._read_json_call(self._lib.ko_list_memory_branches_json, agent_id)

    def forget_fact(self, agent_id: int, fact_key: str) -> list[MemoryId]:
        """Delete EVERY version of ``fact_key`` and purge its bytes from disk (no resurrection)."""
        _check_u32(agent_id, 'agent_id')
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_forget_fact_json(
            self._ptr, agent_id, fact_key.encode("utf-8"), _BYREF(out_ptr), _BYREF(out_len)
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_forget_fact_json failed: {rc}")
        try:
            raw = ctypes.string_at(out_ptr, out_len.value)
        finally:
            self._fn_free_buf(out_ptr, out_len.value)
        data = json.loads(raw.decode("utf-8"))
        return [MemoryId.from_hex(h) for h in data["deleted"]]

    def fact_history(self, agent_id: int, fact_key: str) -> list[dict]:
        """Return every bitemporal version of ``fact_key`` (newest first) with KPR1 provenance."""
        _check_u32(agent_id, 'agent_id')
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_fact_history_json(
            self._ptr, agent_id, fact_key.encode("utf-8"), _BYREF(out_ptr), _BYREF(out_len)
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_fact_history_json failed: {rc}")
        try:
            raw = ctypes.string_at(out_ptr, out_len.value)
        finally:
            self._fn_free_buf(out_ptr, out_len.value)
        return json.loads(raw.decode("utf-8"))

    def put_memories_cognitive_batch(
        self,
        agent_id: int,
        texts: Sequence[str],
        embeddings: Any = None,
        *,
        embedding_dim: Optional[int] = None,
        entities_list: Optional[Sequence[Optional[Sequence[str]]]] = None,
        decay_lambda: float | Sequence[float] = 1e-5,
        importance: float | Sequence[float] = 1.0,
        ts_secs: Optional[float | Sequence[float]] = None,
        fact_keys: Optional[Sequence[Optional[str]]] = None,
    ) -> List[Tuple[MemoryId, DurabilityToken]]:
        """Batch-store cognitive memories in a single FFI call.

        Keep input buffers unchanged until the call returns. A failure can leave
        earlier items stored.

        ``embeddings`` may be ``None``, a 2D contiguous float32 array (e.g. NumPy ``ndarray``),
        a flat 1D float32 buffer (``array('f')`` / ``memoryview`` / ``bytes``) with
        ``embedding_dim`` specified, or a sequence of per-memory float vectors.
        """
        _check_u32(agent_id, 'agent_id')
        count = len(texts)
        if count == 0:
            return []

        texts_buf, _text_offs, text_off_ptr = _pack_utf8_sequence(texts, count)
        emb_ptr, dim, _emb_keep = _as_f32_matrix(embeddings, count, embedding_dim)

        if entities_list is not None:
            if len(entities_list) != count:
                raise ValueError(f"entities_list length {len(entities_list)} != {count}")
            ent_strs = [",".join(es) if es else "" for es in entities_list]
            ent_buf, _ent_offs, ent_off_ptr = _pack_utf8_sequence(ent_strs, count)
        else:
            ent_buf, _ent_offs, ent_off_ptr = None, None, None

        if fact_keys is not None:
            if len(fact_keys) != count:
                raise ValueError(f"fact_keys length {len(fact_keys)} != {count}")
            fk_strs = [fk or "" for fk in fact_keys]
            fk_buf, _fk_offs, fk_off_ptr = _pack_utf8_sequence(fk_strs, count)
        else:
            fk_buf, _fk_offs, fk_off_ptr = None, None, None

        if isinstance(decay_lambda, (int, float)):
            lam_ptr, _lam_keep, default_lam = None, None, float(decay_lambda)
        else:
            lam_ptr, _lam_keep = _pack_f64_sequence(decay_lambda, count, "decay_lambda")
            default_lam = 1e-5

        if isinstance(importance, (int, float)):
            imp_ptr, _imp_keep, default_imp = None, None, float(importance)
        else:
            imp_ptr, _imp_keep = _pack_f64_sequence(importance, count, "importance")
            default_imp = 1.0

        if ts_secs is None:
            ts_ptr, _ts_keep, default_ts = None, None, time.time()
        elif isinstance(ts_secs, (int, float)):
            ts_ptr, _ts_keep, default_ts = None, None, float(ts_secs)
        else:
            ts_ptr, _ts_keep = _pack_f64_sequence(ts_secs, count, "ts_secs")
            default_ts = 0.0

        out_ids = (_KoMemoryId * count)()
        out_toks = (_KoDurabilityToken * count)()

        rc = self._fn_put_cog_batch(
            self._ptr,
            agent_id,
            count,
            texts_buf,
            text_off_ptr,
            emb_ptr,
            dim,
            ent_buf,
            ent_off_ptr,
            lam_ptr,
            default_lam,
            imp_ptr,
            default_imp,
            ts_ptr,
            default_ts,
            fk_buf,
            fk_off_ptr,
            _ADDRESSOF(out_ids),
            _ADDRESSOF(out_toks),
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_memories_cognitive_batch failed: {rc}")

        unpack_id = _MEM_ID_UNPACK_FROM
        unpack_tok = _DUR_TOK_UNPACK_FROM
        mem_cls = MemoryId
        tok_cls = DurabilityToken
        id_step = _MEM_ID_SIZE
        tok_step = _DUR_TOK_SIZE
        res: List[Tuple[MemoryId, DurabilityToken]] = []
        append = res.append
        id_off = 0
        tok_off = 0
        for _ in range(count):
            lo, hi = unpack_id(out_ids, id_off)
            lane, lsn = unpack_tok(out_toks, tok_off)
            append((mem_cls(lo, hi), tok_cls(lane, lsn)))
            id_off += id_step
            tok_off += tok_step
        return res

    def search_cognitive(
        self,
        agent_id: int,
        query_text: str,
        query_embedding: Any = None,
        now_t: Optional[float] = None,
        k: int = 10,
        abstention_threshold: float = 0.0,
        *,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        valid_between: Optional[Tuple[Optional[float], Optional[float]]] = None,
        weights: Optional[dict] = None,
    ) -> list[dict]:
        """Hybrid cognitive search. ``as_of_valid``: what was true at that valid time;
        ``as_of_tx``: as known at that transaction time; ``valid_between=(a, b)``: true at any
        point in [a, b]; ``weights``: override fusion weights (semantic/lexical/graph/temporal).

        ``query_embedding`` accepts ``None``, ``array('f')``, ``memoryview``, raw float32
        ``bytes``/``bytearray``, float32 NumPy ``ndarray`` (zero-copy when writable and C-contiguous), or
        Python ``list[float]``.
        """
        _check_u32(agent_id, 'agent_id')
        if k <= 0:
            return []
        ts = time.time() if now_t is None else now_t
        q_b = query_text.encode("utf-8") if query_text else b""
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(query_embedding)
        s = _get_scratch()
        hit_buf, hit_ptr, hit_cap = s.ensure_hit_buf(k)
        if as_of_valid is None and as_of_tx is None and valid_between is None and not weights:
            rc = self._fn_search_cog_into(
                self._ptr,
                agent_id,
                q_b,
                len(q_b),
                emb_ptr,
                emb_len,
                ts,
                k,
                abstention_threshold,
                hit_ptr,
                hit_cap,
                s.out_len_ref,
            )
        else:
            w = weights or {}
            nan = math.nan
            lo, hi = valid_between if valid_between is not None else (None, None)
            rc = self._fn_search_cog_tt_into(
                self._ptr,
                agent_id,
                q_b,
                len(q_b),
                emb_ptr,
                emb_len,
                ts,
                k,
                abstention_threshold,
                w.get("semantic", -1.0),
                w.get("lexical", -1.0),
                w.get("graph", -1.0),
                w.get("temporal", -1.0),
                nan if as_of_valid is None else as_of_valid,
                nan if as_of_tx is None else as_of_tx,
                nan if lo is None else lo,
                nan if hi is None else hi,
                hit_ptr,
                hit_cap,
                s.out_len_ref,
            )
        if rc != 0:
            raise KibanOmegaError(f"ko_search_cognitive failed: {rc}")
        return _unpack_cognitive_hits_buf(hit_buf, s.out_len.value)

    def search_cognitive_changes(
        self,
        agent_id: int,
        query_text: str,
        query_embedding: Any = None,
        now_t: Optional[float] = None,
        k: int = 10,
        *,
        between: Optional[Tuple[Optional[float], Optional[float]]] = None,
    ) -> list[dict]:
        """What changed about the things the query is about, the best match first.

        A change is two versions of a fact (memories with the same ``fact_key``) that follow each
        other in valid time and differ in their text. ``between=(a, b)`` keeps those in that time;
        ``None`` leaves an end open. Each result has the ids ``before`` and ``after``,
        ``changed_at``, ``score``, and ``drift``: how far the embedding moved, near 0 for the same
        fact in other words, or ``None`` without embeddings.
        """
        _check_u32(agent_id, 'agent_id')
        if k <= 0:
            return []
        q_b = query_text.encode("utf-8") if query_text else b""
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(query_embedding)
        lo, hi = between if between is not None else (None, None)
        buf = (_KoCognitiveChange * k)()
        n = ctypes.c_size_t()
        rc = self._lib.ko_search_cognitive_changes_into(
            self._ptr,
            agent_id,
            q_b,
            len(q_b),
            emb_ptr,
            emb_len,
            time.time() if now_t is None else now_t,
            k,
            math.nan if lo is None else lo,
            math.nan if hi is None else hi,
            buf,
            k,
            ctypes.byref(n),
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_search_cognitive_changes failed: {rc}")
        return [
            {
                "before": MemoryId(c.before.lo, c.before.hi),
                "after": MemoryId(c.after.lo, c.after.hi),
                "changed_at": c.changed_at,
                "drift": None if math.isnan(c.drift) else c.drift,
                "score": c.score,
            }
            for c in buf[: n.value]
        ]

    @staticmethod
    def _extract_cognitive_hits(
        out_ptr: "ctypes._Pointer[_KoCognitiveHit]", count: int
    ) -> list[dict]:
        if count == 0:
            return []
        raw = ctypes.string_at(out_ptr, count * _COG_HIT_SIZE)
        return _unpack_cognitive_hits_buf(raw, count)

    def record_cognitive_feedback(
        self,
        agent_id: int,
        receipt_id: int,
        query_embedding: Any,
        cited_ids: Sequence[MemoryId],
        ignored_ids: Sequence[MemoryId],
    ) -> bool:
        """Record a gated kernel online feedback receipt from cited vs. ignored memories.

        Returns ``True`` if recorded, ``False`` if skipped (e.g. duplicate receipt or empty).
        """
        _check_u32(agent_id, 'agent_id')
        q_ptr, q_len, _q_keep = _as_f32_buf(query_embedding)
        cited_ptr, cited_len, _c_keep = _pack_memory_ids(cited_ids)
        ignored_ptr, ignored_len, _i_keep = _pack_memory_ids(ignored_ids)
        rc = self._lib.ko_record_cognitive_feedback(
            self._ptr,
            agent_id,
            receipt_id,
            q_ptr,
            q_len,
            cited_ptr,
            cited_len,
            ignored_ptr,
            ignored_len,
        )
        if rc < 0:
            raise KibanOmegaError(f"ko_record_cognitive_feedback failed: {rc}")
        return rc == 1

    def set_cognitive_static_offset(
        self,
        agent_id: int,
        offset: Any,
    ) -> None:
        """Set (or clear when empty/None) the static model-keyed query offset for ``agent_id``."""
        _check_u32(agent_id, 'agent_id')
        off_ptr, off_len, _off_keep = _as_f32_buf(offset)
        rc = self._lib.ko_set_cognitive_static_offset(
            self._ptr,
            agent_id,
            off_ptr,
            off_len,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_set_cognitive_static_offset failed: {rc}")

    def put_memory_cognitive_with_context(
        self,
        agent_id: int,
        text: str,
        embedding: Any = None,
        entities: Optional[Sequence[str]] = None,
        decay_lambda: float = 1e-5,
        importance: float = 1.0,
        ts_secs: Optional[float] = None,
        fact_key: Optional[str] = None,
        channel: str = "",
        kind: str = "",
        is_external: bool = False,
        typed_entities: Optional[dict[str, list[str]]] = None,
        speakers: Optional[Sequence[str]] = None,
    ) -> Tuple[MemoryId, DurabilityToken]:
        """Store a cognitive memory with session-burst, external-boundary, typed-entity,
        and speaker context metadata."""
        _check_u32(agent_id, 'agent_id')
        ts = time.time() if ts_secs is None else ts_secs
        text_b = text.encode("utf-8")
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(embedding)
        ent_csv = ",".join(entities).encode("utf-8") if entities else None
        fk_b = fact_key.encode("utf-8") if fact_key else None
        chan_b = channel.encode("utf-8") if channel else None
        kind_b = kind.encode("utf-8") if kind else None
        typed_b = (
            "\n".join(f"{k}={','.join(vs)}" for k, vs in typed_entities.items() if k).encode(
                "utf-8"
            )
            if typed_entities
            else None
        )
        speakers_b = ",".join(speakers).encode("utf-8") if speakers else None
        s = _get_scratch()
        rc = self._lib.ko_put_memory_cognitive_with_context(
            self._ptr,
            agent_id,
            text_b,
            len(text_b),
            emb_ptr,
            emb_len,
            ent_csv,
            decay_lambda,
            importance,
            ts,
            fk_b,
            chan_b,
            kind_b,
            1 if is_external else 0,
            typed_b,
            speakers_b,
            s.out_id_ref,
            s.out_tok_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_memory_cognitive_with_context failed: {rc}")
        return MemoryId(s.out_id.lo, s.out_id.hi), DurabilityToken(s.out_tok.lane_id, s.out_tok.lsn)

    def search_cognitive_sessions(
        self,
        agent_id: int,
        query_text: str,
        query_embedding: Any = None,
        now_t: Optional[float] = None,
        k: int = 10,
        abstention_threshold: float = 0.0,
        prefix_k: int = 8,
        pool_size: int = 100,
        target_entity_type: Optional[str] = None,
        allow_external: bool = False,
        gap_secs: float = 86400.0,
    ) -> list[dict]:
        """Session-aware hybrid cognitive search combining chunk-level hybrid retrieval,
        timestamp-gap session bursts, external-boundary partitioning, and typed budgeted
        maximum-coverage prefix selection."""
        _check_u32(agent_id, 'agent_id')
        ts = time.time() if now_t is None else now_t
        q_b = query_text.encode("utf-8") if query_text else b""
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(query_embedding)
        target_b = target_entity_type.encode("utf-8") if target_entity_type else None
        out_ptr = ctypes.POINTER(_KoCognitiveHit)()
        s = _get_scratch()
        rc = self._lib.ko_search_cognitive_sessions(
            self._ptr,
            agent_id,
            q_b,
            len(q_b),
            emb_ptr,
            emb_len,
            ts,
            k,
            abstention_threshold,
            prefix_k,
            pool_size,
            target_b,
            1 if allow_external else 0,
            gap_secs,
            _BYREF(out_ptr),
            s.out_len_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_search_cognitive_sessions failed: {rc}")
        count = s.out_len.value
        try:
            return self._extract_cognitive_hits(out_ptr, count)
        finally:
            self._lib.ko_free_cognitive_hits(out_ptr, count)

    def set_cognitive_constraint_schema(
        self,
        agent_id: int,
        predicates: Optional[list[dict]] = None,
        role_directory: Optional[dict[str, str]] = None,
        excluded_role_kinds: Optional[list[str]] = None,
        use_default_stopwords: bool = True,
    ) -> None:
        """Configure the workspace constraint schema for Stage-2 (``OOD-B``) abstention.

        Each predicate dict should have keys ``name`` (str), ``query_triggers`` (list[str]),
        and ``required_session_groups`` (list[list[str]]).
        """
        _check_u32(agent_id, 'agent_id')
        pred_lines = []
        for p in predicates or []:
            name = p["name"]
            triggers = ",".join(p.get("query_triggers", []))
            groups = ";".join(",".join(g) for g in p.get("required_session_groups", []))
            pred_lines.append(f"{name}|{triggers}|{groups}")
        pred_b = "\n".join(pred_lines).encode("utf-8") if pred_lines else None
        roles_b = (
            "\n".join(f"{u}={r}" for u, r in role_directory.items()).encode("utf-8")
            if role_directory
            else None
        )
        excl_b = ",".join(excluded_role_kinds).encode("utf-8") if excluded_role_kinds else None
        rc = self._lib.ko_set_cognitive_constraint_schema(
            self._ptr,
            agent_id,
            pred_b,
            roles_b,
            excl_b,
            1 if use_default_stopwords else 0,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_set_cognitive_constraint_schema failed: {rc}")

    def search_cognitive_with_abstention(
        self,
        agent_id: int,
        query_text: str,
        query_embedding: Any = None,
        now_t: Optional[float] = None,
        k: int = 10,
        cosine_threshold: float = 0.5,
        abstention_threshold: float = 0.0,
    ) -> dict:
        """Two-stage calibrated abstention cognitive search (``OOD-A`` cosine threshold +
        ``OOD-B`` typed anchor-then-verify constraint verification).

        Returns a dict with keys ``decision`` (``"answer"`` | ``"low_semantic_similarity"`` |
        ``"unsatisfied_constraint"``), ``decision_code`` (0/1/2), ``should_abstain`` (bool),
        ``max_cosine`` (float), and ``hits`` (list[dict]).
        """
        _check_u32(agent_id, 'agent_id')
        ts = time.time() if now_t is None else now_t
        q_b = query_text.encode("utf-8") if query_text else b""
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(query_embedding)
        out_ptr = ctypes.POINTER(_KoCognitiveHit)()
        s = _get_scratch()
        rc = self._lib.ko_search_cognitive_with_abstention(
            self._ptr,
            agent_id,
            q_b,
            len(q_b),
            emb_ptr,
            emb_len,
            ts,
            k,
            abstention_threshold,
            cosine_threshold,
            s.out_int_ref,
            s.out_float_ref,
            _BYREF(out_ptr),
            s.out_len_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_search_cognitive_with_abstention failed: {rc}")
        code = int(s.out_int.value)
        max_cos = float(s.out_float.value)
        count = s.out_len.value
        decision_map = {
            0: "answer",
            1: "low_semantic_similarity",
            2: "unsatisfied_constraint",
        }
        try:
            hits = self._extract_cognitive_hits(out_ptr, count)
        finally:
            self._lib.ko_free_cognitive_hits(out_ptr, count)
        return {
            "decision": decision_map.get(code, "unknown"),
            "decision_code": code,
            "should_abstain": code != 0,
            "max_cosine": max_cos,
            "hits": hits,
        }

    def put_memory_cognitive_hyperbolic(
        self,
        agent_id: int,
        text: str,
        tangent_embedding: Any,
        abstraction_radius: Optional[float] = None,
        entities: Optional[Sequence[str]] = None,
        decay_lambda: float = 1e-5,
        importance: float = 1.0,
        ts_secs: Optional[float] = None,
        fact_key: Optional[str] = None,
    ) -> Tuple[MemoryId, DurabilityToken]:
        """Store a cognitive memory through the WAL and index it in the opt-in
        Lorentz-Hyperbolic hierarchy index.

        ``abstraction_radius`` (default: the length of the vector) is how deep in the
        hierarchy the memory is. Radii up to 16 are kept apart, larger ones count as
        16. It is stored with the memory and still there after a reopen.
        """
        _check_u32(agent_id, 'agent_id')
        ts = time.time() if ts_secs is None else ts_secs
        text_b = text.encode("utf-8")
        emb_ptr, emb_len, _emb_keep = _as_f32_buf(tangent_embedding)
        ent_csv = ",".join(entities).encode("utf-8") if entities else None
        fk_b = fact_key.encode("utf-8") if fact_key else None
        radius_val = -1.0 if abstraction_radius is None else float(abstraction_radius)
        s = _get_scratch()
        rc = self._lib.ko_put_memory_cognitive_hyperbolic(
            self._ptr,
            agent_id,
            text_b,
            len(text_b),
            emb_ptr,
            emb_len,
            radius_val,
            ent_csv,
            decay_lambda,
            importance,
            ts,
            fk_b,
            s.out_id_ref,
            s.out_tok_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_memory_cognitive_hyperbolic failed: {rc}")
        return MemoryId(s.out_id.lo, s.out_id.hi), DurabilityToken(s.out_tok.lane_id, s.out_tok.lsn)

    def search_cognitive_hyperbolic(
        self,
        agent_id: int,
        query_tangent: Any,
        query_radius: Optional[float] = None,
        min_radius: Optional[float] = None,
        max_radius: Optional[float] = None,
        k: int = 10,
        rerank_candidates: int = 64,
    ) -> list[dict]:
        """Search the agent's opt-in Lorentz-Hyperbolic hierarchy index.

        Supports both full geodesic nearest-neighbor recall and abstraction-band
        radius zooming via ``min_radius`` / ``max_radius``. At least 128 and ``4 * k``
        candidates are compared closely, whatever ``rerank_candidates`` says.
        """
        _check_u32(agent_id, 'agent_id')
        q_ptr, q_len, _q_keep = _as_f32_buf(query_tangent)
        out_ptr = ctypes.POINTER(_KoHyperbolicHit)()
        s = _get_scratch()
        rc = self._lib.ko_search_cognitive_hyperbolic(
            self._ptr,
            agent_id,
            q_ptr,
            q_len,
            -1.0 if query_radius is None else float(query_radius),
            -1.0 if min_radius is None else float(min_radius),
            -1.0 if max_radius is None else float(max_radius),
            k,
            rerank_candidates,
            _BYREF(out_ptr),
            s.out_len_ref,
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_search_cognitive_hyperbolic failed: {rc}")
        count = s.out_len.value
        try:
            if count == 0:
                return []
            raw = ctypes.string_at(out_ptr, count * _HYP_HIT_SIZE)
            unpack = _HYP_UNPACK_FROM
            step = _HYP_HIT_SIZE
            mem_cls = MemoryId
            out: list[dict] = []
            append = out.append
            off = 0
            for _ in range(count):
                lo, hi, dist, score, radius = unpack(raw, off)
                append(
                    {
                        "memory_id": mem_cls(lo, hi),
                        "distance": dist,
                        "score": score,
                        "radius": radius,
                    }
                )
                off += step
            return out
        finally:
            self._lib.ko_free_hyperbolic_hits(out_ptr, count)


class MemoryBranch:
    """Context-managed O(1) CoW cognitive branch (`with db.fork(agent_id, 'exp') as b:`).

    Any unmerged exit — including an exception during an agent/RL rollout — automatically
    discards the branch with zero contamination of ``main``.
    """

    def __init__(self, db: KibanOmega, branch_id: int) -> None:
        self._db = db
        self.branch_id = branch_id
        self._closed = False

    def __enter__(self) -> "MemoryBranch":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._closed:
            self.discard()

    def remember(self, text: str, **kwargs: Any) -> Tuple[MemoryId, str]:
        return self._db.put_memory_on_branch(self.branch_id, text, **kwargs)

    def search(self, query_text: str, **kwargs: Any) -> list[dict]:
        return self._db.search_memory_branch(self.branch_id, query_text, **kwargs)

    def diff(self) -> dict:
        return self._db.diff_memory_branch(self.branch_id)

    def merge(self) -> dict:
        out = self._db.merge_memory_branch(self.branch_id)
        self._closed = True
        return out

    def discard(self) -> None:
        if not self._closed:
            self._db.discard_memory_branch(self.branch_id)
            self._closed = True


__all__ = [
    "CausalTokenVec",
    "DurabilityToken",
    "KibanOmega",
    "KibanOmegaError",
    "MemoryBranch",
    "MemoryId",
    "TopEntry",
]

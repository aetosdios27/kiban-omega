"""Pure-Python ctypes bindings for Kiban-Omega (`libkiban_omega_ffi`)."""

from __future__ import annotations

import ctypes
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class DurabilityToken:
    lane_id: int
    lsn: int


class CausalTokenVec:
    """Multi-lane causal dependency vector (join = elementwise max)."""

    def __init__(self, num_lanes: int = 16) -> None:
        self.lsns = [0] * num_lanes

    def record(self, token: DurabilityToken) -> None:
        if token.lane_id < len(self.lsns) and token.lsn > self.lsns[token.lane_id]:
            self.lsns[token.lane_id] = token.lsn

    def join(self, other: "CausalTokenVec") -> "CausalTokenVec":
        out = CausalTokenVec(max(len(self.lsns), len(other.lsns)))
        for i in range(len(out.lsns)):
            a = self.lsns[i] if i < len(self.lsns) else 0
            b = other.lsns[i] if i < len(other.lsns) else 0
            out.lsns[i] = max(a, b)
        return out


@dataclass(frozen=True)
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


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    candidates: List[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("KIBAN_OMEGA_LIB")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend(
        [
            repo_root / "target" / "release" / "libkiban_omega_ffi.so",
            repo_root / "target" / "debug" / "libkiban_omega_ffi.so",
        ]
    )
    for c in candidates:
        if c.exists():
            lib = ctypes.CDLL(str(c))
            _bind_signatures(lib)
            return lib
    raise FileNotFoundError(
        "libkiban_omega_ffi.so not found; run `cargo build --release -p kiban-omega-ffi`"
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.ko_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ko_open.restype = ctypes.c_int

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

    lib.ko_recent_for_agent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(_KoTopEntry)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_recent_for_agent.restype = ctypes.c_int

    lib.ko_free_entries.argtypes = [ctypes.POINTER(_KoTopEntry), ctypes.c_size_t]
    lib.ko_free_entries.restype = None

    lib.ko_output_gate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.ko_output_gate.restype = ctypes.c_int

    lib.ko_sync_all.argtypes = [ctypes.c_void_p]
    lib.ko_sync_all.restype = ctypes.c_int

    lib.ko_compact.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.ko_compact.restype = ctypes.c_int

    lib.ko_on_llm_wait_hint.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.ko_on_llm_wait_hint.restype = ctypes.c_int

    lib.ko_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KoStats)]
    lib.ko_stats.restype = ctypes.c_int

    lib.ko_put_memory_cognitive.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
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

    lib.ko_search_cognitive.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.POINTER(ctypes.POINTER(_KoCognitiveHit)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ko_search_cognitive.restype = ctypes.c_int

    lib.ko_put_memory_bitemporal.argtypes = list(lib.ko_put_memory_cognitive.argtypes[:11]) + [
        ctypes.c_double,  # valid_from
        ctypes.c_double,  # valid_to
        ctypes.c_double,  # tx_time
        ctypes.POINTER(_KoMemoryId),
        ctypes.POINTER(_KoDurabilityToken),
    ]
    lib.ko_put_memory_bitemporal.restype = ctypes.c_int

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

    lib.ko_free_cognitive_hits.argtypes = [ctypes.POINTER(_KoCognitiveHit), ctypes.c_size_t]
    lib.ko_free_cognitive_hits.restype = None


class KibanOmega:
    """Embedded Kiban-Omega storage engine handle."""

    def __init__(
        self,
        path: str | Path,
        num_lanes: int = 4,
        enable_parity: bool = True,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        self._ptr = ctypes.c_void_p()
        rc = self._lib.ko_open(
            str(path).encode("utf-8"),
            ctypes.c_uint32(num_lanes),
            ctypes.c_int(1 if enable_parity else 0),
            ctypes.byref(self._ptr),
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_open failed with status {rc}")

    def close(self) -> None:
        if getattr(self, "_ptr", None) and self._ptr.value:
            self._lib.ko_close(self._ptr)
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
        ts = time.time() if ts_secs is None else ts_secs
        out_id = _KoMemoryId()
        out_tok = _KoDurabilityToken()
        rc = self._lib.ko_put_new(
            self._ptr,
            ctypes.c_uint32(agent_id),
            ctypes.c_double(importance),
            ctypes.c_double(ts),
            value,
            len(value),
            ctypes.byref(out_id),
            ctypes.byref(out_tok),
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_new failed: {rc}")
        return MemoryId(out_id.lo, out_id.hi), DurabilityToken(out_tok.lane_id, out_tok.lsn)

    def put_key(self, key: bytes, value: bytes, lane_id: int = 0) -> DurabilityToken:
        out_tok = _KoDurabilityToken()
        rc = self._lib.ko_put_key(
            self._ptr,
            ctypes.c_uint16(lane_id),
            key,
            len(key),
            value,
            len(value),
            ctypes.byref(out_tok),
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_key failed: {rc}")
        return DurabilityToken(out_tok.lane_id, out_tok.lsn)

    def get_id(self, mem_id: MemoryId) -> Optional[bytes]:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_get_id(
            self._ptr,
            _KoMemoryId(mem_id.lo, mem_id.hi),
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
        )
        if rc == 1:
            return None
        if rc != 0:
            raise KibanOmegaError(f"ko_get_id failed: {rc}")
        try:
            return ctypes.string_at(out_ptr, out_len.value)
        finally:
            self._lib.ko_free_buf(out_ptr, out_len.value)

    def get_key(self, key: bytes) -> Optional[bytes]:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_get_key(
            self._ptr, key, len(key), ctypes.byref(out_ptr), ctypes.byref(out_len)
        )
        if rc == 1:
            return None
        if rc != 0:
            raise KibanOmegaError(f"ko_get_key failed: {rc}")
        try:
            return ctypes.string_at(out_ptr, out_len.value)
        finally:
            self._lib.ko_free_buf(out_ptr, out_len.value)

    def top_important(self, agent_id: int, k: int = 10) -> List[TopEntry]:
        out_ptr = ctypes.POINTER(_KoTopEntry)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_top_important(
            self._ptr, ctypes.c_uint32(agent_id), k, ctypes.byref(out_ptr), ctypes.byref(out_len)
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_top_important failed: {rc}")
        try:
            return [
                TopEntry(out_ptr[i].rank_or_score, out_ptr[i].stamp, out_ptr[i].locator)
                for i in range(out_len.value)
            ]
        finally:
            self._lib.ko_free_entries(out_ptr, out_len.value)

    def recent_for_agent(self, agent_id: int, k: int = 10) -> List[TopEntry]:
        out_ptr = ctypes.POINTER(_KoTopEntry)()
        out_len = ctypes.c_size_t()
        rc = self._lib.ko_recent_for_agent(
            self._ptr, ctypes.c_uint32(agent_id), k, ctypes.byref(out_ptr), ctypes.byref(out_len)
        )
        if rc != 0:
            raise KibanOmegaError(f"ko_recent_for_agent failed: {rc}")
        try:
            return [
                TopEntry(out_ptr[i].rank_or_score, out_ptr[i].stamp, out_ptr[i].locator)
                for i in range(out_len.value)
            ]
        finally:
            self._lib.ko_free_entries(out_ptr, out_len.value)

    def output_gate(self, causal: CausalTokenVec) -> bool:
        arr = (ctypes.c_uint64 * len(causal.lsns))(*causal.lsns)
        was_dur = ctypes.c_int()
        rc = self._lib.ko_output_gate(self._ptr, arr, len(causal.lsns), ctypes.byref(was_dur))
        if rc != 0:
            raise KibanOmegaError(f"ko_output_gate failed: {rc}")
        return bool(was_dur.value)

    def sync_all(self) -> None:
        rc = self._lib.ko_sync_all(self._ptr)
        if rc != 0:
            raise KibanOmegaError(f"ko_sync_all failed: {rc}")

    def compact(self) -> bool:
        proof_ok = ctypes.c_int()
        rc = self._lib.ko_compact(self._ptr, ctypes.byref(proof_ok))
        if rc != 0:
            raise KibanOmegaError(f"ko_compact failed: {rc}")
        return bool(proof_ok.value)

    def on_llm_wait_hint(self, agent_id: int) -> None:
        self._lib.ko_on_llm_wait_hint(self._ptr, ctypes.c_uint32(agent_id))

    def stats(self) -> dict:
        st = _KoStats()
        rc = self._lib.ko_stats(self._ptr, ctypes.byref(st))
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
        embedding: Optional[list[float]] = None,
        entities: Optional[list[str]] = None,
        decay_lambda: float = 1e-5,
        importance: float = 1.0,
        ts_secs: Optional[float] = None,
        fact_key: Optional[str] = None,
        valid_from: Optional[float] = None,
        valid_to: Optional[float] = None,
        tx_time: Optional[float] = None,
    ) -> Tuple[MemoryId, DurabilityToken]:
        """Store a cognitive memory. Bitemporal: ``valid_from``/``valid_to`` bound when the fact is
        true in the world (default ``[ts_secs, +inf)``); ``tx_time`` is when it was learned
        (default ``ts_secs``). Writes sharing a ``fact_key`` form a version chain."""
        ts = time.time() if ts_secs is None else ts_secs
        text_b = text.encode("utf-8")
        emb_list = embedding or []
        emb_arr = (ctypes.c_float * len(emb_list))(*emb_list) if emb_list else None
        ent_csv = ",".join(entities).encode("utf-8") if entities else None
        fk_b = fact_key.encode("utf-8") if fact_key else None
        out_id = _KoMemoryId()
        out_tok = _KoDurabilityToken()
        common = (
            self._ptr,
            ctypes.c_uint32(agent_id),
            text_b,
            len(text_b),
            emb_arr,
            len(emb_list),
            ent_csv,
            ctypes.c_double(decay_lambda),
            ctypes.c_double(importance),
            ctypes.c_double(ts),
            fk_b,
        )
        if valid_from is None and valid_to is None and tx_time is None:
            rc = self._lib.ko_put_memory_cognitive(*common, ctypes.byref(out_id), ctypes.byref(out_tok))
        else:
            rc = self._lib.ko_put_memory_bitemporal(
                *common,
                ctypes.c_double(ts if valid_from is None else valid_from),
                ctypes.c_double(math.inf if valid_to is None else valid_to),
                ctypes.c_double(ts if tx_time is None else tx_time),
                ctypes.byref(out_id),
                ctypes.byref(out_tok),
            )
        if rc != 0:
            raise KibanOmegaError(f"ko_put_memory_cognitive failed: {rc}")
        return MemoryId(out_id.lo, out_id.hi), DurabilityToken(out_tok.lane_id, out_tok.lsn)

    def search_cognitive(
        self,
        agent_id: int,
        query_text: str,
        query_embedding: Optional[list[float]] = None,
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
        point in [a, b]; ``weights``: override fusion weights (semantic/lexical/graph/temporal)."""
        ts = time.time() if now_t is None else now_t
        q_b = query_text.encode("utf-8")
        emb_list = query_embedding or []
        emb_arr = (ctypes.c_float * len(emb_list))(*emb_list) if emb_list else None
        out_ptr = ctypes.POINTER(_KoCognitiveHit)()
        out_len = ctypes.c_size_t()
        common = (
            self._ptr,
            ctypes.c_uint32(agent_id),
            q_b,
            len(q_b),
            emb_arr,
            len(emb_list),
            ctypes.c_double(ts),
            k,
            ctypes.c_float(abstention_threshold),
        )
        if as_of_valid is None and as_of_tx is None and valid_between is None and not weights:
            rc = self._lib.ko_search_cognitive(*common, ctypes.byref(out_ptr), ctypes.byref(out_len))
        else:
            w = weights or {}
            nan = math.nan
            lo, hi = valid_between if valid_between is not None else (None, None)
            rc = self._lib.ko_search_cognitive_tt(
                *common,
                ctypes.c_float(w.get("semantic", -1.0)),
                ctypes.c_float(w.get("lexical", -1.0)),
                ctypes.c_float(w.get("graph", -1.0)),
                ctypes.c_float(w.get("temporal", -1.0)),
                ctypes.c_double(nan if as_of_valid is None else as_of_valid),
                ctypes.c_double(nan if as_of_tx is None else as_of_tx),
                ctypes.c_double(nan if lo is None else lo),
                ctypes.c_double(nan if hi is None else hi),
                ctypes.byref(out_ptr),
                ctypes.byref(out_len),
            )
        if rc != 0:
            raise KibanOmegaError(f"ko_search_cognitive failed: {rc}")
        try:
            return [
                {
                    "memory_id": MemoryId(out_ptr[i].memory_id.lo, out_ptr[i].memory_id.hi),
                    "score": out_ptr[i].score,
                    "semantic_score": out_ptr[i].semantic_score,
                    "lexical_score": out_ptr[i].lexical_score,
                    "graph_score": out_ptr[i].graph_score,
                    "temporal_score": out_ptr[i].temporal_score,
                    "superseded": bool(out_ptr[i].superseded),
                }
                for i in range(out_len.value)
            ]
        finally:
            self._lib.ko_free_cognitive_hits(out_ptr, out_len.value)


__all__ = [
    "CausalTokenVec",
    "DurabilityToken",
    "KibanOmega",
    "KibanOmegaError",
    "MemoryId",
    "TopEntry",
]

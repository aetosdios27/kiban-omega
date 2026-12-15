//! C ABI FFI wrapper for `kiban-omega` with panic isolation (`catch_unwind`)
//! across every boundary and explicit caller-owned buffer cleanup.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::slice;

use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::wal::{CausalTokenVec, FileBackend, MAX_CAUSAL_LANES};

/// Opaque database handle exposed over the C ABI.
pub struct KoDb {
    inner: KibanOmega<FileBackend>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KoStatus {
    Ok = 0,
    NotFound = 1,
    ErrInvalidArg = -1,
    ErrIo = -2,
    ErrCorrupt = -3,
    ErrPanic = -99,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KoMemoryId {
    pub lo: u64,
    pub hi: u64,
}

impl From<MemoryId> for KoMemoryId {
    fn from(id: MemoryId) -> Self {
        Self {
            lo: id.0 as u64,
            hi: (id.0 >> 64) as u64,
        }
    }
}

impl From<KoMemoryId> for MemoryId {
    fn from(id: KoMemoryId) -> Self {
        Self((id.lo as u128) | ((id.hi as u128) << 64))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KoDurabilityToken {
    pub lane_id: u16,
    pub lsn: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KoTopEntry {
    pub rank_or_score: u64,
    pub stamp: u64,
    pub locator: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KoStats {
    pub logical_writes: u64,
    pub logical_bytes: u64,
    pub device_bytes: u64,
    pub exact_dedup_hits: u64,
    pub near_dup_hits: u64,
    pub frames_healed_on_open: u64,
    pub write_amplification: f64,
}

fn guard(f: impl FnOnce() -> KoStatus) -> KoStatus {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(KoStatus::ErrPanic)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_open(
    dir_utf8: *const c_char,
    num_lanes: u32,
    enable_parity: c_int,
    out_db: *mut *mut KoDb,
) -> KoStatus {
    guard(|| {
        if dir_utf8.is_null() || out_db.is_null() || num_lanes == 0 {
            return KoStatus::ErrInvalidArg;
        }
        let Ok(path_str) = unsafe { CStr::from_ptr(dir_utf8) }.to_str() else {
            return KoStatus::ErrInvalidArg;
        };
        let opts = KibanOmegaOptions {
            num_lanes: (num_lanes as usize).min(MAX_CAUSAL_LANES),
            enable_parity: enable_parity != 0,
            ..KibanOmegaOptions::default()
        };
        match KibanOmega::open(Path::new(path_str), opts) {
            Ok(inner) => {
                let boxed = Box::new(KoDb { inner });
                unsafe { *out_db = Box::into_raw(boxed) };
                KoStatus::Ok
            }
            Err(_) => KoStatus::ErrIo,
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_close(db: *mut KoDb) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !db.is_null() {
            let boxed = unsafe { Box::from_raw(db) };
            let _ = boxed.inner.sync_all();
            drop(boxed);
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_new(
    db: *mut KoDb,
    agent_id: u32,
    importance_s0: f64,
    ts_secs: f64,
    val_ptr: *const u8,
    val_len: usize,
    out_id: *mut KoMemoryId,
    out_token: *mut KoDurabilityToken,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_id.is_null() || out_token.is_null() || (val_len > 0 && val_ptr.is_null()) {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let val = if val_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(val_ptr, val_len) }
        };
        match db.inner.put_new(agent_id, importance_s0, ts_secs, val) {
            Ok((id, tok)) => {
                unsafe {
                    *out_id = id.into();
                    *out_token = KoDurabilityToken {
                        lane_id: tok.lane_id,
                        lsn: tok.lsn,
                    };
                }
                KoStatus::Ok
            }
            Err(_) => KoStatus::ErrIo,
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_key(
    db: *mut KoDb,
    lane_id: u16,
    key_ptr: *const u8,
    key_len: usize,
    val_ptr: *const u8,
    val_len: usize,
    out_token: *mut KoDurabilityToken,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || out_token.is_null()
            || (key_len > 0 && key_ptr.is_null())
            || (val_len > 0 && val_ptr.is_null())
        {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let key = if key_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(key_ptr, key_len) }
        };
        let val = if val_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(val_ptr, val_len) }
        };
        match db.inner.put_key(lane_id, key, val) {
            Ok(tok) => {
                unsafe {
                    *out_token = KoDurabilityToken {
                        lane_id: tok.lane_id,
                        lsn: tok.lsn,
                    };
                }
                KoStatus::Ok
            }
            Err(_) => KoStatus::ErrIo,
        }
    })
}

fn export_bytes(bytes: Vec<u8>, out_ptr: *mut *mut u8, out_len: *mut usize) {
    let mut boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    unsafe {
        *out_ptr = ptr;
        *out_len = len;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_get_id(
    db: *mut KoDb,
    id: KoMemoryId,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        match db.inner.get_id(id.into()) {
            Ok(Some(bytes)) => {
                export_bytes(bytes, out_ptr, out_len);
                KoStatus::Ok
            }
            Ok(None) => KoStatus::NotFound,
            Err(_) => KoStatus::ErrCorrupt,
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_get_key(
    db: *mut KoDb,
    key_ptr: *const u8,
    key_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_ptr.is_null() || out_len.is_null() || (key_len > 0 && key_ptr.is_null()) {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let key = if key_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(key_ptr, key_len) }
        };
        match db.inner.get_key(key) {
            Some(bytes) => {
                export_bytes(bytes, out_ptr, out_len);
                KoStatus::Ok
            }
            None => KoStatus::NotFound,
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_free_buf(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && len > 0 {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            let _ = unsafe { Box::from_raw(slice_ptr) };
        }
    }));
}

fn export_entries(entries: Vec<KoTopEntry>, out_entries: *mut *mut KoTopEntry, out_len: *mut usize) {
    let mut boxed = entries.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    unsafe {
        *out_entries = ptr;
        *out_len = len;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_top_important(
    db: *mut KoDb,
    agent_id: u32,
    k: usize,
    out_entries: *mut *mut KoTopEntry,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_entries.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let entries: Vec<KoTopEntry> = db
            .inner
            .top_important(agent_id, k)
            .into_iter()
            .map(|e| KoTopEntry {
                rank_or_score: e.rank.0,
                stamp: e.stamp.as_u64(),
                locator: e.locator.0,
            })
            .collect();
        export_entries(entries, out_entries, out_len);
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_recent_for_agent(
    db: *mut KoDb,
    agent_id: u32,
    k: usize,
    out_entries: *mut *mut KoTopEntry,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_entries.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let entries: Vec<KoTopEntry> = db
            .inner
            .recent_for_agent(agent_id, k)
            .into_iter()
            .map(|e| KoTopEntry {
                rank_or_score: e.score,
                stamp: e.stamp.as_u64(),
                locator: e.locator.0,
            })
            .collect();
        export_entries(entries, out_entries, out_len);
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_free_entries(ptr: *mut KoTopEntry, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && len > 0 {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            let _ = unsafe { Box::from_raw(slice_ptr) };
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_output_gate(
    db: *mut KoDb,
    lane_lsns: *const u64,
    num_lanes: usize,
    out_was_already_durable: *mut c_int,
) -> KoStatus {
    guard(|| {
        if db.is_null() || (num_lanes > 0 && lane_lsns.is_null()) {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let mut causal = CausalTokenVec::empty();
        if num_lanes > 0 {
            let slice = unsafe { slice::from_raw_parts(lane_lsns, num_lanes.min(MAX_CAUSAL_LANES)) };
            for (i, &lsn) in slice.iter().enumerate() {
                causal.lsns[i] = lsn;
            }
        }
        let (_, stats) = db.inner.output_gate(&causal, || ());
        if !out_was_already_durable.is_null() {
            unsafe { *out_was_already_durable = c_int::from(stats.was_already_durable) };
        }
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_sync_all(db: *mut KoDb) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        match db.inner.sync_all() {
            Ok(_) => KoStatus::Ok,
            Err(_) => KoStatus::ErrIo,
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_compact(db: *mut KoDb, out_proof_ok: *mut c_int) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let rep = db.inner.compact();
        if !out_proof_ok.is_null() {
            unsafe {
                *out_proof_ok = c_int::from(rep.lthash_verified && rep.crc_combine_verified);
            }
        }
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_on_llm_wait_hint(db: *mut KoDb, agent_id: u32) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let _ = db.inner.on_llm_wait_hint(agent_id);
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_stats(db: *mut KoDb, out_stats: *mut KoStats) -> KoStatus {
    guard(|| {
        if db.is_null() || out_stats.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let st = db.inner.dedup_stats();
        unsafe {
            *out_stats = KoStats {
                logical_writes: st.logical_writes,
                logical_bytes: st.logical_bytes_written,
                device_bytes: st.device_bytes_written,
                exact_dedup_hits: st.exact_dedup_hits,
                near_dup_hits: st.near_dup_hits,
                frames_healed_on_open: db.inner.frames_healed_on_open() as u64,
                write_amplification: st.write_amplification(),
            };
        }
        KoStatus::Ok
    })
}

/// C-ABI cognitive search hit returned by `ko_search_cognitive`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KoCognitiveHit {
    pub memory_id: KoMemoryId,
    pub score: f32,
    pub semantic_score: f32,
    pub lexical_score: f32,
    pub graph_score: f32,
    pub temporal_score: f32,
    pub superseded: c_int,
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ko_put_memory_cognitive(
    db: *mut KoDb,
    agent_id: u32,
    text_ptr: *const u8,
    text_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    entities_csv: *const c_char,
    lambda: f64,
    s0: f64,
    t0: f64,
    fact_key: *const c_char,
    out_id: *mut KoMemoryId,
    out_token: *mut KoDurabilityToken,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (text_len > 0 && text_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || out_id.is_null()
            || out_token.is_null()
        {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let text_bytes = if text_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(text_ptr, text_len) }
        };
        let Ok(text) = std::str::from_utf8(text_bytes) else {
            return KoStatus::ErrInvalidArg;
        };
        let emb = if emb_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(emb_ptr, emb_len) }
        };
        let ents_owned: Vec<String> = if entities_csv.is_null() {
            Vec::new()
        } else {
            match unsafe { CStr::from_ptr(entities_csv) }.to_str() {
                Ok(s) => s
                    .split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect(),
                Err(_) => return KoStatus::ErrInvalidArg,
            }
        };
        let ent_refs: Vec<&str> = ents_owned.iter().map(|s| s.as_str()).collect();
        let fk_opt: Option<&str> = if fact_key.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(fact_key) }.to_str() {
                Ok(s) if !s.is_empty() => Some(s),
                Ok(_) => None,
                Err(_) => return KoStatus::ErrInvalidArg,
            }
        };

        match db
            .inner
            .put_memory_cognitive(agent_id, text, emb, &ent_refs, lambda, s0, t0, fk_opt)
        {
            Ok((id, tok)) => {
                let raw = id.0;
                unsafe {
                    *out_id = KoMemoryId {
                        lo: raw as u64,
                        hi: (raw >> 64) as u64,
                    };
                    *out_token = KoDurabilityToken {
                        lane_id: tok.lane_id,
                        lsn: tok.lsn,
                    };
                }
                KoStatus::Ok
            }
            Err(_) => KoStatus::ErrIo,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ko_search_cognitive(
    db: *mut KoDb,
    agent_id: u32,
    query_ptr: *const u8,
    query_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    now_t: f64,
    k: usize,
    abstention_threshold: f32,
    out_hits: *mut *mut KoCognitiveHit,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || out_hits.is_null()
            || out_len.is_null()
        {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let q_bytes = if query_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(query_ptr, query_len) }
        };
        let Ok(query_text) = std::str::from_utf8(q_bytes) else {
            return KoStatus::ErrInvalidArg;
        };
        let emb = if emb_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(emb_ptr, emb_len) }
        };
        let weights = kiban_omega::cognitive::HybridWeights {
            abstention_threshold,
            ..kiban_omega::cognitive::HybridWeights::default()
        };
        let hits: Vec<KoCognitiveHit> = db
            .inner
            .search_cognitive(agent_id, query_text, emb, now_t, k, weights)
            .into_iter()
            .map(|h| {
                let raw = h.memory_id.0;
                KoCognitiveHit {
                    memory_id: KoMemoryId {
                        lo: raw as u64,
                        hi: (raw >> 64) as u64,
                    },
                    score: h.score,
                    semantic_score: h.semantic_score,
                    lexical_score: h.lexical_score,
                    graph_score: h.graph_score,
                    temporal_score: h.temporal_score,
                    superseded: c_int::from(h.superseded),
                }
            })
            .collect();

        let len = hits.len();
        if len == 0 {
            unsafe {
                *out_hits = std::ptr::null_mut();
                *out_len = 0;
            }
        } else {
            let boxed = hits.into_boxed_slice();
            let ptr = Box::into_raw(boxed) as *mut KoCognitiveHit;
            unsafe {
                *out_hits = ptr;
                *out_len = len;
            }
        }
        KoStatus::Ok
    })
}

/// Bitemporal variant of `ko_put_memory_cognitive` (valid time `[valid_from, valid_to)`, transaction time `tx_time`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ko_put_memory_bitemporal(
    db: *mut KoDb,
    agent_id: u32,
    text_ptr: *const u8,
    text_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    entities_csv: *const c_char,
    lambda: f64,
    s0: f64,
    t0: f64,
    fact_key: *const c_char,
    valid_from: f64,
    valid_to: f64,
    tx_time: f64,
    out_id: *mut KoMemoryId,
    out_token: *mut KoDurabilityToken,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (text_len > 0 && text_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || out_id.is_null()
            || out_token.is_null()
        {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let text_bytes = if text_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(text_ptr, text_len) }
        };
        let Ok(text) = std::str::from_utf8(text_bytes) else {
            return KoStatus::ErrInvalidArg;
        };
        let emb = if emb_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(emb_ptr, emb_len) }
        };
        let ents_owned: Vec<String> = if entities_csv.is_null() {
            Vec::new()
        } else {
            match unsafe { CStr::from_ptr(entities_csv) }.to_str() {
                Ok(s) => s
                    .split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect(),
                Err(_) => return KoStatus::ErrInvalidArg,
            }
        };
        let ent_refs: Vec<&str> = ents_owned.iter().map(|s| s.as_str()).collect();
        let fk_opt: Option<&str> = if fact_key.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(fact_key) }.to_str() {
                Ok(s) if !s.is_empty() => Some(s),
                Ok(_) => None,
                Err(_) => return KoStatus::ErrInvalidArg,
            }
        };

        match db
            .inner
            .put_memory_bitemporal(
                agent_id,
                text,
                emb,
                &ent_refs,
                lambda,
                s0,
                t0,
                fk_opt,
                kiban_omega::cognitive::Bitemporal { valid_from, valid_to, tx_time },
            )
        {
            Ok((id, tok)) => {
                let raw = id.0;
                unsafe {
                    *out_id = KoMemoryId {
                        lo: raw as u64,
                        hi: (raw >> 64) as u64,
                    };
                    *out_token = KoDurabilityToken {
                        lane_id: tok.lane_id,
                        lsn: tok.lsn,
                    };
                }
                KoStatus::Ok
            }
            Err(_) => KoStatus::ErrIo,
        }
    })
}

/// Weighted, bitemporal variant of `ko_search_cognitive`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ko_search_cognitive_tt(
    db: *mut KoDb,
    agent_id: u32,
    query_ptr: *const u8,
    query_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    now_t: f64,
    k: usize,
    abstention_threshold: f32,
    w_semantic: f32,
    w_lexical: f32,
    w_graph: f32,
    w_temporal: f32,
    as_of_valid: f64,
    as_of_tx: f64,
    valid_between_lo: f64,
    valid_between_hi: f64,
    out_hits: *mut *mut KoCognitiveHit,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || out_hits.is_null()
            || out_len.is_null()
        {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let q_bytes = if query_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(query_ptr, query_len) }
        };
        let Ok(query_text) = std::str::from_utf8(q_bytes) else {
            return KoStatus::ErrInvalidArg;
        };
        let emb = if emb_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(emb_ptr, emb_len) }
        };
        // Negative weight = engine default; NaN time = no filter on that axis.
        let d = kiban_omega::cognitive::HybridWeights::default();
        let pick = |w: f32, dflt: f32| if w < 0.0 { dflt } else { w };
        let weights = kiban_omega::cognitive::HybridWeights {
            semantic: pick(w_semantic, d.semantic),
            lexical: pick(w_lexical, d.lexical),
            graph: pick(w_graph, d.graph),
            temporal: pick(w_temporal, d.temporal),
            abstention_threshold,
            ..d
        };
        let opt = |x: f64| if x.is_nan() { None } else { Some(x) };
        let tt = kiban_omega::cognitive::TimeTravel {
            as_of_valid: opt(as_of_valid),
            as_of_tx: opt(as_of_tx),
            valid_between: match (opt(valid_between_lo), opt(valid_between_hi)) {
                (Some(a), Some(b)) => Some((a, b)),
                (Some(a), None) => Some((a, f64::INFINITY)),
                (None, Some(b)) => Some((f64::NEG_INFINITY, b)),
                (None, None) => None,
            },
        };
        let hits: Vec<KoCognitiveHit> = db
            .inner
            .search_cognitive_time_travel(agent_id, query_text, emb, now_t, k, weights, tt)
            .into_iter()
            .map(|h| {
                let raw = h.memory_id.0;
                KoCognitiveHit {
                    memory_id: KoMemoryId {
                        lo: raw as u64,
                        hi: (raw >> 64) as u64,
                    },
                    score: h.score,
                    semantic_score: h.semantic_score,
                    lexical_score: h.lexical_score,
                    graph_score: h.graph_score,
                    temporal_score: h.temporal_score,
                    superseded: c_int::from(h.superseded),
                }
            })
            .collect();

        let len = hits.len();
        if len == 0 {
            unsafe {
                *out_hits = std::ptr::null_mut();
                *out_len = 0;
            }
        } else {
            let boxed = hits.into_boxed_slice();
            let ptr = Box::into_raw(boxed) as *mut KoCognitiveHit;
            unsafe {
                *out_hits = ptr;
                *out_len = len;
            }
        }
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_free_cognitive_hits(ptr: *mut KoCognitiveHit, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && len > 0 {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            let _ = unsafe { Box::from_raw(slice_ptr) };
        }
    }));
}

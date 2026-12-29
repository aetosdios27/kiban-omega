//! C ABI FFI wrapper for `kiban-omega` with panic isolation (`catch_unwind`)
//! across every boundary and explicit caller-owned buffer cleanup.

#![allow(clippy::missing_safety_doc)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::slice;

use kiban_omega::algebra::ValueLocator;
use kiban_omega::crystal::decay::DecayTopKEntry;
use kiban_omega::crystal::views::TopKItem;
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::retrieval::anchor_verify::{
    AbstentionDecision, ConstraintSchema, PredicateRule, Reason,
};
use kiban_omega::retrieval::session_burst::TypedCoverageConfig;
use kiban_omega::branch::{BranchDiffEntry, BranchDiffSide, DiffKind};
use kiban_omega::security::{
    COMMITTED_FIELDS, GuardAction, ProvenanceDraft, SecretGuardMode, SigningKey, TrustTier, UNVERIFIED_FIELDS,
};
use kiban_omega::wal::{CausalTokenVec, Durability, DurabilityToken, FileBackend, MAX_CAUSAL_LANES};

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
    ErrDenied = -4,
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
    let flags = if enable_parity != 0 { KO_OPEN_PARITY } else { 0 };
    unsafe { ko_open_flags(dir_utf8, num_lanes, flags, out_db) }
}

pub const KO_OPEN_PARITY: u32 = 1;
pub const KO_OPEN_LOW_MEMORY: u32 = 2;

pub const KO_SECRET_GUARD_OFF: u32 = 0;
pub const KO_SECRET_GUARD_REDACT: u32 = 1;
pub const KO_SECRET_GUARD_REJECT: u32 = 2;

/// Like [`ko_open_flags`], with explicit pre-WAL secret-guard mode and optional 32-byte signing
/// key for keyed BLAKE3 `KPR1` provenance commitments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_open_secure(
    dir_utf8: *const c_char,
    num_lanes: u32,
    flags: u32,
    secret_guard_mode: u32,
    signer_id_utf8: *const c_char,
    signing_key_32: *const u8,
    out_db: *mut *mut KoDb,
) -> KoStatus {
    guard(|| {
        if flags & !(KO_OPEN_PARITY | KO_OPEN_LOW_MEMORY) != 0 {
            return KoStatus::ErrInvalidArg;
        }
        if dir_utf8.is_null() || out_db.is_null() || num_lanes == 0 {
            return KoStatus::ErrInvalidArg;
        }
        let secret_guard = match secret_guard_mode {
            KO_SECRET_GUARD_OFF => SecretGuardMode::Off,
            KO_SECRET_GUARD_REDACT => SecretGuardMode::Redact,
            KO_SECRET_GUARD_REJECT => SecretGuardMode::Reject,
            _ => return KoStatus::ErrInvalidArg,
        };
        let signing_key = match (signer_id_utf8.is_null(), signing_key_32.is_null()) {
            (true, true) => None,
            (false, false) => {
                let Ok(id) = unsafe { CStr::from_ptr(signer_id_utf8) }.to_str() else {
                    return KoStatus::ErrInvalidArg;
                };
                if id.is_empty() {
                    return KoStatus::ErrInvalidArg;
                }
                let raw = unsafe { slice::from_raw_parts(signing_key_32, 32) };
                let mut key = [0u8; 32];
                key.copy_from_slice(raw);
                Some(SigningKey::new(id, key))
            }
            _ => return KoStatus::ErrInvalidArg,
        };
        let Ok(path_str) = unsafe { CStr::from_ptr(dir_utf8) }.to_str() else {
            return KoStatus::ErrInvalidArg;
        };
        let opts = KibanOmegaOptions {
            num_lanes: (num_lanes as usize).min(MAX_CAUSAL_LANES),
            enable_parity: flags & KO_OPEN_PARITY != 0,
            low_memory: flags & KO_OPEN_LOW_MEMORY != 0,
            secret_guard,
            signing_key,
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

/// Like [`ko_open`], with any of the `KO_OPEN_*` flags. [`KO_OPEN_LOW_MEMORY`] is
/// [`KibanOmegaOptions::low_memory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_open_flags(
    dir_utf8: *const c_char,
    num_lanes: u32,
    flags: u32,
    out_db: *mut *mut KoDb,
) -> KoStatus {
    guard(|| {
        if flags & !(KO_OPEN_PARITY | KO_OPEN_LOW_MEMORY) != 0 {
            return KoStatus::ErrInvalidArg;
        }
        if dir_utf8.is_null() || out_db.is_null() || num_lanes == 0 {
            return KoStatus::ErrInvalidArg;
        }
        let Ok(path_str) = unsafe { CStr::from_ptr(dir_utf8) }.to_str() else {
            return KoStatus::ErrInvalidArg;
        };
        let opts = KibanOmegaOptions {
            num_lanes: (num_lanes as usize).min(MAX_CAUSAL_LANES),
            enable_parity: flags & KO_OPEN_PARITY != 0,
            low_memory: flags & KO_OPEN_LOW_MEMORY != 0,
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
pub unsafe extern "C" fn ko_top_important_into(
    db: *mut KoDb,
    agent_id: u32,
    k: usize,
    out_buf: *mut KoTopEntry,
    cap: usize,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_len.is_null() || (cap > 0 && out_buf.is_null()) {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let limit = k.min(cap);
        if limit == 0 {
            unsafe { *out_len = 0 };
            return KoStatus::Ok;
        }
        let mut stack = [DecayTopKEntry::EMPTY; 10];
        let n = db.inner.top_important_into(agent_id, &mut stack).min(limit);
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, n) };
        for (slot, e) in dst.iter_mut().zip(stack[..n].iter()) {
            *slot = KoTopEntry {
                rank_or_score: e.rank.0,
                stamp: e.stamp.as_u64(),
                locator: e.locator.0,
            };
        }
        unsafe { *out_len = n };
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_recent_for_agent_into(
    db: *mut KoDb,
    agent_id: u32,
    k: usize,
    out_buf: *mut KoTopEntry,
    cap: usize,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_len.is_null() || (cap > 0 && out_buf.is_null()) {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let limit = k.min(cap);
        if limit == 0 {
            unsafe { *out_len = 0 };
            return KoStatus::Ok;
        }
        let mut stack = [TopKItem::EMPTY; 10];
        let n = db.inner.recent_for_agent_into(agent_id, &mut stack).min(limit);
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, n) };
        for (slot, e) in dst.iter_mut().zip(stack[..n].iter()) {
            *slot = KoTopEntry {
                rank_or_score: e.score,
                stamp: e.stamp.as_u64(),
                locator: e.locator.0,
            };
        }
        unsafe { *out_len = n };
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
        if db.is_null() || (num_lanes > 0 && lane_lsns.is_null()) || num_lanes > MAX_CAUSAL_LANES {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let mut causal = CausalTokenVec::empty();
        if num_lanes > 0 {
            let slice = unsafe { slice::from_raw_parts(lane_lsns, num_lanes) };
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

/// [`Durability::Normal`] and [`Durability::Full`].
pub const KO_DURABILITY_NORMAL: c_int = 1;
pub const KO_DURABILITY_FULL: c_int = 2;

/// Waits until the write behind `token`, and every earlier one of its lane, survives what
/// `durability` says: see [`KibanOmega::commit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_commit(db: *mut KoDb, token: KoDurabilityToken, durability: c_int) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let durability = match durability {
            KO_DURABILITY_NORMAL => Durability::Normal,
            KO_DURABILITY_FULL => Durability::Full,
            _ => return KoStatus::ErrInvalidArg,
        };
        let token = DurabilityToken { lane_id: token.lane_id, lsn: token.lsn };
        match unsafe { &*db }.inner.commit(token, durability) {
            Ok(()) => KoStatus::Ok,
            Err(_) => KoStatus::ErrIo,
        }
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
        let Ok(rep) = db.inner.try_compact() else {
            return KoStatus::ErrIo;
        };
        if !out_proof_ok.is_null() {
            unsafe {
                *out_proof_ok = c_int::from(rep.lthash_verified && rep.crc_combine_verified);
            }
        }
        KoStatus::Ok
    })
}

/// Deletes a memory of `agent_id` from reads and search. `NotFound` if the agent has none with
/// this id. Call `ko_purge_deleted` to also take the text off the disk.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_delete_memory(
    db: *mut KoDb,
    agent_id: u32,
    id: KoMemoryId,
    out_token: *mut KoDurabilityToken,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_token.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        match db.inner.delete_memory(agent_id, id.into()) {
            Ok(Some(tok)) => {
                unsafe { *out_token = KoDurabilityToken { lane_id: tok.lane_id, lsn: tok.lsn } };
                KoStatus::Ok
            }
            Ok(None) => KoStatus::NotFound,
            Err(_) => KoStatus::ErrIo,
        }
    })
}

/// Removes the text of all memories deleted so far from the store's files.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_purge_deleted(db: *mut KoDb) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        match unsafe { &*db }.inner.purge_deleted() {
            Ok(_) => KoStatus::Ok,
            Err(_) => KoStatus::ErrIo,
        }
    })
}

/// The id of the memory a `KoTopEntry` points to. `NotFound` if it has been deleted since.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_memory_id_at(
    db: *mut KoDb,
    locator: u64,
    out_id: *mut KoMemoryId,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_id.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        match unsafe { &*db }.inner.memory_id_at(ValueLocator(locator)) {
            Some(id) => {
                unsafe { *out_id = id.into() };
                KoStatus::Ok
            }
            None => KoStatus::NotFound,
        }
    })
}

/// Replaces the embeddings of `n` memories of `agent_id`: `embs` holds `n * dim` numbers. With
/// `dim` 0 it takes them away. Durable on return. Ids the agent has no memory for are skipped;
/// `out_changed` gets the number of the others.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_set_embeddings(
    db: *mut KoDb,
    agent_id: u32,
    ids: *const KoMemoryId,
    n: usize,
    embs: *const f32,
    dim: usize,
    out_changed: *mut usize,
) -> KoStatus {
    guard(|| {
        let len = n.checked_mul(dim);
        let missing = ids.is_null() && n > 0 || embs.is_null() && len != Some(0);
        let (false, false, false, Some(len)) = (db.is_null(), out_changed.is_null(), missing, len) else {
            return KoStatus::ErrInvalidArg;
        };
        let ids = if n == 0 { &[] } else { unsafe { slice::from_raw_parts(ids, n) } };
        let embs = if len == 0 { &[] } else { unsafe { slice::from_raw_parts(embs, len) } };
        let set: Vec<(MemoryId, &[f32])> =
            ids.iter().enumerate().map(|(i, &id)| (id.into(), &embs[i * dim..(i + 1) * dim])).collect();
        match unsafe { &*db }.inner.set_embeddings(agent_id, &set) {
            Ok(changed) => {
                unsafe { *out_changed = changed };
                KoStatus::Ok
            }
            Err(_) => KoStatus::ErrIo,
        }
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KoEmbeddingDim {
    pub memory_id: KoMemoryId,
    pub agent_id: u32,
    /// 0 if the memory has no embedding.
    pub dim: u32,
}

/// Lists every memory that search knows, oldest first for each agent, with the length of the
/// embedding it is searched by. Free with `ko_free_embedding_dims`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_embedding_dims(
    db: *mut KoDb,
    out: *mut *mut KoEmbeddingDim,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let dims: Box<[KoEmbeddingDim]> = unsafe { &*db }
            .inner
            .embedding_dims()
            .into_iter()
            .map(|(agent_id, id, dim)| KoEmbeddingDim { memory_id: id.into(), agent_id, dim: dim as u32 })
            .collect();
        unsafe {
            *out_len = dims.len();
            *out = if dims.is_empty() { std::ptr::null_mut() } else { Box::into_raw(dims).cast() };
        }
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_free_embedding_dims(ptr: *mut KoEmbeddingDim, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && len > 0 {
            drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) });
        }
    }));
}

/// Whether a newer memory with the same fact key has replaced this one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_is_superseded(
    db: *mut KoDb,
    agent_id: u32,
    id: KoMemoryId,
    out: *mut c_int,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let superseded = unsafe { &*db }.inner.is_superseded(agent_id, id.into());
        unsafe { *out = c_int::from(superseded) };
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

fn with_csv_refs<R>(s: &str, f: impl FnOnce(&[&str]) -> R) -> R {
    let mut stack = [""; 16];
    let mut n = 0usize;
    let mut heap: Option<Vec<&str>> = None;
    for part in s.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(ref mut v) = heap {
            v.push(trimmed);
        } else if n < stack.len() {
            stack[n] = trimmed;
            n += 1;
        } else {
            let mut v = Vec::with_capacity(32);
            v.extend_from_slice(&stack);
            v.push(trimmed);
            heap = Some(v);
        }
    }
    match heap {
        Some(ref v) => f(v.as_slice()),
        None => f(&stack[..n]),
    }
}

unsafe fn with_csv_cstr_refs<R>(
    ptr: *const c_char,
    f: impl FnOnce(&[&str]) -> R,
) -> Result<R, KoStatus> {
    if ptr.is_null() {
        return Ok(f(&[]));
    }
    let Ok(s) = unsafe { CStr::from_ptr(ptr) }.to_str() else {
        return Err(KoStatus::ErrInvalidArg);
    };
    Ok(with_csv_refs(s, f))
}

fn write_cognitive_hits_into(
    hits: Vec<kiban_omega::cognitive::CognitiveHit>,
    out_buf: *mut KoCognitiveHit,
    cap: usize,
    out_len: *mut usize,
) {
    let n = hits.len().min(cap);
    if n > 0 {
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, n) };
        for (slot, h) in dst.iter_mut().zip(hits) {
            *slot = KoCognitiveHit {
                memory_id: h.memory_id.into(),
                score: h.score,
                semantic_score: h.semantic_score,
                lexical_score: h.lexical_score,
                graph_score: h.graph_score,
                temporal_score: h.temporal_score,
                superseded: c_int::from(h.superseded),
            };
        }
    }
    unsafe { *out_len = n };
}

#[allow(clippy::too_many_arguments)]
fn parse_hybrid_weights_and_tt(
    abstention_threshold: f32,
    w_semantic: f32,
    w_lexical: f32,
    w_graph: f32,
    w_temporal: f32,
    as_of_valid: f64,
    as_of_tx: f64,
    valid_between_lo: f64,
    valid_between_hi: f64,
) -> (kiban_omega::cognitive::HybridWeights, kiban_omega::cognitive::TimeTravel) {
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
    (weights, tt)
}

unsafe fn parse_packed_utf8<'a>(
    buf: *const u8,
    offsets_ptr: *const usize,
    count: usize,
) -> Result<Vec<&'a str>, KoStatus> {
    let offsets = unsafe { slice::from_raw_parts(offsets_ptr, count + 1) };
    if offsets[0] != 0 {
        return Err(KoStatus::ErrInvalidArg);
    }
    let total = offsets[count];
    if total > 0 && buf.is_null() {
        return Err(KoStatus::ErrInvalidArg);
    }
    let bytes = if total == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(buf, total) }
    };
    let mut out = Vec::with_capacity(count);
    for w in offsets.windows(2) {
        let (start, end) = (w[0], w[1]);
        if start > end || end > total {
            return Err(KoStatus::ErrInvalidArg);
        }
        let Ok(s) = std::str::from_utf8(&bytes[start..end]) else {
            return Err(KoStatus::ErrInvalidArg);
        };
        out.push(s);
    }
    Ok(out)
}

#[unsafe(no_mangle)]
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
        let fk_opt = match unsafe { parse_cstr_opt(fact_key) } {
            Ok(v) => v,
            Err(status) => return status,
        };

        let res = match unsafe {
            with_csv_cstr_refs(entities_csv, |ent_refs| {
                db.inner
                    .put_memory_cognitive(agent_id, text, emb, ent_refs, lambda, s0, t0, fk_opt)
            })
        } {
            Ok(r) => r,
            Err(status) => return status,
        };

        match res {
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

/// Batch variant of `ko_put_memory_cognitive` taking packed UTF-8 byte slices with
/// `(count + 1)` offset arrays and a single contiguous `count * emb_dim` float buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_memories_cognitive_batch(
    db: *mut KoDb,
    agent_id: u32,
    count: usize,
    texts_buf: *const u8,
    text_offsets: *const usize,
    embs_buf: *const f32,
    emb_dim: usize,
    entities_buf: *const u8,
    entity_offsets: *const usize,
    lambdas: *const f64,
    default_lambda: f64,
    importances: *const f64,
    default_importance: f64,
    ts_secs: *const f64,
    default_ts_secs: f64,
    fact_keys_buf: *const u8,
    fact_key_offsets: *const usize,
    out_ids: *mut KoMemoryId,
    out_tokens: *mut KoDurabilityToken,
) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        if count == 0 {
            return KoStatus::Ok;
        }
        let Some(total_embs) = count.checked_mul(emb_dim) else {
            return KoStatus::ErrInvalidArg;
        };
        if text_offsets.is_null()
            || out_ids.is_null()
            || out_tokens.is_null()
            || (total_embs > 0 && embs_buf.is_null())
        {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let texts = match unsafe { parse_packed_utf8(texts_buf, text_offsets, count) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let entities_opt = if entity_offsets.is_null() {
            None
        } else {
            match unsafe { parse_packed_utf8(entities_buf, entity_offsets, count) } {
                Ok(v) => Some(v),
                Err(status) => return status,
            }
        };
        let fact_keys_opt = if fact_key_offsets.is_null() {
            None
        } else {
            match unsafe { parse_packed_utf8(fact_keys_buf, fact_key_offsets, count) } {
                Ok(v) => Some(v),
                Err(status) => return status,
            }
        };
        let embs = if total_embs == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(embs_buf, total_embs) }
        };
        let lambdas_slice = if lambdas.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(lambdas, count) })
        };
        let importances_slice = if importances.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(importances, count) })
        };
        let ts_slice = if ts_secs.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(ts_secs, count) })
        };
        let ids_dst = unsafe { slice::from_raw_parts_mut(out_ids, count) };
        let toks_dst = unsafe { slice::from_raw_parts_mut(out_tokens, count) };

        for i in 0..count {
            let text = texts[i];
            let emb = if emb_dim == 0 {
                &[][..]
            } else {
                &embs[i * emb_dim..(i + 1) * emb_dim]
            };
            let ent_csv = entities_opt.as_ref().map_or("", |v| v[i]);
            let fk = fact_keys_opt
                .as_ref()
                .and_then(|v| if v[i].is_empty() { None } else { Some(v[i]) });
            let lam = lambdas_slice.map_or(default_lambda, |s| s[i]);
            let imp = importances_slice.map_or(default_importance, |s| s[i]);
            let ts = ts_slice.map_or(default_ts_secs, |s| s[i]);
            let res = with_csv_refs(ent_csv, |ent_refs| {
                db.inner
                    .put_memory_cognitive(agent_id, text, emb, ent_refs, lam, imp, ts, fk)
            });
            match res {
                Ok((id, tok)) => {
                    ids_dst[i] = id.into();
                    toks_dst[i] = KoDurabilityToken {
                        lane_id: tok.lane_id,
                        lsn: tok.lsn,
                    };
                }
                Err(_) => return KoStatus::ErrIo,
            }
        }
        KoStatus::Ok
    })
}

#[unsafe(no_mangle)]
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
        let hits = db
            .inner
            .search_cognitive(agent_id, query_text, emb, now_t, k, weights);
        export_cognitive_hits(hits, out_hits, out_len);
        KoStatus::Ok
    })
}

/// Caller-buffer variant of `ko_search_cognitive` (zero FFI heap allocation, no free call).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_search_cognitive_into(
    db: *mut KoDb,
    agent_id: u32,
    query_ptr: *const u8,
    query_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    now_t: f64,
    k: usize,
    abstention_threshold: f32,
    out_buf: *mut KoCognitiveHit,
    cap: usize,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || (cap > 0 && out_buf.is_null())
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
        let hits = db
            .inner
            .search_cognitive(agent_id, query_text, emb, now_t, k.min(cap), weights);
        write_cognitive_hits_into(hits, out_buf, cap, out_len);
        KoStatus::Ok
    })
}

/// Bitemporal variant of `ko_put_memory_cognitive` (valid time `[valid_from, valid_to)`, transaction time `tx_time`).
#[unsafe(no_mangle)]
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
        let fk_opt = match unsafe { parse_cstr_opt(fact_key) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let bt = kiban_omega::cognitive::Bitemporal {
            valid_from,
            valid_to,
            tx_time,
        };
        let res = match unsafe {
            with_csv_cstr_refs(entities_csv, |ent_refs| {
                db.inner.put_memory_bitemporal(
                    agent_id, text, emb, ent_refs, lambda, s0, t0, fk_opt, bt,
                )
            })
        } {
            Ok(r) => r,
            Err(status) => return status,
        };

        match res {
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

/// `ko_put_memory_bitemporal` with the project the memory belongs to. NULL or empty means none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_memory_scoped(
    db: *mut KoDb,
    agent_id: u32,
    scope: *const c_char,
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
        let fk_opt = match unsafe { parse_cstr_opt(fact_key) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let scope = match unsafe { parse_cstr_opt(scope) } {
            Ok(v) => v.unwrap_or(""),
            Err(status) => return status,
        };
        let bt = kiban_omega::cognitive::Bitemporal {
            valid_from,
            valid_to,
            tx_time,
        };
        let res = match unsafe {
            with_csv_cstr_refs(entities_csv, |ent_refs| {
                db.inner.put_memory_scoped(
                    agent_id, scope, text, emb, ent_refs, lambda, s0, t0, fk_opt, bt,
                )
            })
        } {
            Ok(r) => r,
            Err(status) => return status,
        };

        match res {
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
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => KoStatus::ErrDenied,
            Err(_) => KoStatus::ErrIo,
        }
    })
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn hex32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn trust_name(t: TrustTier) -> &'static str {
    match t {
        TrustTier::UntrustedExternal => "untrusted_external",
        TrustTier::TaintedSession => "tainted_session",
        TrustTier::VerifiedAgent => "verified_agent",
        TrustTier::HumanSigned => "human_signed",
    }
}

/// Stores a scoped, bitemporal cognitive memory with tamper-evident `KPR1` provenance.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_memory_with_provenance(
    db: *mut KoDb,
    agent_id: u32,
    scope: *const c_char,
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
    trust_tier: u8,
    branch_id: u64,
    source_utf8: *const c_char,
    out_id: *mut KoMemoryId,
    out_token: *mut KoDurabilityToken,
    out_commitment_32: *mut u8,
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
        let Some(trust) = TrustTier::from_u8(trust_tier) else {
            return KoStatus::ErrInvalidArg;
        };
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
        let fk_opt = match unsafe { parse_cstr_opt(fact_key) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let scope = match unsafe { parse_cstr_opt(scope) } {
            Ok(v) => v.unwrap_or(""),
            Err(status) => return status,
        };
        let source = match unsafe { parse_cstr_opt(source_utf8) } {
            Ok(v) => v.unwrap_or(""),
            Err(status) => return status,
        };
        let bt = kiban_omega::cognitive::Bitemporal {
            valid_from,
            valid_to,
            tx_time,
        };
        let draft = ProvenanceDraft::new(trust, source).with_branch(branch_id);
        let res = match unsafe {
            with_csv_cstr_refs(entities_csv, |ent_refs| {
                db.inner.put_memory_with_provenance(
                    agent_id, scope, text, emb, ent_refs, lambda, s0, t0, fk_opt, bt, draft,
                )
            })
        } {
            Ok(r) => r,
            Err(status) => return status,
        };
        match res {
            Ok((id, tok, prov)) => {
                unsafe {
                    *out_id = id.into();
                    *out_token = KoDurabilityToken {
                        lane_id: tok.lane_id,
                        lsn: tok.lsn,
                    };
                    if !out_commitment_32.is_null() {
                        std::ptr::copy_nonoverlapping(prov.commitment.as_ptr(), out_commitment_32, 32);
                    }
                }
                KoStatus::Ok
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => KoStatus::ErrDenied,
            Err(_) => KoStatus::ErrIo,
        }
    })
}

/// Returns `kiban why` (`blame_memory`) as a caller-freed UTF-8 JSON buffer (`ko_free_buf`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_blame_memory_json(
    db: *mut KoDb,
    agent_id: u32,
    id: KoMemoryId,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let Some(report) = db.inner.blame_memory(agent_id, id.into()) else {
            return KoStatus::NotFound;
        };
        let mut json = String::with_capacity(256);
        push_blame_report_json(&mut json, &report);
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

fn map_io_err(err: &std::io::Error) -> KoStatus {
    match err.kind() {
        std::io::ErrorKind::NotFound => KoStatus::NotFound,
        std::io::ErrorKind::PermissionDenied => KoStatus::ErrDenied,
        std::io::ErrorKind::InvalidInput => KoStatus::ErrInvalidArg,
        std::io::ErrorKind::InvalidData => KoStatus::ErrCorrupt,
        _ => KoStatus::ErrIo,
    }
}

/// Forks an `O(1)` copy-on-write speculative memory branch for `agent_id`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_fork_memory_branch(
    db: *mut KoDb,
    agent_id: u32,
    name_utf8: *const c_char,
    out_branch_id: *mut u64,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_branch_id.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let name = match unsafe { parse_cstr_opt(name_utf8) } {
            Ok(v) => v.unwrap_or("fork"),
            Err(status) => return status,
        };
        let db = unsafe { &*db };
        let id = db.inner.fork_memory_branch(agent_id, name);
        unsafe { *out_branch_id = id };
        KoStatus::Ok
    })
}

/// Writes a cognitive memory onto an isolated CoW branch (pre-WAL secret guard still enforced).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_memory_on_branch(
    db: *mut KoDb,
    branch_id: u64,
    scope: *const c_char,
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
    trust_tier: u8,
    source_utf8: *const c_char,
    out_id: *mut KoMemoryId,
    out_commitment_32: *mut u8,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (text_len > 0 && text_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || out_id.is_null()
        {
            return KoStatus::ErrInvalidArg;
        }
        let Some(trust) = TrustTier::from_u8(trust_tier) else {
            return KoStatus::ErrInvalidArg;
        };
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
        let fk_opt = match unsafe { parse_cstr_opt(fact_key) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let scope = match unsafe { parse_cstr_opt(scope) } {
            Ok(v) => v.unwrap_or(""),
            Err(status) => return status,
        };
        let source = match unsafe { parse_cstr_opt(source_utf8) } {
            Ok(v) => v.unwrap_or("branch"),
            Err(status) => return status,
        };
        let bt = kiban_omega::cognitive::Bitemporal {
            valid_from,
            valid_to,
            tx_time,
        };
        let draft = ProvenanceDraft::new(trust, source).with_branch(branch_id);
        let res = match unsafe {
            with_csv_cstr_refs(entities_csv, |ent_refs| {
                db.inner.put_memory_on_branch(
                    branch_id, scope, text, emb, ent_refs, lambda, s0, t0, fk_opt, bt, draft,
                )
            })
        } {
            Ok(r) => r,
            Err(status) => return status,
        };
        match res {
            Ok((id, prov)) => {
                unsafe {
                    *out_id = id.into();
                    if !out_commitment_32.is_null() {
                        std::ptr::copy_nonoverlapping(prov.commitment.as_ptr(), out_commitment_32, 32);
                    }
                }
                KoStatus::Ok
            }
            Err(e) => map_io_err(&e),
        }
    })
}

/// Branch-aware hybrid cognitive search (`main` minus branch tombstones UNION branch overlay).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_search_memory_branch_into(
    db: *mut KoDb,
    branch_id: u64,
    query_ptr: *const u8,
    query_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    now_t: f64,
    k: usize,
    out_buf: *mut KoCognitiveHit,
    cap: usize,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || (cap > 0 && out_buf.is_null())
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
        let Ok(query) = std::str::from_utf8(q_bytes) else {
            return KoStatus::ErrInvalidArg;
        };
        let emb = if emb_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(emb_ptr, emb_len) }
        };
        let weights = kiban_omega::cognitive::HybridWeights::default();
        let hits = match db
            .inner
            .search_memory_branch(branch_id, query, emb, now_t, k, weights)
        {
            Ok(h) => h,
            Err(e) => return map_io_err(&e),
        };
        let n = hits.len().min(cap);
        for (i, h) in hits.into_iter().take(n).enumerate() {
            unsafe {
                *out_buf.add(i) = KoCognitiveHit {
                    memory_id: h.memory_id.into(),
                    score: h.score,
                    semantic_score: h.semantic_score,
                    lexical_score: h.lexical_score,
                    graph_score: h.graph_score,
                    temporal_score: h.temporal_score,
                    superseded: i32::from(h.superseded),
                };
            }
        }
        unsafe { *out_len = n };
        KoStatus::Ok
    })
}

/// Returns algebraic branch diff against `main` as caller-freed UTF-8 JSON (`ko_free_buf`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_diff_memory_branch_json(
    db: *mut KoDb,
    branch_id: u64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let diff = match db.inner.diff_memory_branch(branch_id) {
            Ok(d) => d,
            Err(e) => return map_io_err(&e),
        };
        let mut json = String::with_capacity(256);
        push_diff_head_json(
            &mut json, diff.source_branch, diff.target_branch, &diff.diff_digest, diff.iblt_symbols_used,
        );
        for (i, entry) in diff.entries.iter().enumerate() {
            json.push_str(if i > 0 { ",{" } else { "{" });
            push_diff_entry_json(&mut json, entry);
            json.push('}');
        }
        json.push_str("]}");
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

/// Like [`ko_diff_memory_branch_json`], and every entry also has `before` and `after`: the memory on
/// `main` now and the branch's, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_diff_memory_branch_detailed_json(
    db: *mut KoDb,
    branch_id: u64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let diff = match db.inner.diff_memory_branch_detailed(branch_id) {
            Ok(d) => d,
            Err(e) => return map_io_err(&e),
        };
        let mut json = String::with_capacity(512);
        push_diff_head_json(
            &mut json, diff.source_branch, diff.target_branch, &diff.diff_digest, diff.iblt_symbols_used,
        );
        for (i, e) in diff.entries.iter().enumerate() {
            json.push_str(if i > 0 { ",{" } else { "{" });
            push_diff_entry_json(&mut json, &e.entry);
            json.push_str(",\"before\":");
            push_diff_side_json(&mut json, e.before.as_ref());
            json.push_str(",\"after\":");
            push_diff_side_json(&mut json, e.after.as_ref());
            json.push('}');
        }
        json.push_str("]}");
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

/// Up to the start of the entries.
fn push_diff_head_json(json: &mut String, source: u64, target: u64, digest: &[u8; 32], symbols: usize) {
    use std::fmt::Write;
    let _ = write!(
        json,
        "{{\"source_branch\":{source},\"target_branch\":{target},\"diff_digest\":\"{}\",\"iblt_symbols_used\":{symbols},\"entries\":[",
        hex32(digest)
    );
}

/// The fields of an entry, without the braces.
fn push_diff_entry_json(json: &mut String, e: &BranchDiffEntry) {
    use std::fmt::Write;
    let kind = match e.kind {
        DiffKind::Added => "added",
        DiffKind::Removed => "removed",
        DiffKind::Modified => "modified",
    };
    let _ = write!(
        json,
        "\"memory_id\":\"{:032x}\",\"kind\":\"{kind}\",\"text_preview\":",
        e.memory_id.0
    );
    push_json_str(json, &e.text_preview);
    json.push_str(",\"fact_key\":");
    push_json_opt(json, e.fact_key.as_deref());
    json.push_str(",\"trust\":");
    push_json_opt(json, e.trust.map(trust_name));
}

fn push_diff_side_json(json: &mut String, side: Option<&BranchDiffSide>) {
    use std::fmt::Write;
    let Some(side) = side else {
        return json.push_str("null");
    };
    let _ = write!(
        json,
        "{{\"memory_id\":\"{:032x}\",\"agent_id\":{},\"scope\":",
        side.memory_id.0, side.agent_id
    );
    push_json_str(json, &side.scope);
    let _ = write!(
        json,
        ",\"valid_from\":{},\"valid_to\":{},\"tx_time\":{},\"source\":",
        json_f64(side.bitemporal.valid_from),
        json_f64(side.bitemporal.valid_to),
        json_f64(side.bitemporal.tx_time)
    );
    push_json_opt(json, side.source.as_deref());
    json.push_str(",\"text_preview\":");
    push_json_str(json, &side.text_preview);
    json.push_str(",\"trust\":");
    push_json_opt(json, side.trust.map(trust_name));
    json.push('}');
}

fn push_json_opt(json: &mut String, value: Option<&str>) {
    match value {
        Some(value) => push_json_str(json, value),
        None => json.push_str("null"),
    }
}

/// JSON has no infinity.
fn json_f64(v: f64) -> String {
    if v.is_finite() { format!("{v}") } else { "null".to_owned() }
}

/// Merges a speculative branch into `main` via join-semilattice and returns outcome JSON.
/// Fails closed (`KO_ERR_DENIED`) for tainted branches.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_merge_memory_branch_json(
    db: *mut KoDb,
    branch_id: u64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let outcome = match db.inner.merge_memory_branch(branch_id) {
            Ok(o) => o,
            Err(e) => return map_io_err(&e),
        };
        use std::fmt::Write;
        let mut json = String::with_capacity(256);
        let _ = write!(
            json,
            "{{\"branch_id\":{},\"keys_applied\":{},\"keys_superseded\":{},\"tombstones_applied\":{},\"merged_memory_ids\":[",
            outcome.branch_id,
            outcome.keys_applied,
            outcome.keys_superseded,
            outcome.tombstones_applied
        );
        for (i, id) in outcome.merged_memory_ids.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(json, "\"{:032x}\"", id.0);
        }
        json.push_str("]}");
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

/// Discards an unmerged branch without touching `main` or its WAL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_discard_memory_branch(db: *mut KoDb, branch_id: u64) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        match db.inner.discard_memory_branch(branch_id) {
            Ok(()) => KoStatus::Ok,
            Err(e) => map_io_err(&e),
        }
    })
}

/// Lists active unmerged branches for `agent_id` as caller-freed UTF-8 JSON (`ko_free_buf`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_list_memory_branches_json(
    db: *mut KoDb,
    agent_id: u32,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let branches = db.inner.list_memory_branches(agent_id);
        use kiban_omega::branch::BranchKind;
        use std::fmt::Write;
        let mut json = String::from("[");
        for (i, b) in branches.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let (kind, tainted) = match &b.kind {
                BranchKind::Main => ("main", false),
                BranchKind::Speculative => ("speculative", false),
                BranchKind::Tainted { .. } => ("tainted", true),
            };
            let _ = write!(
                json,
                "{{\"branch_id\":{},\"agent_id\":{},\"name\":",
                b.branch_id, b.agent_id
            );
            push_json_str(&mut json, &b.name);
            let _ = write!(
                json,
                ",\"parent_branch_id\":{},\"kind\":\"{}\",\"tainted\":{},\"delta_count\":{},\"lthash\":\"{}\"}}",
                b.parent_branch_id,
                kind,
                tainted,
                b.delta_count,
                hex32(&b.lthash_bytes)
            );
        }
        json.push(']');
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

fn push_blame_report_json(json: &mut String, report: &kiban_omega::security::BlameReport) {
    use std::fmt::Write;
    let _ = write!(
        json,
        "{{\"agent_id\":{},\"memory_id\":\"{:032x}\",\"safe_text\":",
        report.agent_id, report.memory_id.0
    );
    push_json_str(json, &report.safe_text);
    json.push_str(",\"scope\":");
    push_json_str(json, &report.scope);
    json.push_str(",\"fact_key\":");
    push_json_opt(json, report.fact_key.as_deref());
    let _ = write!(
        json,
        ",\"valid_from\":{},\"valid_to\":{},\"tx_time\":{},\"superseded\":{},\"commitment_valid\":",
        json_f64(report.bitemporal.valid_from),
        json_f64(report.bitemporal.valid_to),
        json_f64(report.bitemporal.tx_time),
        report.superseded
    );
    match report.commitment_valid {
        Some(v) => json.push_str(if v { "true" } else { "false" }),
        None => json.push_str("null"),
    }
    json.push_str(",\"provenance\":");
    match &report.provenance {
        Some(p) => {
            let _ = write!(
                json,
                "{{\"trust\":\"{}\",\"tainted\":{},\"branch_id\":{},\"source\":",
                trust_name(p.trust),
                p.trust.is_tainted(),
                p.branch_id
            );
            push_json_str(json, &p.source);
            let _ = write!(
                json,
                ",\"source_hash\":\"{}\",\"parent_hash\":\"{}\",\"signer_id\":",
                hex32(&p.source_hash),
                hex32(&p.parent_hash)
            );
            push_json_str(json, &p.signer_id);
            let _ = write!(json, ",\"commitment\":\"{}\"}}", hex32(&p.commitment));
        }
        None => json.push_str("null"),
    }
    let _ = write!(
        json,
        ",\"verification\":\"{}\",\"verified\":{},\"signature_valid\":{},\"trusted\":{}",
        report.verification.tag(),
        report.verification.is_verified(),
        report.signature_valid,
        report.trusted
    );
    json.push_str(",\"entities\":");
    push_json_strs(json, report.entities.iter().map(String::as_str));
    json.push_str(",\"committed_fields\":");
    push_json_strs(json, COMMITTED_FIELDS.iter().copied());
    json.push_str(",\"unverified_fields\":");
    push_json_strs(json, UNVERIFIED_FIELDS.iter().copied());
    json.push('}');
}

fn push_json_strs<'a>(json: &mut String, items: impl Iterator<Item = &'a str>) {
    json.push('[');
    for (i, item) in items.enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_str(json, item);
    }
    json.push(']');
}

/// Asks the store's secret guard about a text without storing it. The answer is caller-freed UTF-8
/// JSON (`ko_free_buf`): `action` is `pass`, `redact` or `reject`, `text` is what a write would
/// store, or null if it is rejected, and `rules` are the tags of the rules that found something.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_scrub_text_json(
    db: *mut KoDb,
    text_ptr: *const u8,
    text_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || (text_len > 0 && text_ptr.is_null()) || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let bytes = if text_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(text_ptr, text_len) }
        };
        let Ok(text) = std::str::from_utf8(bytes) else {
            return KoStatus::ErrInvalidArg;
        };
        let guarded = unsafe { &*db }.inner.scrub_text(text);
        let mut json = String::with_capacity(guarded.text.len() + 64);
        json.push_str("{\"action\":");
        push_json_str(&mut json, guarded.action.tag());
        json.push_str(",\"text\":");
        match guarded.action {
            GuardAction::Reject => json.push_str("null"),
            _ => push_json_str(&mut json, &guarded.text),
        }
        json.push_str(",\"rules\":");
        push_json_strs(&mut json, guarded.rules.iter().map(|rule| rule.tag()));
        json.push('}');
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

/// Deletes EVERY version of `fact_key` for `agent_id` and purges disk bytes (no resurrection).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_forget_fact_json(
    db: *mut KoDb,
    agent_id: u32,
    fact_key_utf8: *const c_char,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || fact_key_utf8.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let Ok(fk) = unsafe { CStr::from_ptr(fact_key_utf8) }.to_str() else {
            return KoStatus::ErrInvalidArg;
        };
        let db = unsafe { &*db };
        let deleted = match db.inner.forget_fact(agent_id, fk) {
            Ok(ids) => ids,
            Err(e) => return map_io_err(&e),
        };
        use std::fmt::Write;
        let mut json = String::from("{\"deleted\":[");
        for (i, id) in deleted.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(json, "\"{:032x}\"", id.0);
        }
        json.push_str("]}");
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

/// Returns every version of `fact_key` (newest first) with verified `KPR1` provenance as JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_fact_history_json(
    db: *mut KoDb,
    agent_id: u32,
    fact_key_utf8: *const c_char,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || fact_key_utf8.is_null() || out_ptr.is_null() || out_len.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let Ok(fk) = unsafe { CStr::from_ptr(fact_key_utf8) }.to_str() else {
            return KoStatus::ErrInvalidArg;
        };
        let db = unsafe { &*db };
        let reports = db.inner.fact_history(agent_id, fk);
        let mut json = String::from("[");
        for (i, r) in reports.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            push_blame_report_json(&mut json, r);
        }
        json.push(']');
        export_bytes(json.into_bytes(), out_ptr, out_len);
        KoStatus::Ok
    })
}

/// Weighted, bitemporal variant of `ko_search_cognitive`.
#[unsafe(no_mangle)]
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
        let (weights, tt) = parse_hybrid_weights_and_tt(
            abstention_threshold,
            w_semantic,
            w_lexical,
            w_graph,
            w_temporal,
            as_of_valid,
            as_of_tx,
            valid_between_lo,
            valid_between_hi,
        );
        let hits = db
            .inner
            .search_cognitive_time_travel(agent_id, query_text, emb, now_t, k, weights, tt);
        export_cognitive_hits(hits, out_hits, out_len);
        KoStatus::Ok
    })
}

/// Caller-buffer variant of `ko_search_cognitive_tt` (zero FFI heap allocation, no free call).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_search_cognitive_tt_into(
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
    out_buf: *mut KoCognitiveHit,
    cap: usize,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || (cap > 0 && out_buf.is_null())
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
        let (weights, tt) = parse_hybrid_weights_and_tt(
            abstention_threshold,
            w_semantic,
            w_lexical,
            w_graph,
            w_temporal,
            as_of_valid,
            as_of_tx,
            valid_between_lo,
            valid_between_hi,
        );
        let hits = db.inner.search_cognitive_time_travel(
            agent_id,
            query_text,
            emb,
            now_t,
            k.min(cap),
            weights,
            tt,
        );
        write_cognitive_hits_into(hits, out_buf, cap, out_len);
        KoStatus::Ok
    })
}

/// One change of a fact, written by `ko_search_cognitive_changes_into`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KoCognitiveChange {
    pub before: KoMemoryId,
    pub after: KoMemoryId,
    pub changed_at: f64,
    /// NaN if one of the two has no embedding.
    pub drift: f32,
    pub score: f32,
}

/// Finds changes of facts (before and after) that match a query, into a caller buffer. NaN for an
/// end of the time between which they have to happen leaves that end open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_search_cognitive_changes_into(
    db: *mut KoDb,
    agent_id: u32,
    query_ptr: *const u8,
    query_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    now_t: f64,
    k: usize,
    between_lo: f64,
    between_hi: f64,
    out_buf: *mut KoCognitiveChange,
    cap: usize,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || (cap > 0 && out_buf.is_null())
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
        let or = |t: f64, open: f64| if t.is_nan() { open } else { t };
        let between = (or(between_lo, f64::NEG_INFINITY), or(between_hi, f64::INFINITY));
        let changes = db.inner.search_cognitive_changes(
            agent_id,
            query_text,
            emb,
            now_t,
            k.min(cap),
            kiban_omega::cognitive::HybridWeights::default(),
            Some(between),
        );
        for (i, c) in changes.iter().enumerate() {
            let change = KoCognitiveChange {
                before: c.before.into(),
                after: c.after.into(),
                changed_at: c.changed_at,
                drift: c.drift.unwrap_or(f32::NAN),
                score: c.score,
            };
            // SAFETY: there are at most `cap` changes, and the caller's buffer has room for those.
            unsafe { out_buf.add(i).write(change) };
        }
        unsafe { *out_len = changes.len() };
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

fn export_cognitive_hits(
    hits: Vec<kiban_omega::cognitive::CognitiveHit>,
    out_hits: *mut *mut KoCognitiveHit,
    out_len: *mut usize,
) {
    let converted: Vec<KoCognitiveHit> = hits
        .into_iter()
        .map(|h| KoCognitiveHit {
            memory_id: h.memory_id.into(),
            score: h.score,
            semantic_score: h.semantic_score,
            lexical_score: h.lexical_score,
            graph_score: h.graph_score,
            temporal_score: h.temporal_score,
            superseded: c_int::from(h.superseded),
        })
        .collect();
    let len = converted.len();
    if len == 0 {
        unsafe {
            *out_hits = std::ptr::null_mut();
            *out_len = 0;
        }
    } else {
        let boxed = converted.into_boxed_slice();
        let ptr = Box::into_raw(boxed) as *mut KoCognitiveHit;
        unsafe {
            *out_hits = ptr;
            *out_len = len;
        }
    }
}

unsafe fn parse_cstr_opt<'a>(ptr: *const c_char) -> Result<Option<&'a str>, KoStatus> {
    if ptr.is_null() {
        return Ok(None);
    }
    match unsafe { CStr::from_ptr(ptr) }.to_str() {
        Ok(s) if !s.is_empty() => Ok(Some(s)),
        Ok(_) => Ok(None),
        Err(_) => Err(KoStatus::ErrInvalidArg),
    }
}

unsafe fn parse_csv_cstr(ptr: *const c_char) -> Result<Vec<String>, KoStatus> {
    let Some(s) = (unsafe { parse_cstr_opt(ptr)? }) else {
        return Ok(Vec::new());
    };
    Ok(s.split(',')
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect())
}

fn parse_typed_entities_lines(s: &str) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for line in s.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((ty, vals)) = line.split_once('=') {
            let ty = ty.trim();
            if ty.is_empty() {
                continue;
            }
            let entry = map.entry(ty.to_string()).or_default();
            for v in vals.split(',').map(str::trim).filter(|v| !v.is_empty()) {
                entry.push(v.to_string());
            }
        }
    }
    map
}

/// Records a gated kernel online feedback receipt for `agent_id`.
///
/// Returns `1` if the feedback was recorded, `0` if skipped (duplicate/empty),
/// or a negative `KoStatus` error code on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_record_cognitive_feedback(
    db: *mut KoDb,
    agent_id: u32,
    receipt_id: u64,
    query_ptr: *const f32,
    query_len: usize,
    cited_ptr: *const KoMemoryId,
    cited_len: usize,
    ignored_ptr: *const KoMemoryId,
    ignored_len: usize,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (cited_len > 0 && cited_ptr.is_null())
            || (ignored_len > 0 && ignored_ptr.is_null())
        {
            return KoStatus::ErrInvalidArg as c_int;
        }
        let db = unsafe { &*db };
        let query = if query_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(query_ptr, query_len) }
        };
        let cited: Vec<MemoryId> = if cited_len == 0 {
            Vec::new()
        } else {
            unsafe { slice::from_raw_parts(cited_ptr, cited_len) }
                .iter()
                .copied()
                .map(MemoryId::from)
                .collect()
        };
        let ignored: Vec<MemoryId> = if ignored_len == 0 {
            Vec::new()
        } else {
            unsafe { slice::from_raw_parts(ignored_ptr, ignored_len) }
                .iter()
                .copied()
                .map(MemoryId::from)
                .collect()
        };
        c_int::from(
            db.inner
                .record_cognitive_feedback(agent_id, receipt_id, query, &cited, &ignored),
        )
    }))
    .unwrap_or(KoStatus::ErrPanic as c_int)
}

/// Sets (or clears when `offset_len == 0`) the static model-keyed query offset for `agent_id`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_set_cognitive_static_offset(
    db: *mut KoDb,
    agent_id: u32,
    offset_ptr: *const f32,
    offset_len: usize,
) -> KoStatus {
    guard(|| {
        if db.is_null() || (offset_len > 0 && offset_ptr.is_null()) {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let offset = if offset_len == 0 {
            Vec::new()
        } else {
            unsafe { slice::from_raw_parts(offset_ptr, offset_len) }.to_vec()
        };
        db.inner.set_cognitive_static_offset(agent_id, offset);
        KoStatus::Ok
    })
}

/// Stores a cognitive memory with session-burst, external-boundary, typed-entity, and speaker
/// context metadata.
///
/// `typed_entities_lines` is an optional UTF-8 string of newline-separated `type=val1,val2` lines.
/// `speakers_csv` is an optional UTF-8 comma-separated list of speaker identifiers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_memory_cognitive_with_context(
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
    channel: *const c_char,
    kind: *const c_char,
    is_external: c_int,
    typed_entities_lines: *const c_char,
    speakers_csv: *const c_char,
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
        let fk_opt = match unsafe { parse_cstr_opt(fact_key) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let channel_str = match unsafe { parse_cstr_opt(channel) } {
            Ok(v) => v.unwrap_or(""),
            Err(status) => return status,
        };
        let kind_str = match unsafe { parse_cstr_opt(kind) } {
            Ok(v) => v.unwrap_or(""),
            Err(status) => return status,
        };
        let typed_entities = match unsafe { parse_cstr_opt(typed_entities_lines) } {
            Ok(Some(s)) => parse_typed_entities_lines(s),
            Ok(None) => HashMap::new(),
            Err(status) => return status,
        };
        let speakers = match unsafe { parse_csv_cstr(speakers_csv) } {
            Ok(v) => v,
            Err(status) => return status,
        };

        let res = match unsafe {
            with_csv_cstr_refs(entities_csv, |ent_refs| {
                db.inner.put_memory_cognitive_with_context(
                    agent_id,
                    text,
                    emb,
                    ent_refs,
                    lambda,
                    s0,
                    t0,
                    fk_opt,
                    channel_str,
                    kind_str,
                    is_external != 0,
                    typed_entities,
                    speakers,
                )
            })
        } {
            Ok(r) => r,
            Err(status) => return status,
        };
        match res {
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

/// Session-aware hybrid cognitive search combining chunk-level hybrid retrieval,
/// timestamp-gap session bursts, external-boundary partitioning, and typed budgeted max-coverage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_search_cognitive_sessions(
    db: *mut KoDb,
    agent_id: u32,
    query_ptr: *const u8,
    query_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    now_t: f64,
    k: usize,
    abstention_threshold: f32,
    prefix_k: usize,
    pool_size: usize,
    target_entity_type: *const c_char,
    allow_external: c_int,
    gap_secs: f64,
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
        let target_type = match unsafe { parse_cstr_opt(target_entity_type) } {
            Ok(v) => v.map(str::to_string),
            Err(status) => return status,
        };
        let weights = kiban_omega::cognitive::HybridWeights {
            abstention_threshold,
            ..kiban_omega::cognitive::HybridWeights::default()
        };
        let coverage_cfg = TypedCoverageConfig {
            pool_size,
            prefix_k,
            target_entity_type: target_type,
            ..TypedCoverageConfig::default()
        };
        let hits = db.inner.search_cognitive_sessions(
            agent_id,
            query_text,
            emb,
            now_t,
            k,
            weights,
            &coverage_cfg,
            allow_external != 0,
            gap_secs,
        );
        export_cognitive_hits(hits, out_hits, out_len);
        KoStatus::Ok
    })
}

/// Configures the workspace `ConstraintSchema` for Stage-2 (`OOD-B`) anchor-then-verify
/// abstention on `agent_id`.
///
/// - `predicates_lines`: optional newline-separated rules `name|trig1,trig2|grp1a,grp1b;grp2a`
/// - `roles_lines`: optional newline-separated `user_id=Role Name` mappings
/// - `excluded_kinds_csv`: optional comma-separated session kinds excluded from role checks
/// - `use_default_stopwords`: non-zero populates standard English stopwords
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_set_cognitive_constraint_schema(
    db: *mut KoDb,
    agent_id: u32,
    predicates_lines: *const c_char,
    roles_lines: *const c_char,
    excluded_kinds_csv: *const c_char,
    use_default_stopwords: c_int,
) -> KoStatus {
    guard(|| {
        if db.is_null() {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let mut schema = if use_default_stopwords != 0 {
            ConstraintSchema::with_default_stopwords()
        } else {
            ConstraintSchema::default()
        };
        if let Some(pred_str) = match unsafe { parse_cstr_opt(predicates_lines) } {
            Ok(v) => v,
            Err(status) => return status,
        } {
            for line in pred_str.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let mut parts = line.splitn(3, '|');
                let Some(name) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let triggers: Vec<String> = parts
                    .next()
                    .unwrap_or("")
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let groups: Vec<Vec<String>> = parts
                    .next()
                    .unwrap_or("")
                    .split(';')
                    .map(|grp| {
                        grp.split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect::<Vec<String>>()
                    })
                    .filter(|grp| !grp.is_empty())
                    .collect();
                schema
                    .predicates
                    .push(PredicateRule::new(name, triggers, groups));
            }
        }
        if let Some(role_str) = match unsafe { parse_cstr_opt(roles_lines) } {
            Ok(v) => v,
            Err(status) => return status,
        } {
            for line in role_str.lines().map(str::trim).filter(|l| !l.is_empty()) {
                if let Some((uid, role)) = line.split_once('=') {
                    let uid = uid.trim();
                    let role = role.trim();
                    if !uid.is_empty() && !role.is_empty() {
                        schema
                            .role_directory
                            .insert(uid.to_string(), role.to_string());
                    }
                }
            }
        }
        schema.excluded_role_kinds = match unsafe { parse_csv_cstr(excluded_kinds_csv) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        db.inner.set_cognitive_constraint_schema(agent_id, schema);
        KoStatus::Ok
    })
}

/// Two-stage calibrated abstention cognitive search (`OOD-A` cosine threshold +
/// `OOD-B` typed anchor-then-verify constraint verification).
///
/// Writes `out_decision`:
/// - `0`: `Answer`
/// - `1`: `Abstain(LowSemanticSimilarity)`
/// - `2`: `Abstain(UnsatisfiedConstraint)`
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_search_cognitive_with_abstention(
    db: *mut KoDb,
    agent_id: u32,
    query_ptr: *const u8,
    query_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    now_t: f64,
    k: usize,
    abstention_threshold: f32,
    cosine_threshold: f32,
    out_decision: *mut c_int,
    out_max_cosine: *mut f32,
    out_hits: *mut *mut KoCognitiveHit,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || (emb_len > 0 && emb_ptr.is_null())
            || out_decision.is_null()
            || out_max_cosine.is_null()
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
        let outcome = db.inner.search_cognitive_with_abstention(
            agent_id,
            query_text,
            emb,
            now_t,
            k,
            weights,
            cosine_threshold,
        );
        let decision_code: c_int = match outcome.decision {
            AbstentionDecision::Answer => 0,
            AbstentionDecision::Abstain(Reason::LowSemanticSimilarity) => 1,
            AbstentionDecision::Abstain(Reason::UnsatisfiedConstraint) => 2,
        };
        unsafe {
            *out_decision = decision_code;
            *out_max_cosine = outcome.max_cosine;
        }
        export_cognitive_hits(outcome.hits, out_hits, out_len);
        KoStatus::Ok
    })
}

/// C-ABI Lorentz-Hyperbolic cognitive search hit returned by `ko_search_cognitive_hyperbolic`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KoHyperbolicHit {
    pub memory_id: KoMemoryId,
    pub distance: f32,
    pub score: f32,
    pub radius: f32,
}

fn export_hyperbolic_hits(
    hits: Vec<kiban_omega::cognitive::CognitiveHyperbolicHit>,
    out_hits: *mut *mut KoHyperbolicHit,
    out_len: *mut usize,
) {
    let converted: Vec<KoHyperbolicHit> = hits
        .into_iter()
        .map(|h| KoHyperbolicHit {
            memory_id: h.memory_id.into(),
            distance: h.distance,
            score: h.score,
            radius: h.radius,
        })
        .collect();
    let len = converted.len();
    if len == 0 {
        unsafe {
            *out_hits = std::ptr::null_mut();
            *out_len = 0;
        }
    } else {
        let boxed = converted.into_boxed_slice();
        let ptr = Box::into_raw(boxed) as *mut KoHyperbolicHit;
        unsafe {
            *out_hits = ptr;
            *out_len = len;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_free_hyperbolic_hits(ptr: *mut KoHyperbolicHit, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && len > 0 {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            let _ = unsafe { Box::from_raw(slice_ptr) };
        }
    }));
}

/// Stores a cognitive memory through the Light-Cone WAL and indexes it in the agent's opt-in
/// Lorentz-Hyperbolic hierarchy index.
///
/// Pass `abstraction_radius < 0.0` (or NaN) to use the natural tangent vector norm (`None`).
/// Radii up to 16 are kept apart, larger ones count as 16. They are stored with the memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_put_memory_cognitive_hyperbolic(
    db: *mut KoDb,
    agent_id: u32,
    text_ptr: *const u8,
    text_len: usize,
    emb_ptr: *const f32,
    emb_len: usize,
    abstraction_radius: f32,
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
        let fk_opt = match unsafe { parse_cstr_opt(fact_key) } {
            Ok(v) => v,
            Err(status) => return status,
        };
        let radius_opt = if abstraction_radius.is_finite() && abstraction_radius >= 0.0 {
            Some(abstraction_radius)
        } else {
            None
        };
        let bt = kiban_omega::cognitive::Bitemporal::point(t0);

        let res = match unsafe {
            with_csv_cstr_refs(entities_csv, |ent_refs| {
                db.inner.put_memory_cognitive_hyperbolic(
                    agent_id, text, emb, radius_opt, ent_refs, lambda, s0, t0, fk_opt, bt,
                )
            })
        } {
            Ok(r) => r,
            Err(status) => return status,
        };
        match res {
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

/// Searches the agent's opt-in Lorentz-Hyperbolic hierarchy index.
///
/// Pass `< 0.0` (or NaN) for `query_radius`, `min_radius`, or `max_radius` to leave unset (`None`).
/// At least 128 and `4 * k` candidates are compared closely, whatever `rerank_candidates` says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ko_search_cognitive_hyperbolic(
    db: *mut KoDb,
    agent_id: u32,
    query_ptr: *const f32,
    query_len: usize,
    query_radius: f32,
    min_radius: f32,
    max_radius: f32,
    k: usize,
    rerank_candidates: usize,
    out_hits: *mut *mut KoHyperbolicHit,
    out_len: *mut usize,
) -> KoStatus {
    guard(|| {
        if db.is_null()
            || (query_len > 0 && query_ptr.is_null())
            || out_hits.is_null()
            || out_len.is_null()
        {
            return KoStatus::ErrInvalidArg;
        }
        let db = unsafe { &*db };
        let query = if query_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(query_ptr, query_len) }
        };
        let opt_r = |v: f32| {
            if v.is_finite() && v >= 0.0 {
                Some(v)
            } else {
                None
            }
        };
        let hits = db.inner.search_cognitive_hyperbolic(
            agent_id,
            query,
            opt_r(query_radius),
            opt_r(min_radius),
            opt_r(max_radius),
            k,
            rerank_candidates,
        );
        export_hyperbolic_hits(hits, out_hits, out_len);
        KoStatus::Ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_ffi_test_{name}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn open_flags_and_commit() {
        let dir = temp_dir("flags");
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        let open = |flags| {
            let mut db: *mut KoDb = std::ptr::null_mut();
            (unsafe { ko_open_flags(dir_c.as_ptr(), 1, flags, &mut db) }, db)
        };
        assert_eq!(open(4), (KoStatus::ErrInvalidArg, std::ptr::null_mut()));
        let mut ids = Vec::new();
        for flags in [KO_OPEN_LOW_MEMORY, 0, KO_OPEN_LOW_MEMORY] {
            let (status, db) = open(flags);
            assert_eq!(status, KoStatus::Ok);
            for durability in [KO_DURABILITY_NORMAL, KO_DURABILITY_FULL, 0] {
                let (mut id, mut tok) = (KoMemoryId::default(), KoDurabilityToken::default());
                let text = format!("memory {}", ids.len());
                let put = unsafe { ko_put_new(db, 1, 1.0, 0.0, text.as_ptr(), text.len(), &mut id, &mut tok) };
                assert_eq!(put, KoStatus::Ok);
                let want = if durability == 0 { KoStatus::ErrInvalidArg } else { KoStatus::Ok };
                assert_eq!(unsafe { ko_commit(db, tok, durability) }, want);
                ids.push((id, text));
            }
            for (id, text) in &ids {
                let kept = unsafe { &*db }.inner.get_id((*id).into()).unwrap();
                assert_eq!(kept.as_deref(), Some(text.as_bytes()));
            }
            unsafe { ko_close(db) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deep_hyperbolic_memories_are_told_apart_and_survive_a_reopen() {
        let dir = temp_dir("hyperbolic");
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        let open = || {
            let mut db: *mut KoDb = std::ptr::null_mut();
            assert_eq!(unsafe { ko_open(dir_c.as_ptr(), 2, 1, &mut db) }, KoStatus::Ok);
            db
        };
        // At radius 10 neighbours differ by an angle of about exp(-10).
        let point = |i: usize| [1.0f32, i as f32 * 5e-5, 0.0, 0.0];
        let mut db = open();
        let mut ids = Vec::new();
        for i in 0..600 {
            let (v, mut id, mut tok) = (point(i), KoMemoryId::default(), KoDurabilityToken::default());
            let radius = if i == 0 { -1.0 } else { 10.0 };
            let status = unsafe {
                ko_put_memory_cognitive_hyperbolic(
                    db, 3, b"m".as_ptr(), 1, v.as_ptr(), v.len(), radius, std::ptr::null(), 1e-9, 1.0,
                    i as f64, std::ptr::null(), &mut id, &mut tok,
                )
            };
            assert_eq!(status, KoStatus::Ok);
            ids.push((id.lo, id.hi));
        }
        let search = |db, i: usize, min: f32, max: f32, k: usize| {
            let (v, mut hits, mut len) = (point(i), std::ptr::null_mut(), 0);
            let status = unsafe {
                ko_search_cognitive_hyperbolic(
                    db, 3, v.as_ptr(), v.len(), 10.0, min, max, k, 0, &mut hits, &mut len,
                )
            };
            assert_eq!(status, KoStatus::Ok);
            if len == 0 {
                return Vec::new();
            }
            let found = unsafe { slice::from_raw_parts(hits, len) }.to_vec();
            unsafe { ko_free_hyperbolic_hits(hits, len) };
            found
        };
        for _ in 0..2 {
            for i in [1, 77, 300, 599] {
                let hits = search(db, i, -1.0, -1.0, 3);
                assert_eq!((hits[0].memory_id.lo, hits[0].memory_id.hi), ids[i]);
                assert_eq!(hits[0].radius, 10.0);
                assert!(hits[0].distance < 1e-3 && hits[1].distance > 0.5, "{hits:?}");
            }
            // The first one is as far out as its vector is long.
            let near = search(db, 5, 0.5, 2.0, 10);
            assert_eq!(near.len(), 1);
            assert_eq!((near[0].memory_id.lo, near[0].memory_id.hi), ids[0]);
            assert!(search(db, 5, 11.0, -1.0, 10).is_empty());
            unsafe {
                assert_eq!(ko_sync_all(db), KoStatus::Ok);
                ko_close(db);
            }
            db = open();
        }
        unsafe { ko_close(db) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_ingest_and_into_search_and_crystals() {
        let dir = temp_dir("batch_into");
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        let mut db: *mut KoDb = std::ptr::null_mut();
        assert_eq!(unsafe { ko_open(dir_c.as_ptr(), 2, 1, &mut db) }, KoStatus::Ok);
        assert!(!db.is_null());

        let texts = b"Alpha rocket launchBeta lunar landerGamma orbit probe";
        let text_offs = [0usize, 19, 36, texts.len()];
        let embs: [f32; 12] = [
            1.0, 0.0, 0.0, 0.0, // Alpha
            0.0, 1.0, 0.0, 0.0, // Beta
            0.0, 0.0, 1.0, 0.0, // Gamma
        ];
        let ents = b"Alpha,SpaceBeta,MoonGamma,Orbit";
        let ent_offs = [0usize, 11, 20, ents.len()];
        let mut out_ids = [KoMemoryId::default(); 3];
        let mut out_toks = [KoDurabilityToken::default(); 3];

        let st = unsafe {
            ko_put_memories_cognitive_batch(
                db,
                7,
                3,
                texts.as_ptr(),
                text_offs.as_ptr(),
                embs.as_ptr(),
                4,
                ents.as_ptr(),
                ent_offs.as_ptr(),
                std::ptr::null(),
                0.0,
                std::ptr::null(),
                1.0,
                std::ptr::null(),
                1000.0,
                std::ptr::null(),
                std::ptr::null(),
                out_ids.as_mut_ptr(),
                out_toks.as_mut_ptr(),
            )
        };
        assert_eq!(st, KoStatus::Ok);

        // Search via caller-owned ko_search_cognitive_tt_into (vector only)
        let query_emb = [0.0f32, 1.0, 0.0, 0.0];
        let mut hits = [KoCognitiveHit {
            memory_id: KoMemoryId::default(),
            score: 0.0,
            semantic_score: 0.0,
            lexical_score: 0.0,
            graph_score: 0.0,
            temporal_score: 0.0,
            superseded: 0,
        }; 4];
        let mut out_len = 0usize;
        let st = unsafe {
            ko_search_cognitive_tt_into(
                db,
                7,
                std::ptr::null(),
                0,
                query_emb.as_ptr(),
                4,
                1000.0,
                3,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                hits.as_mut_ptr(),
                hits.len(),
                &mut out_len,
            )
        };
        assert_eq!(st, KoStatus::Ok);
        assert_eq!(out_len, 3);
        assert_eq!(hits[0].memory_id.lo, out_ids[1].lo);
        assert_eq!(hits[0].memory_id.hi, out_ids[1].hi);

        // Search via ko_search_cognitive_into (hybrid default)
        let q = b"lunar lander";
        let st = unsafe {
            ko_search_cognitive_into(
                db,
                7,
                q.as_ptr(),
                q.len(),
                query_emb.as_ptr(),
                4,
                1000.0,
                2,
                0.0,
                hits.as_mut_ptr(),
                hits.len(),
                &mut out_len,
            )
        };
        assert_eq!(st, KoStatus::Ok);
        assert_eq!(out_len, 1);
        assert_eq!(hits[0].memory_id.lo, out_ids[1].lo);

        // Crystal _into paths
        let mut top = [KoTopEntry::default(); 4];
        let st = unsafe { ko_top_important_into(db, 7, 3, top.as_mut_ptr(), top.len(), &mut out_len) };
        assert_eq!(st, KoStatus::Ok);
        assert_eq!(out_len, 3);

        let st = unsafe { ko_recent_for_agent_into(db, 7, 3, top.as_mut_ptr(), top.len(), &mut out_len) };
        assert_eq!(st, KoStatus::Ok);
        assert_eq!(out_len, 3);

        // Invalid non-monotonic offsets rejected before mutating state
        let bad_offs = [0usize, 10, 5, 12];
        let st = unsafe {
            ko_put_memories_cognitive_batch(
                db,
                7,
                3,
                texts.as_ptr(),
                bad_offs.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0.0,
                std::ptr::null(),
                1.0,
                std::ptr::null(),
                1000.0,
                std::ptr::null(),
                std::ptr::null(),
                out_ids.as_mut_ptr(),
                out_toks.as_mut_ptr(),
            )
        };
        assert_eq!(st, KoStatus::ErrInvalidArg);

        unsafe { ko_close(db) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}

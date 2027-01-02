//! Crash-safe, BLAKE3 + CRC32C-verified versioned binary checkpoint snapshot.
//!
//! Layout (`kiban_omega.ckpt`):
//! - Fixed 128-byte header at offset `0` with magic, version, engine config
//!   fingerprint (`num_lanes`, `shard_count`, `decay_half_life_bits`), `last_tick_ns`,
//!   `total_live_keys`, `header_crc32c`, `file_total_len`, and `master_blake3`.
//! - Section table of `section_count` fixed 56-byte descriptors immediately at
//!   offset `128`: `(kind, id, offset, len, blake3)`.
//! - Raw section payloads starting at `128 + section_count * 56`.
//!
//! Durability protocol:
//! 1. Sections are serialized and BLAKE3-hashed in parallel (`std::thread::scope`).
//! 2. Payloads, section table, and finalized header are written to `kiban_omega.ckpt.tmp`.
//! 3. `sync_all()` on the temp file, atomic `rename` over `kiban_omega.ckpt`, and `sync_all()`
//!    on the parent directory.
//!
//! Recovery protocol:
//! 1. Validate header magic, version, CRC32C, exact file length, option match, section table
//!    bounds, and `master_blake3`.
//! 2. Read and verify `LaneMeta` sections and confirm every WAL lane anchor against the
//!    `StorageBackend` *before* loading heavy shard payloads.
//! 3. Parallel `pread` + single-pass BLAKE3 verification of all remaining sections.
//! 4. Any missing, truncated, corrupted, mismatched, or stale checkpoint returns `Ok(None)`
//!    so callers seamlessly fall back to full WAL replay with zero data loss.

use std::fs::{File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::thread;

use crate::manifold::fast_crc32;
use crate::wal::backend::StorageBackend;
use crate::wal::frame::{
    FRAME_HEADER_LEN, FRAME_SIZE, PARITY_STRIPE_K, WalRecord, chain_hash, compute_frame_crc,
};

/// On-disk checkpoint filename inside the database directory.
pub const CHECKPOINT_FILENAME: &str = "kiban_omega.ckpt";
const CHECKPOINT_TMP_FILENAME: &str = "kiban_omega.ckpt.tmp";
/// 8-byte format magic (`"KOCKPT01"`).
pub const CHECKPOINT_MAGIC: &[u8; 8] = b"KOCKPT01";
/// Current binary checkpoint format version. In version 1 the ordered shards also had the search
/// records of memories. A program that only knows that one would think there are none, so it must
/// not read later versions; it replays the log instead.
pub const CHECKPOINT_VERSION: u32 = 2;
/// Fixed header byte size.
pub const HEADER_SIZE: usize = 128;
/// Fixed section descriptor byte size.
pub const SECTION_DESC_SIZE: usize = 56;
/// Maximum parallel worker threads used for hashing and reading checkpoint sections.
const MAX_CHECKPOINT_WORKERS: usize = 8;

/// Logical section tag stored in each [`SectionDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SectionKind {
    LaneMeta = 1,
    WalShard = 2,
    OrderedShard = 3,
    HotShard = 4,
    AuxMeta = 5,
}

impl SectionKind {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::LaneMeta),
            2 => Some(Self::WalShard),
            3 => Some(Self::OrderedShard),
            4 => Some(Self::HotShard),
            5 => Some(Self::AuxMeta),
            _ => None,
        }
    }
}

/// Configuration metadata validated before trusting any checkpoint payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointMeta {
    pub num_lanes: u32,
    pub shard_count: u32,
    pub decay_half_life_bits: u64,
    pub last_tick_ns: u64,
    pub total_live_keys: u64,
}

/// Parsed 128-byte checkpoint header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointHeader {
    pub version: u32,
    pub flags: u32,
    pub meta: CheckpointMeta,
    pub section_count: u32,
    pub header_crc32c: u32,
    pub master_blake3: [u8; 32],
    pub file_total_len: u64,
}

/// Parsed 56-byte section descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionDesc {
    pub kind: SectionKind,
    pub id: u32,
    pub offset: u64,
    pub len: u64,
    pub blake3: [u8; 32],
}

/// Serialized section payload handed to [`save_checkpoint_atomic`].
pub struct SectionBlob {
    pub kind: SectionKind,
    pub id: u32,
    pub data: Vec<u8>,
}

/// Per-lane WAL cursor and parity anchor persisted inside a `LaneMeta` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneCheckpointMeta {
    pub lane_id: u16,
    pub durable_lsn: u64,
    pub chain_hash: u64,
    pub frame_count: u64,
    /// Exact frame index holding the last sealed frame (valid when `frame_count > 0`).
    pub anchor_pos: u64,
    /// LSN of the anchor frame (valid when `frame_count > 0`).
    pub anchor_lsn: u64,
    /// CRC32C of the anchor frame (valid when `frame_count > 0`).
    pub anchor_crc: u32,
    /// Incomplete trailing parity stripe frames (`0..PARITY_STRIPE_K` frames).
    pub partial_stripe: Vec<[u8; FRAME_SIZE]>,
    /// Active delete tombstones owned by this lane's `LaneFront`.
    pub tombstones: Vec<(Vec<u8>, WalRecord)>,
    /// Optional cold-extent anchor `(generation, data_frames)` for this lane.
    /// `None` only when decoding legacy checkpoints written before this field existed.
    pub cold_meta: Option<(u64, u64)>,
}

impl LaneCheckpointMeta {
    /// Encodes this lane metadata into `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.lane_id.to_le_bytes());
        out.extend_from_slice(&self.durable_lsn.to_le_bytes());
        out.extend_from_slice(&self.chain_hash.to_le_bytes());
        out.extend_from_slice(&self.frame_count.to_le_bytes());
        out.extend_from_slice(&self.anchor_pos.to_le_bytes());
        out.extend_from_slice(&self.anchor_lsn.to_le_bytes());
        out.extend_from_slice(&self.anchor_crc.to_le_bytes());
        out.extend_from_slice(&(self.partial_stripe.len() as u32).to_le_bytes());
        for frame in &self.partial_stripe {
            out.extend_from_slice(frame);
        }
        out.extend_from_slice(&(self.tombstones.len() as u32).to_le_bytes());
        for (key, rec) in &self.tombstones {
            out.extend_from_slice(&(key.len() as u32).to_le_bytes());
            out.extend_from_slice(key);
            let enc_len = rec.encoded_len() as u32;
            out.extend_from_slice(&enc_len.to_le_bytes());
            rec.encode_into(out);
        }
        if let Some((cold_gen, cold_frames)) = self.cold_meta {
            out.extend_from_slice(&cold_gen.to_le_bytes());
            out.extend_from_slice(&cold_frames.to_le_bytes());
        }
    }

    /// Decodes a [`LaneCheckpointMeta`] from the exact byte slice `buf`.
    pub fn decode_exact(buf: &[u8]) -> Option<Self> {
        let mut c = 0usize;
        let read_u16 = |c: &mut usize| -> Option<u16> {
            let s = buf.get(*c..*c + 2)?;
            *c += 2;
            Some(u16::from_le_bytes(s.try_into().ok()?))
        };
        let read_u32 = |c: &mut usize| -> Option<u32> {
            let s = buf.get(*c..*c + 4)?;
            *c += 4;
            Some(u32::from_le_bytes(s.try_into().ok()?))
        };
        let read_u64 = |c: &mut usize| -> Option<u64> {
            let s = buf.get(*c..*c + 8)?;
            *c += 8;
            Some(u64::from_le_bytes(s.try_into().ok()?))
        };

        let lane_id = read_u16(&mut c)?;
        let durable_lsn = read_u64(&mut c)?;
        let chain_hash = read_u64(&mut c)?;
        let frame_count = read_u64(&mut c)?;
        let anchor_pos = read_u64(&mut c)?;
        let anchor_lsn = read_u64(&mut c)?;
        let anchor_crc = read_u32(&mut c)?;

        let partial_len = read_u32(&mut c)? as usize;
        if partial_len >= PARITY_STRIPE_K {
            return None;
        }
        let mut partial_stripe = Vec::with_capacity(partial_len);
        for _ in 0..partial_len {
            let frame_slice = buf.get(c..c.checked_add(FRAME_SIZE)?)?;
            let mut frame = [0u8; FRAME_SIZE];
            frame.copy_from_slice(frame_slice);
            partial_stripe.push(frame);
            c += FRAME_SIZE;
        }

        let tomb_len = read_u32(&mut c)? as usize;
        let remaining = buf.len().saturating_sub(c);
        let mut tombstones = Vec::with_capacity(tomb_len.min(remaining / 8));
        for _ in 0..tomb_len {
            let klen = read_u32(&mut c)? as usize;
            let key = buf.get(c..c.checked_add(klen)?)?.to_vec();
            c += klen;
            let rlen = read_u32(&mut c)? as usize;
            let rslice = buf.get(c..c.checked_add(rlen)?)?;
            let (rec, used) = WalRecord::decode_from(rslice)?;
            if used != rlen {
                return None;
            }
            c += rlen;
            tombstones.push((key, rec));
        }
        let cold_meta = if c == buf.len() {
            None
        } else if c.checked_add(16) == Some(buf.len()) {
            let cold_gen = read_u64(&mut c)?;
            let cold_frames = read_u64(&mut c)?;
            Some((cold_gen, cold_frames))
        } else {
            return None;
        };
        if frame_count > 0 && anchor_pos >= frame_count {
            return None;
        }
        Some(Self {
            lane_id,
            durable_lsn,
            chain_hash,
            frame_count,
            anchor_pos,
            anchor_lsn,
            anchor_crc,
            partial_stripe,
            tombstones,
            cold_meta,
        })
    }
}

/// Verified checkpoint payload loaded from disk.
pub struct LoadedCheckpoint {
    pub header: CheckpointHeader,
    pub lanes: Vec<LaneCheckpointMeta>,
    pub sections: Vec<SectionBlob>,
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

fn encode_section_table(descs: &[SectionDesc]) -> Vec<u8> {
    let mut out = Vec::with_capacity(descs.len() * SECTION_DESC_SIZE);
    for d in descs {
        out.extend_from_slice(&(d.kind as u32).to_le_bytes());
        out.extend_from_slice(&d.id.to_le_bytes());
        out.extend_from_slice(&d.offset.to_le_bytes());
        out.extend_from_slice(&d.len.to_le_bytes());
        out.extend_from_slice(&d.blake3);
    }
    out
}

fn decode_section_table(buf: &[u8], expected_count: usize) -> Option<Vec<SectionDesc>> {
    if buf.len() != expected_count.checked_mul(SECTION_DESC_SIZE)? {
        return None;
    }
    let mut out = Vec::with_capacity(expected_count);
    for chunk in buf.as_chunks::<SECTION_DESC_SIZE>().0 {
        let kind = SectionKind::from_u32(u32::from_le_bytes(chunk[0..4].try_into().ok()?))?;
        let id = u32::from_le_bytes(chunk[4..8].try_into().ok()?);
        let offset = u64::from_le_bytes(chunk[8..16].try_into().ok()?);
        let len = u64::from_le_bytes(chunk[16..24].try_into().ok()?);
        let blake3: [u8; 32] = chunk[24..56].try_into().ok()?;
        out.push(SectionDesc {
            kind,
            id,
            offset,
            len,
            blake3,
        });
    }
    Some(out)
}

fn compute_master_blake3(hdr_bytes: &[u8; HEADER_SIZE], table_bytes: &[u8], descs: &[SectionDesc]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&hdr_bytes[0..56]);
    hasher.update(&hdr_bytes[88..128]);
    hasher.update(table_bytes);
    for d in descs {
        hasher.update(&d.blake3);
    }
    *hasher.finalize().as_bytes()
}

fn encode_header(
    meta: CheckpointMeta,
    section_count: u32,
    file_total_len: u64,
    table_bytes: &[u8],
    descs: &[SectionDesc],
) -> [u8; HEADER_SIZE] {
    let mut hdr = [0u8; HEADER_SIZE];
    hdr[0..8].copy_from_slice(CHECKPOINT_MAGIC);
    hdr[8..12].copy_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
    hdr[16..20].copy_from_slice(&meta.num_lanes.to_le_bytes());
    hdr[20..24].copy_from_slice(&meta.shard_count.to_le_bytes());
    hdr[24..32].copy_from_slice(&meta.decay_half_life_bits.to_le_bytes());
    hdr[32..40].copy_from_slice(&meta.last_tick_ns.to_le_bytes());
    hdr[40..48].copy_from_slice(&meta.total_live_keys.to_le_bytes());
    hdr[48..52].copy_from_slice(&section_count.to_le_bytes());
    let crc = fast_crc32(&hdr[0..52]);
    hdr[52..56].copy_from_slice(&crc.to_le_bytes());
    hdr[88..96].copy_from_slice(&file_total_len.to_le_bytes());
    let master = compute_master_blake3(&hdr, table_bytes, descs);
    hdr[56..88].copy_from_slice(&master);
    hdr
}

fn decode_header(hdr: &[u8; HEADER_SIZE]) -> Option<CheckpointHeader> {
    if &hdr[0..8] != CHECKPOINT_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().ok()?);
    if !(1..=CHECKPOINT_VERSION).contains(&version) {
        return None;
    }
    let flags = u32::from_le_bytes(hdr[12..16].try_into().ok()?);
    if flags != 0 {
        return None;
    }
    let stored_crc = u32::from_le_bytes(hdr[52..56].try_into().ok()?);
    if fast_crc32(&hdr[0..52]) != stored_crc {
        return None;
    }
    let meta = CheckpointMeta {
        num_lanes: u32::from_le_bytes(hdr[16..20].try_into().ok()?),
        shard_count: u32::from_le_bytes(hdr[20..24].try_into().ok()?),
        decay_half_life_bits: u64::from_le_bytes(hdr[24..32].try_into().ok()?),
        last_tick_ns: u64::from_le_bytes(hdr[32..40].try_into().ok()?),
        total_live_keys: u64::from_le_bytes(hdr[40..48].try_into().ok()?),
    };
    let section_count = u32::from_le_bytes(hdr[48..52].try_into().ok()?);
    let master_blake3: [u8; 32] = hdr[56..88].try_into().ok()?;
    let file_total_len = u64::from_le_bytes(hdr[88..96].try_into().ok()?);
    Some(CheckpointHeader {
        version,
        flags,
        meta,
        section_count,
        header_crc32c: stored_crc,
        master_blake3,
        file_total_len,
    })
}

fn hash_sections_parallel(sections: &[SectionBlob]) -> Vec<[u8; 32]> {
    let total_bytes: usize = sections.iter().map(|s| s.data.len()).sum();
    if sections.len() <= 1 || total_bytes < 256 * 1024 {
        return sections
            .iter()
            .map(|s| *blake3::hash(&s.data).as_bytes())
            .collect();
    }
    let workers = sections.len().min(MAX_CHECKPOINT_WORKERS);
    let chunk = sections.len().div_ceil(workers);
    thread::scope(|scope| {
        let handles: Vec<_> = sections
            .chunks(chunk)
            .map(|tile| {
                scope.spawn(move || {
                    tile.iter()
                        .map(|s| *blake3::hash(&s.data).as_bytes())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// Keeps checkpoints with records that a purge removed out of a store's directory. The one that is
/// there may have been taken before that, and so may one that is about to be written.
///
/// Shared by all that write checkpoints into the same directory. Lives as long as the store is open.
pub(crate) struct CheckpointGate {
    dir: PathBuf,
    /// By lane, the generation of its cold data at the last purge. Locked while a checkpoint is
    /// written.
    oldest: Mutex<Vec<u64>>,
}

static GATES: Mutex<Vec<Weak<CheckpointGate>>> = Mutex::new(Vec::new());

impl CheckpointGate {
    pub(crate) fn of(dir: &Path, num_lanes: usize) -> Arc<Self> {
        Self::find(dir).unwrap_or_else(|| {
            let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
            let gate = Arc::new(Self { dir, oldest: Mutex::new(vec![0; num_lanes]) });
            GATES.lock().unwrap().push(Arc::downgrade(&gate));
            gate
        })
    }

    fn find(dir: &Path) -> Option<Arc<Self>> {
        let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        let mut gates = GATES.lock().unwrap();
        gates.retain(|gate| gate.strong_count() > 0);
        gates.iter().filter_map(Weak::upgrade).find(|gate| gate.dir == dir)
    }

    /// Removes the checkpoint if it is older than the cold data of a lane, and what is left of one
    /// that was never finished. From now on none that is older can get there. `generations` are
    /// those of all lanes. Returns whether the directory has to be synced.
    ///
    /// A lane without a delete that is still to be erased has not had one since its cold data last
    /// changed. So a checkpoint as new as that has nothing of what was deleted.
    pub(crate) fn drop_older(&self, generations: Vec<u64>) -> io::Result<bool> {
        let mut oldest = self.oldest.lock().unwrap();
        let path = self.dir.join(CHECKPOINT_FILENAME);
        let old = !is_as_new_as(&path, &generations);
        *oldest = generations;
        let mut removed = false;
        for path in [Some(self.dir.join(CHECKPOINT_TMP_FILENAME)), old.then_some(path)] {
            let Some(path) = path else { continue };
            match std::fs::remove_file(path) {
                Ok(()) => removed = true,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        Ok(removed)
    }
}

/// Whether none of the lanes in the checkpoint at `path` has older cold data than `generations`.
fn is_as_new_as(path: &Path, generations: &[u64]) -> bool {
    let lanes = || -> Option<Vec<LaneCheckpointMeta>> {
        let file = File::open(path).ok()?;
        let mut hdr = [0u8; HEADER_SIZE];
        file.read_exact_at(&mut hdr, 0).ok()?;
        let count = decode_header(&hdr)?.section_count as usize;
        let mut table = vec![0u8; count.checked_mul(SECTION_DESC_SIZE)?];
        file.read_exact_at(&mut table, HEADER_SIZE as u64).ok()?;
        let table = decode_section_table(&table, count)?;
        table
            .iter()
            .filter(|desc| desc.kind == SectionKind::LaneMeta)
            .map(|desc| LaneCheckpointMeta::decode_exact(&read_and_verify_section(&file, desc)?.data))
            .collect()
    };
    lanes().is_some_and(|lanes| {
        (0..).zip(generations).all(|(id, &oldest)| {
            let lane = lanes.iter().find(|lane| lane.lane_id == id);
            lane.and_then(|lane| lane.cold_meta).is_some_and(|(generation, _)| generation >= oldest)
        })
    })
}

/// Atomically writes a versioned, BLAKE3 + CRC32C-verified checkpoint to `dir/kiban_omega.ckpt`:
/// `write temp -> fsync -> atomic rename -> fsync dir`.
///
/// Returns the exact total checkpoint file size in bytes, or 0 if a lane was purged since the
/// checkpoint was taken: it has records then that must not come back, and would not fit anyway.
pub fn save_checkpoint_atomic(
    dir: &Path,
    meta: CheckpointMeta,
    sections: &[SectionBlob],
) -> io::Result<u64> {
    let gate = CheckpointGate::find(dir);
    // Until the file is in place, or no purge would find it.
    let oldest = gate.as_ref().map(|gate| gate.oldest.lock().unwrap());
    if let Some(oldest) = oldest.as_ref() {
        let purged_since = |sec: &SectionBlob| {
            sec.kind == SectionKind::LaneMeta
                && LaneCheckpointMeta::decode_exact(&sec.data).is_some_and(|lane| {
                    let generation = lane.cold_meta.map_or(0, |(generation, _)| generation);
                    oldest.get(lane.lane_id as usize).is_some_and(|&oldest| generation < oldest)
                })
        };
        if sections.iter().any(purged_since) {
            return Ok(0);
        }
    }

    let hashes = hash_sections_parallel(sections);
    let table_len = (sections.len() as u64)
        .checked_mul(SECTION_DESC_SIZE as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "section table overflow"))?;
    let mut cursor = (HEADER_SIZE as u64)
        .checked_add(table_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "checkpoint header overflow"))?;

    let mut descs = Vec::with_capacity(sections.len());
    for (sec, hash) in sections.iter().zip(hashes) {
        let len = sec.data.len() as u64;
        descs.push(SectionDesc {
            kind: sec.kind,
            id: sec.id,
            offset: cursor,
            len,
            blake3: hash,
        });
        cursor = cursor
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "checkpoint size overflow"))?;
    }
    let total_len = cursor;
    let table_bytes = encode_section_table(&descs);
    let header_bytes = encode_header(meta, sections.len() as u32, total_len, &table_bytes, &descs);

    let tmp_path = dir.join(CHECKPOINT_TMP_FILENAME);
    let final_path = dir.join(CHECKPOINT_FILENAME);
    let write_res: io::Result<()> = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        file.set_len(total_len)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header_bytes)?;
        file.write_all(&table_bytes)?;
        for sec in sections {
            if !sec.data.is_empty() {
                file.write_all(&sec.data)?;
            }
        }
        file.sync_all()
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    sync_dir(dir)?;
    Ok(total_len)
}

/// Validates that `lane`'s on-disk WAL matches the checkpoint's exact sealed anchor frame.
///
/// Reads at most one 4 KiB frame per lane. Returns `false` if the WAL was truncated,
/// replaced by compaction without updating the checkpoint, or has a mismatched anchor CRC/LSN/chain.
pub fn verify_lane_anchor<B: StorageBackend>(backend: &B, meta: &LaneCheckpointMeta) -> bool {
    if backend.has_sealed_hot_segment(meta.lane_id).unwrap_or(true) {
        return false;
    }
    let cur_cold = match backend.cold_version(meta.lane_id) {
        Ok(m) => m,
        Err(_) => return false,
    };
    match meta.cold_meta {
        Some((exp_gen, exp_frames)) => {
            if cur_cold.unwrap_or((0, 0)) != (exp_gen, exp_frames) {
                return false;
            }
        }
        None => {
            // Backward compatibility with checkpoints written before `cold_meta` existed:
            // when the active hot WAL is empty and a cold extent exists, fall back to full
            // replay because we cannot prove compaction did not advance the cold extent.
            if meta.frame_count == 0 && cur_cold.is_some() {
                return false;
            }
        }
    }
    let Ok(cur_frames) = backend.lane_frame_count(meta.lane_id) else {
        return false;
    };
    if cur_frames < meta.frame_count {
        return false;
    }
    if meta.frame_count == 0 {
        return true;
    }
    let mut frame = [0u8; FRAME_SIZE];
    match backend.read_frame(meta.lane_id, meta.anchor_pos, &mut frame) {
        Ok(true) => {}
        _ => return false,
    }
    let magic = u32::from_le_bytes(frame[0..4].try_into().unwrap());
    if magic != 0x4B57_414C {
        return false;
    }
    let stored_crc = u32::from_le_bytes(frame[44..48].try_into().unwrap());
    if stored_crc != meta.anchor_crc || compute_frame_crc(&frame) != stored_crc {
        return false;
    }
    let lane_id = u16::from_le_bytes([frame[4], frame[5]]);
    let lsn = u64::from_le_bytes(frame[8..16].try_into().unwrap());
    let prev_hash = u64::from_le_bytes(frame[24..32].try_into().unwrap());
    let used_bytes = u32::from_le_bytes(frame[36..40].try_into().unwrap()) as usize;
    if lane_id != meta.lane_id || lsn != meta.anchor_lsn || used_bytes > FRAME_SIZE - FRAME_HEADER_LEN {
        return false;
    }
    chain_hash(prev_hash, lane_id, lsn, stored_crc) == meta.chain_hash
}

fn read_and_verify_section(file: &File, desc: &SectionDesc) -> Option<SectionBlob> {
    let len = usize::try_from(desc.len).ok()?;
    let mut data = vec![0u8; len];
    if len > 0 {
        file.read_exact_at(&mut data, desc.offset).ok()?;
    }
    if *blake3::hash(&data).as_bytes() != desc.blake3 {
        return None;
    }
    Some(SectionBlob {
        kind: desc.kind,
        id: desc.id,
        data,
    })
}

fn read_and_verify_sections_parallel(file: &File, descs: &[SectionDesc]) -> Option<Vec<SectionBlob>> {
    if descs.is_empty() {
        return Some(Vec::new());
    }
    let total_bytes: u64 = descs.iter().map(|d| d.len).sum();
    if descs.len() == 1 || total_bytes < 256 * 1024 {
        let mut out = Vec::with_capacity(descs.len());
        for d in descs {
            out.push(read_and_verify_section(file, d)?);
        }
        return Some(out);
    }
    // Balance workers by section count (bounded to 8 threads) so large ordered/WAL
    // shards stream concurrently via lock-free positional `pread`.
    let workers = descs.len().min(MAX_CHECKPOINT_WORKERS);
    let mut buckets: Vec<Vec<(usize, SectionDesc)>> = (0..workers).map(|_| Vec::new()).collect();
    // Greedy longest-processing-time assignment keeps all workers equally busy.
    let mut order: Vec<(usize, &SectionDesc)> = descs.iter().enumerate().collect();
    order.sort_by_key(|&(_, d)| std::cmp::Reverse(d.len));
    let mut load = vec![0u64; workers];
    for (orig_idx, d) in order {
        let (target, _) = load
            .iter()
            .enumerate()
            .min_by_key(|&(_, &l)| l)
            .unwrap();
        load[target] += d.len;
        buckets[target].push((orig_idx, *d));
    }
    let mut results: Vec<Option<SectionBlob>> = (0..descs.len()).map(|_| None).collect();
    let ok = thread::scope(|scope| {
        let handles: Vec<_> = buckets
            .into_iter()
            .filter(|b| !b.is_empty())
            .map(|bucket| {
                scope.spawn(move || {
                    let mut local = Vec::with_capacity(bucket.len());
                    for (idx, desc) in bucket {
                        let blob = read_and_verify_section(file, &desc)?;
                        local.push((idx, blob));
                    }
                    Some(local)
                })
            })
            .collect();
        let mut all_ok = true;
        for h in handles {
            match h.join().unwrap() {
                Some(items) => {
                    for (idx, blob) in items {
                        results[idx] = Some(blob);
                    }
                }
                None => all_ok = false,
            }
        }
        all_ok
    });
    if !ok {
        return None;
    }
    results.into_iter().collect()
}

/// Opens, verifies, and parallel-loads `dir/kiban_omega.ckpt`.
///
/// Returns `Ok(None)` (never panicking) whenever the checkpoint is missing, truncated,
/// corrupted, fails CRC32C/BLAKE3 verification, has mismatched engine parameters, or
/// fails the caller-supplied `verify_lanes` anchor check against the live WAL.
pub fn load_checkpoint_verified<F>(
    dir: &Path,
    expected_num_lanes: u32,
    expected_shard_count: u32,
    expected_decay_half_life_bits: u64,
    verify_lanes: F,
) -> Option<LoadedCheckpoint>
where
    F: FnOnce(&[LaneCheckpointMeta]) -> bool,
{
    let path = dir.join(CHECKPOINT_FILENAME);
    let file = File::open(&path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len < HEADER_SIZE as u64 {
        return None;
    }

    let mut hdr_bytes = [0u8; HEADER_SIZE];
    file.read_exact_at(&mut hdr_bytes, 0).ok()?;
    let header = decode_header(&hdr_bytes)?;
    if header.file_total_len != file_len {
        return None;
    }
    if header.meta.num_lanes != expected_num_lanes
        || header.meta.shard_count != expected_shard_count
        || header.meta.decay_half_life_bits != expected_decay_half_life_bits
    {
        return None;
    }

    let section_count = header.section_count as usize;
    let table_len = section_count.checked_mul(SECTION_DESC_SIZE)?;
    let data_start = (HEADER_SIZE as u64).checked_add(table_len as u64)?;
    if data_start > file_len {
        return None;
    }

    let mut table_bytes = vec![0u8; table_len];
    if table_len > 0 {
        file.read_exact_at(&mut table_bytes, HEADER_SIZE as u64).ok()?;
    }
    let descs = decode_section_table(&table_bytes, section_count)?;

    // Validate master BLAKE3 over header + section table + all per-section digests.
    if compute_master_blake3(&hdr_bytes, &table_bytes, &descs) != header.master_blake3 {
        return None;
    }

    // Validate every section fits strictly within `[data_start..file_len]` with no overlap.
    let mut cursor = data_start;
    for d in &descs {
        if d.offset != cursor {
            return None;
        }
        cursor = cursor.checked_add(d.len)?;
        if cursor > file_len {
            return None;
        }
    }
    if cursor != file_len {
        return None;
    }

    // Phase 1: verify LaneMeta sections and live WAL anchors BEFORE loading heavy payloads.
    let mut lane_descs = Vec::with_capacity(expected_num_lanes as usize);
    let mut body_descs = Vec::with_capacity(descs.len());
    for d in descs {
        if d.kind == SectionKind::LaneMeta {
            lane_descs.push(d);
        } else {
            body_descs.push(d);
        }
    }
    if lane_descs.len() != expected_num_lanes as usize {
        return None;
    }
    let lane_blobs = read_and_verify_sections_parallel(&file, &lane_descs)?;
    let mut lanes = Vec::with_capacity(lane_blobs.len());
    for blob in lane_blobs {
        let meta = LaneCheckpointMeta::decode_exact(&blob.data)?;
        if meta.lane_id as u32 != blob.id {
            return None;
        }
        lanes.push(meta);
    }
    lanes.sort_by_key(|l| l.lane_id);
    for (idx, l) in lanes.iter().enumerate() {
        if l.lane_id as usize != idx {
            return None;
        }
    }
    if !verify_lanes(&lanes) {
        return None;
    }

    // Phase 2: parallel pread + BLAKE3 verification of all shard payloads.
    let sections = read_and_verify_sections_parallel(&file, &body_descs)?;
    Some(LoadedCheckpoint {
        header,
        lanes,
        sections,
    })
}

/// Removes any leftover checkpoint file (helper for tests/maintenance).
pub fn remove_checkpoint(dir: &Path) -> io::Result<()> {
    let path = dir.join(CHECKPOINT_FILENAME);
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One that was taken before a purge of any lane must not get into the directory after it.
    #[test]
    fn checkpoints_older_than_a_purge_are_dropped_and_never_written() {
        let dir = std::env::temp_dir().join(format!("kiban_gate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (path, tmp) = (dir.join(CHECKPOINT_FILENAME), dir.join(CHECKPOINT_TMP_FILENAME));
        let save = |generations: [u64; 2]| {
            let sections: Vec<_> = (0..)
                .zip(generations)
                .map(|(lane_id, generation)| {
                    let lane = LaneCheckpointMeta {
                        lane_id,
                        durable_lsn: 0,
                        chain_hash: 0,
                        frame_count: 0,
                        anchor_pos: 0,
                        anchor_lsn: 0,
                        anchor_crc: 0,
                        partial_stripe: Vec::new(),
                        tombstones: Vec::new(),
                        cold_meta: Some((generation, 0)),
                    };
                    let mut data = Vec::new();
                    lane.encode_into(&mut data);
                    SectionBlob { kind: SectionKind::LaneMeta, id: lane_id.into(), data }
                })
                .collect();
            let meta = CheckpointMeta {
                num_lanes: 2,
                shard_count: 1,
                decay_half_life_bits: 0,
                last_tick_ns: 0,
                total_live_keys: 0,
            };
            save_checkpoint_atomic(&dir, meta, &sections).unwrap() > 0
        };

        let gate = CheckpointGate::of(&dir, 2);
        assert!(save([1, 1]) && path.exists());
        std::fs::write(&tmp, "unfinished").unwrap();
        assert!(gate.drop_older(vec![1, 1]).unwrap());
        assert!(path.exists() && !tmp.exists(), "only the unfinished one goes");
        assert!(!gate.drop_older(vec![1, 1]).unwrap());
        assert!(gate.drop_older(vec![1, 2]).unwrap());
        assert!(!path.exists());
        assert!(!save([1, 1]) && !save([2, 1]) && !path.exists(), "taken before the purge");
        assert!(save([1, 2]) && path.exists());
        std::fs::write(&path, "not a checkpoint").unwrap();
        assert!(gate.drop_older(vec![1, 2]).unwrap() && !path.exists());

        // Another store may be in the directory by the time that this one is closed.
        drop(gate);
        assert!(save([0, 0]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lane_checkpoint_meta_rejects_untrusted_tombstone_count() {
        // Fuzzer reproducer for the unbounded tombstones allocation (selector stripped).
        let mut body = vec![0u8; 173];
        body[11..18].fill(0xff);
        body[18] = 0x6b;
        body[53] = 0xd2;
        body[151] = 0x02;
        assert_eq!(LaneCheckpointMeta::decode_exact(&body), None);
    }
}

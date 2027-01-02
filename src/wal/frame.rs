//! Fixed 4 KiB WAL frame encoding, CRC32C verification, running hash chain,
//! and record serialization.

use crate::algebra::HlcStamp;
use crate::hardware::FormatBlock;
use crate::manifold::{MemoryId, fast_crc32};

/// Size of a WAL frame. It is part of the file format, whatever the page size of the machine is,
/// and must never change.
pub const FRAME_SIZE: usize = FormatBlock::WAL_FRAME.bytes();
const _: () = assert!(FRAME_SIZE == 4096);
/// Fixed 48-byte frame header.
pub const FRAME_HEADER_LEN: usize = 48;
/// Maximum payload bytes inside a single 4 KiB frame.
pub const FRAME_MAX_PAYLOAD: usize = FRAME_SIZE - FRAME_HEADER_LEN;
/// Maximum serialized byte length of a single WAL record (16 MiB).
pub const MAX_RECORD_BYTES: usize = 16 * 1024 * 1024;
/// Header bytes inside a multi-frame large-record chunk (`[total_len: u32, chunk_offset: u32]`).
pub const LARGE_CHUNK_HEADER_LEN: usize = 8;
/// Maximum raw record bytes carried per multi-frame continuation chunk.
pub const LARGE_CHUNK_MAX_DATA: usize = FRAME_MAX_PAYLOAD - LARGE_CHUNK_HEADER_LEN;
/// Number of data frames per `GF(2^8)` parity stripe (A1c).
pub const PARITY_STRIPE_K: usize = 4;

const FRAME_MAGIC: u32 = 0x4B57_414C; // "KWAL"
/// Standard data frame containing one or more complete `WalRecord`s.
pub const FLAG_DATA: u16 = 0;
/// First frame of a multi-frame large `WalRecord`.
pub const FLAG_LARGE_START: u16 = 1;
/// Continuation (or final) frame of a multi-frame large `WalRecord`.
pub const FLAG_LARGE_CONT: u16 = 2;

/// Bit of a record's flags, at byte 1: the record after it in the lane's log belongs to it, and
/// without that one it does not count. Set for the text of a memory, whose search record follows.
/// Versions that do not know the bit ignore it.
const RECORD_FLAG_NEEDS_NEXT: u8 = 1 << 4;

/// Sets [`RECORD_FLAG_NEEDS_NEXT`] in an encoded record.
pub(crate) fn set_needs_next(record: &mut [u8]) {
    record[1] |= RECORD_FLAG_NEEDS_NEXT;
}

/// The key of the last record in `frames`, a lane's log up to the last record that is all there,
/// if the record that belongs after it is missing.
///
/// Both are written under one lock with nothing in between, and a crash cuts a log at one point.
/// So only the last record can be without its next.
pub(crate) fn missing_next(frames: &[[u8; FRAME_SIZE]]) -> Option<Vec<u8>> {
    let used = |f: &[u8; FRAME_SIZE]| u32::from_le_bytes(f[36..40].try_into().unwrap()) as usize;
    let flags = |f: &[u8; FRAME_SIZE]| u16::from_le_bytes([f[6], f[7]]);
    let last = frames.last()?;
    let mut rest;
    if flags(last) == FLAG_DATA {
        rest = last.get(FRAME_HEADER_LEN..FRAME_HEADER_LEN + used(last))?;
        for _ in 1..u32::from_le_bytes(last[32..36].try_into().unwrap()) {
            rest = rest.get(record_len(rest)?..)?;
        }
    } else {
        // The key is in the first chunk: those of memories are short.
        let start = frames.iter().rfind(|f| flags(f) == FLAG_LARGE_START)?;
        rest = start.get(FRAME_HEADER_LEN + LARGE_CHUNK_HEADER_LEN..FRAME_HEADER_LEN + used(start))?;
    }
    let field = |at: usize| Some(u16::from_le_bytes(rest.get(at..at + 2)?.try_into().unwrap()) as usize);
    if rest.get(1)? & RECORD_FLAG_NEEDS_NEXT == 0 {
        return None;
    }
    let key = 44 + if rest[1] & (1 << 3) != 0 { 16 } else { 0 } + field(34)?;
    Some(rest.get(key..key + field(36)?)?.to_vec())
}

/// The length of the encoded record that `buf` starts with.
fn record_len(buf: &[u8]) -> Option<usize> {
    let header = buf.get(..44)?;
    let short = |at: usize| u16::from_le_bytes([header[at], header[at + 1]]) as usize;
    let meta = if header[1] & (1 << 3) != 0 { 16 } else { 0 };
    let value = u32::from_le_bytes(header[40..44].try_into().unwrap()) as usize;
    Some(44 + meta + short(34) + short(36) + short(38) + value)
}

/// Operation kind stored inside a WAL record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WalOp {
    Put = 1,
    Delete = 2,
}

/// Self-describing WAL record wired directly to `ValueManifold` and `CrystalRegistry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalRecord {
    pub op: WalOp,
    pub stamp: HlcStamp,
    pub memory_id: MemoryId,
    pub rank_metric: Option<u64>,
    /// Exact `(s0.to_bits(), t0.to_bits())` decay metadata for ranked entries. An erasing
    /// delete keeps the stamp of the record it erases here instead (see [`Self::erases`]).
    pub decay_meta: Option<(u64, u64)>,
    pub prefix: Vec<u8>,
    pub key: Vec<u8>,
    pub field: Option<Vec<u8>>,
    pub value: Vec<u8>,
    /// True if `value` is compressed with A5 `LangCodec` (cold-compacted or `InlineRans`).
    pub compressed: bool,
}

impl WalRecord {
    /// For a delete that must also remove the old payload from disk: the stamp of the record
    /// holding it. Compaction rewrites the cold segment with that stamp when it folds this in.
    #[inline]
    pub fn erases(&self) -> Option<u64> {
        if self.op == WalOp::Delete { self.decay_meta.map(|(stamp, _)| stamp) } else { None }
    }

    /// Serialized byte length of this record inside a WAL frame.
    #[inline]
    pub fn encoded_len(&self) -> usize {
        Self::encoded_len_slices(
            self.decay_meta,
            &self.prefix,
            &self.key,
            self.field.as_deref(),
            &self.value,
        )
    }

    /// Zero-allocation serialized byte length directly from borrowed slices.
    #[inline]
    pub fn encoded_len_slices(
        decay_meta: Option<(u64, u64)>,
        prefix: &[u8],
        key: &[u8],
        field: Option<&[u8]>,
        value: &[u8],
    ) -> usize {
        44usize
            .saturating_add(if decay_meta.is_some() { 16 } else { 0 })
            .saturating_add(prefix.len())
            .saturating_add(key.len())
            .saturating_add(field.map_or(0, <[u8]>::len))
            .saturating_add(value.len())
    }

    /// Validates that record slices fit within wire field widths and `MAX_RECORD_BYTES`
    /// without panicking, returning the serialized byte length on success.
    #[inline]
    pub fn validate_slices(
        decay_meta: Option<(u64, u64)>,
        prefix: &[u8],
        key: &[u8],
        field: Option<&[u8]>,
        value: &[u8],
    ) -> std::io::Result<usize> {
        if prefix.len() > u16::MAX as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("WAL prefix length ({}) exceeds u16::MAX", prefix.len()),
            ));
        }
        if key.len() > u16::MAX as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("WAL key length ({}) exceeds u16::MAX", key.len()),
            ));
        }
        if let Some(f) = field
            && f.len() > u16::MAX as usize
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("WAL field length ({}) exceeds u16::MAX", f.len()),
            ));
        }
        let enc_len = Self::encoded_len_slices(decay_meta, prefix, key, field, value);
        if enc_len > MAX_RECORD_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "WAL record ({enc_len} bytes) exceeds MAX_RECORD_BYTES ({MAX_RECORD_BYTES} bytes)"
                ),
            ));
        }
        Ok(enc_len)
    }

    /// Appends the encoded record to `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        Self::encode_slices_into(
            out,
            self.op,
            self.stamp,
            self.memory_id,
            self.rank_metric,
            self.decay_meta,
            &self.prefix,
            &self.key,
            self.field.as_deref(),
            &self.value,
            self.compressed,
        );
    }

    /// Zero-allocation WAL record serialization directly from borrowed slices into `out`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn encode_slices_into(
        out: &mut Vec<u8>,
        op: WalOp,
        stamp: HlcStamp,
        memory_id: MemoryId,
        rank_metric: Option<u64>,
        decay_meta: Option<(u64, u64)>,
        prefix: &[u8],
        key: &[u8],
        field: Option<&[u8]>,
        value: &[u8],
        compressed: bool,
    ) {
        let mut flags = 0u8;
        if rank_metric.is_some() {
            flags |= 1 << 0;
        }
        if field.is_some() {
            flags |= 1 << 1;
        }
        if compressed {
            flags |= 1 << 2;
        }
        if decay_meta.is_some() {
            flags |= 1 << 3;
        }
        let mut header = [0u8; 44];
        header[0] = op as u8;
        header[1] = flags;
        header[2..10].copy_from_slice(&stamp.as_u64().to_le_bytes());
        header[10..26].copy_from_slice(&memory_id.to_le_bytes());
        header[26..34].copy_from_slice(&rank_metric.unwrap_or(0).to_le_bytes());
        header[34..36].copy_from_slice(&(prefix.len() as u16).to_le_bytes());
        header[36..38].copy_from_slice(&(key.len() as u16).to_le_bytes());
        header[38..40].copy_from_slice(&(field.map_or(0, <[u8]>::len) as u16).to_le_bytes());
        header[40..44].copy_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(&header);
        if let Some((s0_bits, t0_bits)) = decay_meta {
            out.extend_from_slice(&s0_bits.to_le_bytes());
            out.extend_from_slice(&t0_bits.to_le_bytes());
        }
        out.extend_from_slice(prefix);
        out.extend_from_slice(key);
        if let Some(f) = field {
            out.extend_from_slice(f);
        }
        out.extend_from_slice(value);
    }

    /// Decodes a single record from `buf`, returning `(record, bytes_consumed)`.
    pub fn decode_from(buf: &[u8]) -> Option<(Self, usize)> {
        if buf.len() < 44 {
            return None;
        }
        let op = match buf[0] {
            1 => WalOp::Put,
            2 => WalOp::Delete,
            _ => return None,
        };
        let flags = buf[1];
        let stamp = HlcStamp::from_u64(u64::from_le_bytes(buf[2..10].try_into().ok()?));
        let memory_id = MemoryId::from_le_bytes(buf[10..26].try_into().ok()?);
        let rank_raw = u64::from_le_bytes(buf[26..34].try_into().ok()?);
        let rank_metric = if (flags & 1) != 0 {
            Some(rank_raw)
        } else {
            None
        };
        let plen = u16::from_le_bytes([buf[34], buf[35]]) as usize;
        let klen = u16::from_le_bytes([buf[36], buf[37]]) as usize;
        let flen = u16::from_le_bytes([buf[38], buf[39]]) as usize;
        let vlen = u32::from_le_bytes(buf[40..44].try_into().ok()?) as usize;
        let has_decay = (flags & (1 << 3)) != 0;
        let meta_len = if has_decay { 16 } else { 0 };

        let total = 44 + meta_len + plen + klen + flen + vlen;
        if buf.len() < total {
            return None;
        }
        let mut c = 44;
        let decay_meta = if has_decay {
            let s0_bits = u64::from_le_bytes(buf[c..c + 8].try_into().ok()?);
            let t0_bits = u64::from_le_bytes(buf[c + 8..c + 16].try_into().ok()?);
            c += 16;
            Some((s0_bits, t0_bits))
        } else {
            None
        };
        let prefix = buf[c..c + plen].to_vec();
        c += plen;
        let key = buf[c..c + klen].to_vec();
        c += klen;
        let field = if (flags & 2) != 0 {
            let f = buf[c..c + flen].to_vec();
            c += flen;
            Some(f)
        } else {
            c += flen;
            None
        };
        let value = buf[c..c + vlen].to_vec();
        let compressed = (flags & (1 << 2)) != 0;

        Some((
            Self {
                op,
                stamp,
                memory_id,
                rank_metric,
                decay_meta,
                prefix,
                key,
                field,
                value,
                compressed,
            },
            total,
        ))
    }
}

/// An encoded record inside a verified frame, read in place.
#[derive(Clone, Copy)]
pub(crate) struct RecordView<'a>(&'a [u8]);

impl<'a> RecordView<'a> {
    /// The record at the start of `buf`, or `None` if it is not all there.
    pub(crate) fn split_first(buf: &'a [u8]) -> Option<(Self, &'a [u8])> {
        if buf.len() < 44 || !matches!(buf[0], 1 | 2) {
            return None;
        }
        let view = Self(buf);
        let total = view.value_at().checked_add(view.u32(40) as usize)?;
        let (record, rest) = buf.split_at_checked(total)?;
        Some((Self(record), rest))
    }

    fn u16(self, at: usize) -> usize {
        u16::from_le_bytes([self.0[at], self.0[at + 1]]) as usize
    }

    fn u32(self, at: usize) -> u32 {
        u32::from_le_bytes(self.0[at..at + 4].try_into().unwrap())
    }

    fn u64(self, at: usize) -> u64 {
        u64::from_le_bytes(self.0[at..at + 8].try_into().unwrap())
    }

    fn has_meta(self) -> bool {
        self.0[1] & (1 << 3) != 0
    }

    fn key_at(self) -> usize {
        44 + if self.has_meta() { 16 } else { 0 } + self.u16(34)
    }

    fn value_at(self) -> usize {
        self.key_at() + self.u16(36) + self.u16(38)
    }

    /// As it is stored. Copying this gives the same record.
    pub(crate) fn bytes(self) -> &'a [u8] {
        self.0
    }

    pub(crate) fn key(self) -> &'a [u8] {
        let at = self.key_at();
        &self.0[at..at + self.u16(36)]
    }

    pub(crate) fn stamp(self) -> HlcStamp {
        HlcStamp::from_u64(self.u64(2))
    }

    pub(crate) fn is_put(self) -> bool {
        self.0[0] == WalOp::Put as u8
    }

    pub(crate) fn is_compressed(self) -> bool {
        self.0[1] & (1 << 2) != 0
    }

    /// See [`WalRecord::erases`].
    pub(crate) fn erases(self) -> Option<u64> {
        (!self.is_put() && self.has_meta()).then(|| self.u64(44))
    }

    pub(crate) fn decode(self) -> WalRecord {
        WalRecord::decode_from(self.0).expect("a view is of a whole record").0
    }
}

/// Decoded header of a verified 4 KiB WAL frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub lane_id: u16,
    pub flags: u16,
    pub lsn: u64,
    pub max_stamp: HlcStamp,
    pub prev_chain_hash: u64,
    pub record_count: u32,
    pub used_bytes: u32,
    pub stripe_id: u32,
    pub frame_crc: u32,
}

/// Set in the `stripe_id` of a frame that says what was durable when it was written. Stripe
/// numbers never get that high: the log would have 32 TiB.
const KNOWS_DURABLE: u32 = 1 << 31;

/// What the log writes as `stripe_id`: `durable`, the position of the last record that an
/// `fdatasync` of this file had covered before frame `lsn` was written, as frame number << 16 |
/// records. 15 bits are for how many frames back that is, 16 for the records.
///
/// Without it a damaged frame looks like the torn end of the log. Nothing but recovery reads it,
/// and builds from before ignore it. `stripe` is for when there is nothing to say.
pub(crate) fn durable_mark(lsn: u64, durable: Option<u64>, stripe: u32) -> u32 {
    let Some(durable) = durable else { return stripe };
    match lsn.checked_sub(durable >> 16) {
        Some(back) if back < 1 << 15 => KNOWS_DURABLE | (back as u32) << 16 | (durable & 0xffff) as u32,
        _ => stripe,
    }
}

impl FrameHeader {
    /// See [`durable_mark`]. 0 if the frame does not say.
    pub(crate) fn durable_before(&self) -> u64 {
        if self.stripe_id & KNOWS_DURABLE == 0 {
            return 0;
        }
        let back = (self.stripe_id & !KNOWS_DURABLE) >> 16;
        self.lsn.saturating_sub(back as u64) << 16 | (self.stripe_id & 0xffff) as u64
    }
}

/// CRC32C over the frame with the stored checksum field treated as zero.
#[inline]
pub fn compute_frame_crc(frame: &[u8; FRAME_SIZE]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if crate::manifold::memory_id::crc32c_backend() == crate::simd::SimdTier::Sse42 {
        // SAFETY: runtime feature detection guards every CRC instruction.
        return unsafe { parallel_frame_crc(frame) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::manifold::memory_id::crc32c_backend() == crate::simd::SimdTier::ArmCrc {
        // SAFETY: runtime feature detection guards every CRC instruction.
        return unsafe { parallel_frame_crc(frame) };
    }
    let mut tmp = *frame;
    tmp[44..48].fill(0);
    fast_crc32(&tmp)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn frame_crc_shift_tables() -> &'static [[[u32; 256]; 4]; 3] {
    use std::sync::LazyLock;
    static SHIFT: LazyLock<[[[u32; 256]; 4]; 3]> = LazyLock::new(|| {
        std::array::from_fn(|stream| {
            std::array::from_fn(|byte| {
                let mut row = [0; 256];
                for bit in 0..8 {
                    let rem = crate::integrity::crc32c_combine(
                        1 << (8 * byte + bit),
                        0,
                        (3 - stream) * 1024,
                    );
                    for i in 0..1 << bit {
                        row[i + (1 << bit)] = row[i] ^ rem;
                    }
                }
                row
            })
        })
    });
    &SHIFT
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn frame_crc_fold(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let mut result = d;
    for (tables, rem) in frame_crc_shift_tables().iter().zip([a, b, c]) {
        for (table, byte) in tables.iter().zip(rem.to_le_bytes()) {
            result ^= table[byte as usize];
        }
    }
    !result
}

// A register-dependent CRC chain stalls on instruction latency. Interleave
// four independent 1 KiB streams, then shift each partial remainder by its
// remaining suffix length. Only the first stream carries the initial !0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn parallel_frame_crc(frame: &[u8; FRAME_SIZE]) -> u32 {
    use std::arch::x86_64::_mm_crc32_u64;
    let words = frame.as_chunks::<8>().0;
    let mut a = u32::MAX as u64;
    let (mut b, mut c, mut d) = (0, 0, 0);
    for i in 0..128 {
        let word = u64::from_le_bytes(words[i]);
        a = _mm_crc32_u64(a, if i == 5 { word & 0xffff_ffff } else { word });
        b = _mm_crc32_u64(b, u64::from_le_bytes(words[i + 128]));
        c = _mm_crc32_u64(c, u64::from_le_bytes(words[i + 256]));
        d = _mm_crc32_u64(d, u64::from_le_bytes(words[i + 384]));
    }
    frame_crc_fold(a as u32, b as u32, c as u32, d as u32)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn parallel_frame_crc(frame: &[u8; FRAME_SIZE]) -> u32 {
    use std::arch::aarch64::__crc32cd;
    let words = frame.as_chunks::<8>().0;
    let mut a = u32::MAX;
    let (mut b, mut c, mut d) = (0u32, 0u32, 0u32);
    for i in 0..128 {
        let word = u64::from_le_bytes(words[i]);
        a = __crc32cd(a, if i == 5 { word & 0xffff_ffff } else { word });
        b = __crc32cd(b, u64::from_le_bytes(words[i + 128]));
        c = __crc32cd(c, u64::from_le_bytes(words[i + 256]));
        d = __crc32cd(d, u64::from_le_bytes(words[i + 384]));
    }
    frame_crc_fold(a, b, c, d)
}

/// Computes a 64-bit running chain hash linking frame `lsn` to `prev_chain_hash`.
#[inline]
pub fn chain_hash(prev_hash: u64, lane_id: u16, lsn: u64, frame_crc: u32) -> u64 {
    let mut h = prev_hash ^ ((lane_id as u64) << 48) ^ lsn.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (frame_crc as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Decoded payload of a verified 4 KiB WAL frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedFramePayload {
    /// Normal frame (`FLAG_DATA`) carrying zero or more complete records.
    Records(Vec<WalRecord>),
    /// Chunk of a multi-frame large record (`FLAG_LARGE_START` or `FLAG_LARGE_CONT`).
    LargeChunk {
        is_start: bool,
        total_len: u32,
        chunk_offset: u32,
        data: Vec<u8>,
    },
}

/// Encodes a payload into a self-verifying 4 KiB WAL frame with explicit frame `flags`,
/// returning `(frame_bytes, new_chain_hash)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_frame_with_flags(
    lane_id: u16,
    flags: u16,
    lsn: u64,
    max_stamp: HlcStamp,
    prev_chain_hash: u64,
    record_count: u32,
    stripe_id: u32,
    payload_bytes: &[u8],
) -> ([u8; FRAME_SIZE], u64) {
    assert!(
        payload_bytes.len() <= FRAME_MAX_PAYLOAD,
        "WAL frame payload overflow"
    );
    let mut frame = [0u8; FRAME_SIZE];
    frame[0..4].copy_from_slice(&FRAME_MAGIC.to_le_bytes());
    frame[4..6].copy_from_slice(&lane_id.to_le_bytes());
    frame[6..8].copy_from_slice(&flags.to_le_bytes());
    frame[8..16].copy_from_slice(&lsn.to_le_bytes());
    frame[16..24].copy_from_slice(&max_stamp.as_u64().to_le_bytes());
    frame[24..32].copy_from_slice(&prev_chain_hash.to_le_bytes());
    frame[32..36].copy_from_slice(&record_count.to_le_bytes());
    frame[36..40].copy_from_slice(&(payload_bytes.len() as u32).to_le_bytes());
    frame[40..44].copy_from_slice(&stripe_id.to_le_bytes());
    frame[FRAME_HEADER_LEN..FRAME_HEADER_LEN + payload_bytes.len()].copy_from_slice(payload_bytes);

    let crc = compute_frame_crc(&frame);
    frame[44..48].copy_from_slice(&crc.to_le_bytes());
    let next_hash = chain_hash(prev_chain_hash, lane_id, lsn, crc);
    (frame, next_hash)
}

/// Encodes a batch of records (already serialized in `payload_bytes`) into a
/// self-verifying 4 KiB WAL frame, returning `(frame_bytes, new_chain_hash)`.
pub fn encode_data_frame(
    lane_id: u16,
    lsn: u64,
    max_stamp: HlcStamp,
    prev_chain_hash: u64,
    record_count: u32,
    stripe_id: u32,
    payload_bytes: &[u8],
) -> ([u8; FRAME_SIZE], u64) {
    encode_frame_with_flags(
        lane_id,
        FLAG_DATA,
        lsn,
        max_stamp,
        prev_chain_hash,
        record_count,
        stripe_id,
        payload_bytes,
    )
}

/// Validates and decodes a 4 KiB WAL frame (standard data frame or multi-frame large chunk).
/// Returns `None` if magic, CRC32C, bounds, flags, or record decoding fail (e.g. torn sector).
pub fn decode_frame(frame: &[u8; FRAME_SIZE]) -> Option<(FrameHeader, DecodedFramePayload)> {
    let magic = u32::from_le_bytes(frame[0..4].try_into().ok()?);
    if magic != FRAME_MAGIC {
        return None;
    }
    let stored_crc = u32::from_le_bytes(frame[44..48].try_into().ok()?);
    if compute_frame_crc(frame) != stored_crc {
        return None;
    }

    let hdr = FrameHeader {
        lane_id: u16::from_le_bytes([frame[4], frame[5]]),
        flags: u16::from_le_bytes([frame[6], frame[7]]),
        lsn: u64::from_le_bytes(frame[8..16].try_into().ok()?),
        max_stamp: HlcStamp::from_u64(u64::from_le_bytes(frame[16..24].try_into().ok()?)),
        prev_chain_hash: u64::from_le_bytes(frame[24..32].try_into().ok()?),
        record_count: u32::from_le_bytes(frame[32..36].try_into().ok()?),
        used_bytes: u32::from_le_bytes(frame[36..40].try_into().ok()?),
        stripe_id: u32::from_le_bytes(frame[40..44].try_into().ok()?),
        frame_crc: stored_crc,
    };

    if (hdr.used_bytes as usize) > FRAME_MAX_PAYLOAD {
        return None;
    }

    let payload = &frame[FRAME_HEADER_LEN..FRAME_HEADER_LEN + hdr.used_bytes as usize];
    match hdr.flags {
        FLAG_DATA => {
            if hdr.record_count as usize > payload.len() / 44 {
                return None;
            }
            let mut records = Vec::with_capacity(hdr.record_count as usize);
            let mut cursor = 0usize;
            for _ in 0..hdr.record_count {
                let (rec, used) = WalRecord::decode_from(&payload[cursor..])?;
                records.push(rec);
                cursor += used;
            }
            if cursor != payload.len() {
                return None;
            }
            Some((hdr, DecodedFramePayload::Records(records)))
        }
        FLAG_LARGE_START | FLAG_LARGE_CONT => {
            if payload.len() <= LARGE_CHUNK_HEADER_LEN {
                return None;
            }
            let total_len = u32::from_le_bytes(payload[0..4].try_into().ok()?);
            let chunk_offset = u32::from_le_bytes(payload[4..8].try_into().ok()?);
            let chunk_data = &payload[LARGE_CHUNK_HEADER_LEN..];
            if total_len == 0 || (total_len as usize) > MAX_RECORD_BYTES {
                return None;
            }
            let is_start = hdr.flags == FLAG_LARGE_START;
            if is_start && chunk_offset != 0 {
                return None;
            }
            if !is_start && chunk_offset == 0 {
                return None;
            }
            let end = (chunk_offset as usize).checked_add(chunk_data.len())?;
            if end > total_len as usize {
                return None;
            }
            Some((
                hdr,
                DecodedFramePayload::LargeChunk {
                    is_start,
                    total_len,
                    chunk_offset,
                    data: chunk_data.to_vec(),
                },
            ))
        }
        _ => None,
    }
}

/// Validates and decodes a 4 KiB WAL data frame (`FLAG_DATA` only).
/// Returns `None` if magic, CRC32C, bounds, or record decoding fail (e.g. torn sector).
pub fn decode_data_frame(frame: &[u8; FRAME_SIZE]) -> Option<(FrameHeader, Vec<WalRecord>)> {
    let (hdr, payload) = decode_frame(frame)?;
    match payload {
        DecodedFramePayload::Records(records) => Some((hdr, records)),
        DecodedFramePayload::LargeChunk { .. } => None,
    }
}

#[test]
fn frame_crc_matches_reference_across_all_byte_positions() {
    let mut frame = [0u8; FRAME_SIZE];
    for i in 0..FRAME_SIZE {
        frame[i] = (i as u8).wrapping_mul(173) | 1;
        let mut expected = frame;
        expected[44..48].fill(0);
        assert_eq!(compute_frame_crc(&frame), fast_crc32(&expected), "byte {i}");
    }
}

#[test]
fn compute_frame_crc_matches_scalar_and_ignores_stored_crc_bytes() {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for case in 0..8 {
        let mut frame = [0u8; FRAME_SIZE];
        for chunk in frame.chunks_mut(8) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let bytes = x.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        let mut zeroed = frame;
        zeroed[44..48].fill(0);
        let expected = crate::manifold::memory_id::crc32c_scalar(&zeroed);
        assert_eq!(compute_frame_crc(&frame), expected, "frame {case}");
        for b in &mut frame[44..48] {
            *b ^= 0xA5;
        }
        assert_eq!(
            compute_frame_crc(&frame),
            expected,
            "frame {case} stored crc bytes changed"
        );
    }
}

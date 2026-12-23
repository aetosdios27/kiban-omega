//! Append-only epoch-binned Value Manifold with zero-index `MemoryId` lookup,
//! order-preserving GC relocation, and `O(1)` granule-level live-bitmap + rank1
//! directory (`new_offset = rank1(live, old_granule) * GRANULE_SIZE`).

use crate::manifold::memory_id::{MemoryId, fast_crc32};

/// Record header magic (`"KΩ"`).
const RECORD_MAGIC: u16 = 0x4B57;
const FLAG_LIVE: u16 = 0x0001;
const FLAG_TOMBSTONE: u16 = 0x0002;
const FLAG_COMPRESSED: u16 = 0x0004;
const FLAG_SLACK_SHIFT: u32 = 4;
const FLAG_MASK: u16 = 0x000F;

/// Granule alignment (16 bytes) so every record starts on a granule boundary
/// and order-preserving GC can map `old_granule -> rank1(live, old_granule)` in `O(1)`.
pub const GRANULE_SIZE: usize = 16;

/// Fixed 28-byte record header stored inline before every payload in an arena:
/// - `[0..2]`   magic (`u16`)
/// - `[2..4]`   flags (`u16`: `FLAG_LIVE` or `FLAG_TOMBSTONE`)
/// - `[4..8]`   payload_len (`u32`)
/// - `[8..24]`  stored_id (`u128`)
/// - `[24..28]` payload_crc (`u32`)
pub const RECORD_HEADER_LEN: usize = 28;

#[inline]
const fn align_up_granule(len: usize) -> usize {
    (len + GRANULE_SIZE - 1) & !(GRANULE_SIZE - 1)
}

/// Errors returned on corrupted records or invalid `MemoryId` verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifoldError {
    InvalidMagic,
    IdMismatch,
    ChecksumMismatch,
    OutOfBounds,
}

/// Statistics returned by a single arena GC relocation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcStats {
    pub old_arena_id: u32,
    pub new_arena_id: u32,
    pub live_records_moved: usize,
    pub live_bytes_moved: usize,
    pub dead_bytes_reclaimed: usize,
}

/// Single append-only arena storing 16-byte-granule-aligned value records.
#[derive(Clone, Debug)]
struct ValueArena {
    epoch: u32,
    data: Vec<u8>,
    live_records: usize,
    live_bytes: usize,
    total_bytes: usize,
    relocated: bool,
}

impl ValueArena {
    fn new(epoch: u32, capacity: usize) -> Self {
        Self {
            epoch,
            data: Vec::with_capacity(capacity),
            live_records: 0,
            live_bytes: 0,
            total_bytes: 0,
            relocated: false,
        }
    }

    #[inline]
    fn live_density(&self) -> f64 {
        if self.total_bytes == 0 {
            1.0
        } else {
            self.live_bytes as f64 / self.total_bytes as f64
        }
    }
}

/// Compact `O(1)` granule-level live bitmap with a 4-word (256-granule) rank1
/// directory for order-preserving GC relocation:
///   `new_offset = base_offset + rank1(live_bits, old_offset / GRANULE_SIZE) * GRANULE_SIZE`.
///
/// Memory overhead: 1 bit per 16 bytes + 1 `u32` per 256 granules (0.88% of arena size,
/// ~1–2 bytes per relocated key regardless of payload size).
#[derive(Clone, Debug)]
struct GranuleRankRemap {
    new_arena_id: u32,
    base_offset: u64,
    num_granules: usize,
    /// Bit `g` is `1` iff granule `g` belonged to a live record copied during GC.
    bits: Box<[u64]>,
    /// Cumulative `popcnt` before every 4-word (`256`-granule) block.
    block_ranks: Box<[u32]>,
}

impl GranuleRankRemap {
    fn from_live_bitmap(
        new_arena_id: u32,
        base_offset: u64,
        num_granules: usize,
        bits: Vec<u64>,
    ) -> Self {
        let num_blocks = bits.len().div_ceil(4);
        let mut block_ranks = Vec::with_capacity(num_blocks);
        let mut running = 0u32;
        for blk in 0..num_blocks {
            block_ranks.push(running);
            let start = blk * 4;
            let end = (start + 4).min(bits.len());
            for &w in &bits[start..end] {
                running += w.count_ones();
            }
        }
        Self {
            new_arena_id,
            base_offset,
            num_granules,
            bits: bits.into_boxed_slice(),
            block_ranks: block_ranks.into_boxed_slice(),
        }
    }

    /// Resolves `old_offset` to `(new_arena_id, new_offset)` in `O(1)` via hardware `POPCNT`.
    /// Returns `None` if the granule was dead/tombstoned before GC.
    #[inline]
    fn resolve(&self, old_offset: u64) -> Option<(u32, u64)> {
        if !(old_offset as usize).is_multiple_of(GRANULE_SIZE) {
            return None;
        }
        let g = (old_offset as usize) / GRANULE_SIZE;
        if g >= self.num_granules {
            return None;
        }
        let word_idx = g >> 6;
        let bit_idx = g & 63;
        let word = self.bits[word_idx];
        if ((word >> bit_idx) & 1) == 0 {
            return None;
        }

        // O(1) rank1: block prefix sum + up to 3 whole words + masked partial word.
        let blk = word_idx >> 2;
        let mut rank = self.block_ranks[blk] as u64;
        let blk_start = blk << 2;
        for w in blk_start..word_idx {
            rank += self.bits[w].count_ones() as u64;
        }
        let mask = (1u64 << bit_idx) - 1;
        rank += (word & mask).count_ones() as u64;

        let new_offset = self.base_offset + rank * (GRANULE_SIZE as u64);
        Some((self.new_arena_id, new_offset))
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.bits.len() * std::mem::size_of::<u64>()
            + self.block_ranks.len() * std::mem::size_of::<u32>()
    }
}

/// Append-only Value Manifold supporting zero-index `MemoryId` lookups and
/// `O(1)` rank-bitmap GC relocation.
#[derive(Clone, Debug)]
pub struct ValueManifold {
    epoch: u32,
    arena_capacity: usize,
    shard_id: u32,
    num_shards: u32,
    arenas: Vec<ValueArena>,
    /// Parallel table indexed by local arena index: `None` for active/un-relocated arenas.
    remaps: Vec<Option<GranuleRankRemap>>,
    active_arena: u32,
    total_live_records: usize,
}

impl ValueManifold {
    /// Default arena size: 4 MiB.
    pub const DEFAULT_ARENA_CAPACITY: usize = 4 * 1024 * 1024;

    pub fn new() -> Self {
        Self::with_arena_capacity(Self::DEFAULT_ARENA_CAPACITY)
    }

    pub fn with_arena_capacity(arena_capacity: usize) -> Self {
        Self::with_shard(0, 1, arena_capacity)
    }

    /// Creates a shard-local `ValueManifold` whose minted `MemoryId`s carry
    /// interleaved global `arena_id = local_idx * num_shards + shard_id` so
    /// concurrent shards never contend and `shard = id.arena_id() % num_shards`
    /// resolves in O(1) with zero lookup table.
    pub fn with_shard(shard_id: u32, num_shards: u32, arena_capacity: usize) -> Self {
        assert!(arena_capacity >= 256, "arena_capacity must be >= 256 bytes");
        assert!(num_shards >= 1 && shard_id < num_shards);
        let first = ValueArena::new(0, arena_capacity);
        Self {
            epoch: 0,
            arena_capacity,
            shard_id,
            num_shards,
            arenas: vec![first],
            remaps: vec![None],
            active_arena: 0,
            total_live_records: 0,
        }
    }

    #[inline]
    const fn to_global_arena(&self, local_idx: u32) -> u32 {
        local_idx * self.num_shards + self.shard_id
    }

    #[inline]
    const fn to_local_arena(&self, global_id: u32) -> Option<usize> {
        if self.num_shards == 1 {
            Some(global_id as usize)
        } else if global_id % self.num_shards == self.shard_id {
            Some((global_id / self.num_shards) as usize)
        } else {
            None
        }
    }

    pub fn advance_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1) & MemoryId::MAX_EPOCH;
    }

    /// Seals recovered arenas after crash/reopen: advances `epoch` strictly past
    /// any recovered epoch and opens a fresh active arena if the current arena
    /// already contains data, guaranteeing strictly monotonic `MemoryId`s and
    /// zero offset/arena reuse across multi-crash cycles.
    pub fn seal_after_recovery(&mut self) {
        let max_ep = self.arenas.iter().map(|a| a.epoch).max().unwrap_or(0);
        self.epoch = max_ep.wrapping_add(1) & MemoryId::MAX_EPOCH;
        if !self.arenas[self.active_arena as usize].data.is_empty() {
            let next = self.alloc_arena(self.arena_capacity);
            self.active_arena = next;
        } else {
            self.arenas[self.active_arena as usize].epoch = self.epoch;
        }
    }

    #[inline]
    pub const fn live_records(&self) -> usize {
        self.total_live_records
    }

    #[inline]
    pub fn num_arenas(&self) -> usize {
        self.arenas.len()
    }

    #[inline]
    pub(crate) fn shard_params(&self) -> (u32, u32, usize) {
        (self.shard_id, self.num_shards, self.arena_capacity)
    }

    #[inline]
    pub(crate) fn has_remaps(&self) -> bool {
        self.remaps.iter().any(Option::is_some)
    }

    #[inline]
    pub(crate) fn epoch(&self) -> u32 {
        self.epoch
    }

    #[inline]
    pub(crate) fn set_min_epoch(&mut self, epoch: u32) {
        if epoch > self.epoch {
            self.epoch = epoch;
        }
    }

    /// Total memory occupied by the remap table (the ONLY index overhead for `MemoryId`s).
    pub fn remap_table_bytes(&self) -> usize {
        let base = self.remaps.capacity() * std::mem::size_of::<Option<GranuleRankRemap>>();
        let entries: usize = self
            .remaps
            .iter()
            .filter_map(|r| r.as_ref())
            .map(GranuleRankRemap::memory_bytes)
            .sum();
        base + entries
    }

    /// Index bytes per live key (0.00 B/key for un-relocated arenas; ~1–2 B/key post-GC).
    pub fn index_bytes_per_key(&self) -> f64 {
        if self.total_live_records == 0 {
            0.0
        } else {
            self.remap_table_bytes() as f64 / self.total_live_records as f64
        }
    }

    fn alloc_arena(&mut self, min_bytes: usize) -> u32 {
        let cap = self.arena_capacity.max(min_bytes);
        let id = self.arenas.len() as u32;
        self.arenas.push(ValueArena::new(self.epoch, cap));
        self.remaps.push(None);
        id
    }

    /// Appends `value` once into the active arena and returns its immutable
    /// 128-bit self-locating `MemoryId`. Performs **zero** index insertions.
    #[inline]
    pub fn put_new(&mut self, value: &[u8]) -> MemoryId {
        self.put_new_flagged(value, false, None)
    }

    /// Appends `value` with an explicit compression flag (`FLAG_COMPRESSED`).
    /// When `compressed == true`, `logical_crc` (the CRC32C of the uncompressed
    /// logical payload) is embedded into `MemoryId::check_bits` so `MemoryId`
    /// remains invariant across hot-raw → cold-compressed transitions.
    #[inline]
    pub fn put_new_flagged(
        &mut self,
        value: &[u8],
        compressed: bool,
        logical_crc: Option<u32>,
    ) -> MemoryId {
        let aligned_len = align_up_granule(RECORD_HEADER_LEN + value.len());
        let mut arena_id = self.active_arena;
        if self.arenas[arena_id as usize].data.len() + aligned_len > self.arena_capacity
            && !self.arenas[arena_id as usize].data.is_empty()
        {
            arena_id = self.alloc_arena(aligned_len);
            self.active_arena = arena_id;
        }

        let global_arena_id = self.to_global_arena(arena_id);
        let arena = &mut self.arenas[arena_id as usize];
        let offset = arena.data.len() as u64;
        debug_assert!((offset as usize).is_multiple_of(GRANULE_SIZE));
        let payload_crc = fast_crc32(value);
        let id_crc = if compressed {
            logical_crc.unwrap_or(payload_crc)
        } else {
            payload_crc
        };
        let id = MemoryId::mint(arena.epoch, global_arena_id, offset, value.len(), id_crc);
        let flags = if compressed {
            FLAG_LIVE | FLAG_COMPRESSED
        } else {
            FLAG_LIVE
        };

        Self::append_raw_record_flagged(arena, id, flags, payload_crc, value);
        self.total_live_records += 1;
        id
    }

    /// Writes an explicit tombstone header for `id` during compact checkpoint restore
    /// so `get(id)` returns `Ok(None)` instead of `Err(InvalidMagic)`.
    pub(crate) fn replay_tombstone_with_id(&mut self, id: MemoryId) {
        let Some(target_arena) = self.to_local_arena(id.arena_id()) else {
            return;
        };
        while self.arenas.len() <= target_arena {
            let cap = self.arena_capacity;
            self.arenas.push(ValueArena::new(id.epoch(), cap));
            self.remaps.push(None);
        }
        let arena = &mut self.arenas[target_arena];
        let target_off = id.offset() as usize;
        let end = target_off + align_up_granule(RECORD_HEADER_LEN);
        if arena.data.len() < end {
            arena.data.resize(end, 0);
        }
        // Never clobber a live record that happened to share an offset in a newer replay.
        let existing_magic = u16::from_le_bytes([arena.data[target_off], arena.data[target_off + 1]]);
        let existing_flags =
            u16::from_le_bytes([arena.data[target_off + 2], arena.data[target_off + 3]]);
        if existing_magic == RECORD_MAGIC && (existing_flags & FLAG_LIVE) != 0 {
            let existing_id = MemoryId::from_le_bytes(
                arena.data[target_off + 8..target_off + 24]
                    .try_into()
                    .unwrap(),
            );
            if existing_id == id {
                arena.data[target_off + 2..target_off + 4]
                    .copy_from_slice(&FLAG_TOMBSTONE.to_le_bytes());
            }
            return;
        }
        arena.data[target_off..target_off + 2].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
        arena.data[target_off + 2..target_off + 4].copy_from_slice(&FLAG_TOMBSTONE.to_le_bytes());
        arena.data[target_off + 4..target_off + 8].copy_from_slice(&0u32.to_le_bytes());
        arena.data[target_off + 8..target_off + 24].copy_from_slice(&id.to_le_bytes());
        arena.data[target_off + 24..target_off + 28].copy_from_slice(&0u32.to_le_bytes());
        arena.total_bytes = arena.total_bytes.max(end);
    }

    /// Replays a committed record at its exact original `(arena_id, offset, id)`
    /// during WAL crash recovery so all minted `MemoryId`s remain valid!
    pub fn replay_put_with_id(&mut self, id: MemoryId, value: &[u8]) {
        self.replay_put_with_id_flagged(id, value, false);
    }

    /// Replays a committed record at its exact original `(arena_id, offset, id)`
    /// with an explicit `compressed` flag.
    pub fn replay_put_with_id_flagged(&mut self, id: MemoryId, value: &[u8], compressed: bool) {
        let target_arena = self
            .to_local_arena(id.arena_id())
            .expect("replay_put_with_id_flagged called on wrong shard");
        while self.arenas.len() <= target_arena {
            let cap = self.arena_capacity;
            self.arenas.push(ValueArena::new(id.epoch(), cap));
            self.remaps.push(None);
        }
        let arena = &mut self.arenas[target_arena];
        let target_off = id.offset() as usize;
        let aligned_len = align_up_granule(RECORD_HEADER_LEN + value.len());
        let end = target_off + aligned_len;
        if arena.data.len() < end {
            arena.data.resize(end, 0);
        }

        // Idempotent replay: if this exact record was already replayed, don't double-count.
        let existing_magic = u16::from_le_bytes([arena.data[target_off], arena.data[target_off + 1]]);
        let already_present = existing_magic == RECORD_MAGIC
            && MemoryId::from_le_bytes(
                arena.data[target_off + 8..target_off + 24]
                    .try_into()
                    .unwrap(),
            ) == id;

        let flags = if compressed {
            FLAG_LIVE | FLAG_COMPRESSED
        } else {
            FLAG_LIVE
        };
        let payload_crc = fast_crc32(value);
        arena.data[target_off..target_off + 2].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
        arena.data[target_off + 2..target_off + 4].copy_from_slice(&flags.to_le_bytes());
        arena.data[target_off + 4..target_off + 8]
            .copy_from_slice(&(value.len() as u32).to_le_bytes());
        arena.data[target_off + 8..target_off + 24].copy_from_slice(&id.to_le_bytes());
        arena.data[target_off + 24..target_off + 28].copy_from_slice(&payload_crc.to_le_bytes());
        arena.data[target_off + RECORD_HEADER_LEN..target_off + RECORD_HEADER_LEN + value.len()]
            .copy_from_slice(value);

        if !already_present {
            arena.live_records += 1;
            arena.live_bytes += aligned_len;
            arena.total_bytes = arena.total_bytes.max(end);
            self.total_live_records += 1;
        }
        if target_arena as u32 >= self.active_arena {
            self.active_arena = target_arena as u32;
        }
    }

    #[inline]
    fn append_raw_record_flagged(
        arena: &mut ValueArena,
        id: MemoryId,
        flags: u16,
        payload_crc: u32,
        value: &[u8],
    ) {
        let raw_len = RECORD_HEADER_LEN + value.len();
        let aligned_len = align_up_granule(raw_len);
        let pad = aligned_len - raw_len;

        arena.data.reserve(aligned_len);
        arena.data.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        arena.data.extend_from_slice(&flags.to_le_bytes());
        arena.data.extend_from_slice(&(value.len() as u32).to_le_bytes());
        arena.data.extend_from_slice(&id.to_le_bytes());
        arena.data.extend_from_slice(&payload_crc.to_le_bytes());
        arena.data.extend_from_slice(value);
        if pad > 0 {
            arena.data.resize(arena.data.len() + pad, 0);
        }

        arena.live_records += 1;
        arena.live_bytes += aligned_len;
        arena.total_bytes += aligned_len;
    }

    #[inline]
    fn resolve_location(&self, global_arena_id: u32, mut offset: u64) -> Option<(usize, u64)> {
        let mut local_idx = self.to_local_arena(global_arena_id)?;
        for _ in 0..16 {
            if local_idx >= self.remaps.len() {
                return None;
            }
            match &self.remaps[local_idx] {
                None => return Some((local_idx, offset)),
                Some(remap) => {
                    let (next_arena, next_off) = remap.resolve(offset)?;
                    local_idx = next_arena as usize;
                    offset = next_off;
                }
            }
        }
        None
    }

    /// Direct zero-index point read by `MemoryId`.
    #[inline]
    pub fn get(&self, id: MemoryId) -> Result<Option<&[u8]>, ManifoldError> {
        Ok(self.get_with_flags(id)?.map(|(payload, _)| payload))
    }

    /// Direct zero-index point read returning `(payload_slice, is_compressed)`.
    /// Always verifies record magic, `MemoryId` match, and hardware CRC32C of stored bytes;
    /// for uncompressed records also verifies `id.verify_check_bits`.
    #[inline]
    pub fn get_with_flags(&self, id: MemoryId) -> Result<Option<(&[u8], bool)>, ManifoldError> {
        let Some((arena_id, offset)) = self.resolve_location(id.arena_id(), id.offset()) else {
            return Ok(None);
        };
        let arena = self
            .arenas
            .get(arena_id)
            .ok_or(ManifoldError::OutOfBounds)?;
        let off = offset as usize;
        if off + RECORD_HEADER_LEN > arena.data.len() {
            return Err(ManifoldError::OutOfBounds);
        }
        let hdr = &arena.data[off..off + RECORD_HEADER_LEN];
        let magic = u16::from_le_bytes([hdr[0], hdr[1]]);
        if magic != RECORD_MAGIC {
            return Err(ManifoldError::InvalidMagic);
        }
        let flags = u16::from_le_bytes([hdr[2], hdr[3]]);
        let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let stored_id = MemoryId::from_le_bytes(hdr[8..24].try_into().unwrap());
        let stored_crc = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);

        if stored_id != id {
            return Err(ManifoldError::IdMismatch);
        }
        if (flags & FLAG_TOMBSTONE) != 0 {
            return Ok(None);
        }
        let is_compressed = (flags & FLAG_COMPRESSED) != 0;
        let end = off + RECORD_HEADER_LEN + payload_len;
        if end > arena.data.len() {
            return Err(ManifoldError::OutOfBounds);
        }
        let payload = &arena.data[off + RECORD_HEADER_LEN..end];
        let computed_crc = fast_crc32(payload);
        if computed_crc != stored_crc {
            return Err(ManifoldError::ChecksumMismatch);
        }
        if !is_compressed && !id.verify_check_bits(computed_crc) {
            return Err(ManifoldError::ChecksumMismatch);
        }
        Ok(Some((payload, is_compressed)))
    }

    /// Inspects a live record directly at `(arena_id, offset)` (used by cold compaction).
    pub fn get_at_locator(&self, arena_id: u32, offset: u64) -> Option<(MemoryId, &[u8], bool)> {
        let (aid, off_u64) = self.resolve_location(arena_id, offset)?;
        let arena = self.arenas.get(aid)?;
        let off = off_u64 as usize;
        if off + RECORD_HEADER_LEN > arena.data.len() {
            return None;
        }
        let hdr = &arena.data[off..off + RECORD_HEADER_LEN];
        if u16::from_le_bytes([hdr[0], hdr[1]]) != RECORD_MAGIC {
            return None;
        }
        let flags = u16::from_le_bytes([hdr[2], hdr[3]]);
        if (flags & FLAG_TOMBSTONE) != 0 {
            return None;
        }
        let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let stored_id = MemoryId::from_le_bytes(hdr[8..24].try_into().unwrap());
        let end = off + RECORD_HEADER_LEN + payload_len;
        if end > arena.data.len() {
            return None;
        }
        let is_compressed = (flags & FLAG_COMPRESSED) != 0;
        Some((stored_id, &arena.data[off + RECORD_HEADER_LEN..end], is_compressed))
    }

    /// Overwrites a live hot-raw record in-place with a smaller cold-compressed payload,
    /// preserving its exact `(arena_id, offset)` so its `MemoryId` never changes.
    pub fn overwrite_compressed_in_place(&mut self, id: MemoryId, compressed: &[u8]) -> bool {
        let Some((aid, off_u64)) = self.resolve_location(id.arena_id(), id.offset()) else {
            return false;
        };
        let Some(arena) = self.arenas.get_mut(aid) else {
            return false;
        };
        let off = off_u64 as usize;
        if off + RECORD_HEADER_LEN > arena.data.len() {
            return false;
        }
        if u16::from_le_bytes([arena.data[off], arena.data[off + 1]]) != RECORD_MAGIC {
            return false;
        }
        let existing_flags = u16::from_le_bytes([arena.data[off + 2], arena.data[off + 3]]);
        if (existing_flags & FLAG_TOMBSTONE) != 0 {
            return false;
        }
        let existing_len = u32::from_le_bytes([
            arena.data[off + 4],
            arena.data[off + 5],
            arena.data[off + 6],
            arena.data[off + 7],
        ]) as usize;
        if compressed.len() > existing_len {
            return false;
        }
        let stored_id =
            MemoryId::from_le_bytes(arena.data[off + 8..off + 24].try_into().unwrap());
        if stored_id != id {
            return false;
        }
        let existing_slack = (existing_flags >> FLAG_SLACK_SHIFT) as usize;
        let old_aligned_len = align_up_granule(RECORD_HEADER_LEN + existing_len);
        let new_aligned_len = align_up_granule(RECORD_HEADER_LEN + compressed.len());
        let slack_granules = existing_slack + (old_aligned_len - new_aligned_len) / GRANULE_SIZE;
        if slack_granules > (u16::MAX >> FLAG_SLACK_SHIFT) as usize {
            return false;
        }
        let comp_crc = fast_crc32(compressed);
        let flags = (FLAG_LIVE | FLAG_COMPRESSED) | ((slack_granules as u16) << FLAG_SLACK_SHIFT);
        arena.data[off + 2..off + 4].copy_from_slice(&flags.to_le_bytes());
        arena.data[off + 4..off + 8].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        arena.data[off + 24..off + 28].copy_from_slice(&comp_crc.to_le_bytes());
        arena.data[off + RECORD_HEADER_LEN..off + RECORD_HEADER_LEN + compressed.len()]
            .copy_from_slice(compressed);
        true
    }

    /// Marks the record identified by `id` as deleted (tombstoned).
    pub fn delete(&mut self, id: MemoryId) -> Result<bool, ManifoldError> {
        let Some((arena_id, offset)) = self.resolve_location(id.arena_id(), id.offset()) else {
            return Ok(false);
        };
        let arena = self
            .arenas
            .get_mut(arena_id)
            .ok_or(ManifoldError::OutOfBounds)?;
        let off = offset as usize;
        if off + RECORD_HEADER_LEN > arena.data.len() {
            return Err(ManifoldError::OutOfBounds);
        }
        let magic = u16::from_le_bytes([arena.data[off], arena.data[off + 1]]);
        if magic != RECORD_MAGIC {
            return Err(ManifoldError::InvalidMagic);
        }
        let stored_id =
            MemoryId::from_le_bytes(arena.data[off + 8..off + 24].try_into().unwrap());
        if stored_id != id {
            return Err(ManifoldError::IdMismatch);
        }
        let flags = u16::from_le_bytes([arena.data[off + 2], arena.data[off + 3]]);
        if (flags & FLAG_TOMBSTONE) != 0 {
            return Ok(false);
        }
        let payload_len = u32::from_le_bytes([
            arena.data[off + 4],
            arena.data[off + 5],
            arena.data[off + 6],
            arena.data[off + 7],
        ]) as usize;
        let slack_granules = (flags >> FLAG_SLACK_SHIFT) as usize;
        let tomb_flags = FLAG_TOMBSTONE | (flags & !FLAG_MASK);
        let tomb = tomb_flags.to_le_bytes();
        arena.data[off + 2] = tomb[0];
        arena.data[off + 3] = tomb[1];

        let aligned_len = align_up_granule(RECORD_HEADER_LEN + payload_len);
        let slot_len = aligned_len + slack_granules * GRANULE_SIZE;
        arena.live_records = arena.live_records.saturating_sub(1);
        arena.live_bytes = arena.live_bytes.saturating_sub(slot_len);
        self.total_live_records = self.total_live_records.saturating_sub(1);
        Ok(true)
    }

    /// Like [`Self::delete`], and overwrites the payload with zeros.
    pub fn erase(&mut self, id: MemoryId) -> Result<bool, ManifoldError> {
        let deleted = self.delete(id)?;
        if deleted && let Some((aid, off)) = self.resolve_location(id.arena_id(), id.offset()) {
            let (data, off) = (&mut self.arenas[aid].data, off as usize);
            let len = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
            let slack = (u16::from_le_bytes([data[off + 2], data[off + 3]]) >> FLAG_SLACK_SHIFT) as usize;
            // Compressing in place leaves the end of the longer payload in the slack.
            let end = off + align_up_granule(RECORD_HEADER_LEN + len) + slack * GRANULE_SIZE;
            let end = end.min(data.len());
            data[off + RECORD_HEADER_LEN..end].fill(0);
        }
        Ok(deleted)
    }

    /// Order-preserving GC relocation using a granule-level live bitmap + rank1 directory.
    ///
    /// Copies all live records in order into a fresh arena starting at `base_offset`,
    /// builds the compact `GranuleRankRemap`, and drops the old arena bytes.
    pub fn gc_relocate_arena(&mut self, old_arena_id: u32) -> Option<GcStats> {
        let old_idx = self.to_local_arena(old_arena_id)?;
        if old_idx >= self.arenas.len() || self.arenas[old_idx].relocated {
            return None;
        }

        let old_data = std::mem::take(&mut self.arenas[old_idx].data);
        let old_total = self.arenas[old_idx].total_bytes;
        self.arenas[old_idx].relocated = true;
        self.arenas[old_idx].live_records = 0;
        self.arenas[old_idx].live_bytes = 0;

        let num_granules = old_data.len() / GRANULE_SIZE;
        let num_words = num_granules.div_ceil(64);
        let mut live_bits = vec![0u64; num_words];

        let new_local_idx = self.alloc_arena(old_total.min(self.arena_capacity));
        if self.active_arena == old_idx as u32 {
            self.active_arena = new_local_idx;
        }
        let base_offset = self.arenas[new_local_idx as usize].data.len() as u64;

        let mut live_records_moved = 0usize;
        let mut live_bytes_moved = 0usize;

        let mut cursor = 0usize;
        while cursor + RECORD_HEADER_LEN <= old_data.len() {
            let hdr = &old_data[cursor..cursor + RECORD_HEADER_LEN];
            let magic = u16::from_le_bytes([hdr[0], hdr[1]]);
            debug_assert_eq!(magic, RECORD_MAGIC);
            let flags = u16::from_le_bytes([hdr[2], hdr[3]]);
            let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
            let stored_id = MemoryId::from_le_bytes(hdr[8..24].try_into().unwrap());
            let stored_crc = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
            let aligned_len = align_up_granule(RECORD_HEADER_LEN + payload_len);
            let slack_granules = (flags >> FLAG_SLACK_SHIFT) as usize;

            if (flags & FLAG_LIVE) != 0 && (flags & FLAG_TOMBSTONE) == 0 {
                let start_g = cursor / GRANULE_SIZE;
                let span_g = aligned_len / GRANULE_SIZE;
                for g in start_g..(start_g + span_g) {
                    live_bits[g >> 6] |= 1u64 << (g & 63);
                }

                let payload =
                    &old_data[cursor + RECORD_HEADER_LEN..cursor + RECORD_HEADER_LEN + payload_len];
                let preserved_flags = flags & (FLAG_LIVE | FLAG_COMPRESSED);
                let new_arena = &mut self.arenas[new_local_idx as usize];
                Self::append_raw_record_flagged(
                    new_arena,
                    stored_id,
                    preserved_flags,
                    stored_crc,
                    payload,
                );
                live_records_moved += 1;
                live_bytes_moved += aligned_len;
            }
            cursor += aligned_len + slack_granules * GRANULE_SIZE;
        }

        self.remaps[old_idx] = Some(GranuleRankRemap::from_live_bitmap(
            new_local_idx,
            base_offset,
            num_granules,
            live_bits,
        ));

        Some(GcStats {
            old_arena_id,
            new_arena_id: self.to_global_arena(new_local_idx),
            live_records_moved,
            live_bytes_moved,
            dead_bytes_reclaimed: old_total.saturating_sub(live_bytes_moved),
        })
    }

    pub fn gc_sweep(&mut self, density_threshold: f64) -> Vec<GcStats> {
        let candidates: Vec<u32> = self
            .arenas
            .iter()
            .enumerate()
            .filter(|&(idx, a)| {
                (idx as u32) != self.active_arena
                    && !a.relocated
                    && a.total_bytes > 0
                    && a.live_density() < density_threshold
            })
            .map(|(idx, _)| self.to_global_arena(idx as u32))
            .collect();

        candidates
            .into_iter()
            .filter_map(|id| self.gc_relocate_arena(id))
            .collect()
    }

    /// Serializes the full `ValueManifold` (all arenas + rank-remap directories) into `out`
    /// without per-record CRC32C recomputation so checkpoint reopen is a bulk memcpy.
    pub(crate) fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&(self.arena_capacity as u64).to_le_bytes());
        out.extend_from_slice(&self.shard_id.to_le_bytes());
        out.extend_from_slice(&self.num_shards.to_le_bytes());
        out.extend_from_slice(&self.active_arena.to_le_bytes());
        out.extend_from_slice(&(self.total_live_records as u64).to_le_bytes());
        out.extend_from_slice(&(self.arenas.len() as u32).to_le_bytes());
        for (arena, remap) in self.arenas.iter().zip(self.remaps.iter()) {
            out.extend_from_slice(&arena.epoch.to_le_bytes());
            out.extend_from_slice(&(arena.live_records as u64).to_le_bytes());
            out.extend_from_slice(&(arena.live_bytes as u64).to_le_bytes());
            out.extend_from_slice(&(arena.total_bytes as u64).to_le_bytes());
            out.push(u8::from(arena.relocated));
            out.extend_from_slice(&(arena.data.len() as u64).to_le_bytes());
            out.extend_from_slice(&arena.data);
            match remap {
                None => out.push(0),
                Some(r) => {
                    out.push(1);
                    out.extend_from_slice(&r.new_arena_id.to_le_bytes());
                    out.extend_from_slice(&r.base_offset.to_le_bytes());
                    out.extend_from_slice(&(r.num_granules as u64).to_le_bytes());
                    out.extend_from_slice(&(r.bits.len() as u64).to_le_bytes());
                    for &w in &r.bits {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                    out.extend_from_slice(&(r.block_ranks.len() as u64).to_le_bytes());
                    for &b in &r.block_ranks {
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                }
            }
        }
    }

    /// Reconstructs a `ValueManifold` previously written by [`Self::encode_snapshot_into`].
    pub(crate) fn decode_snapshot(buf: &[u8]) -> Option<(Self, usize)> {
        let mut c = 0usize;
        let read_u8 = |c: &mut usize| -> Option<u8> {
            let v = *buf.get(*c)?;
            *c += 1;
            Some(v)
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

        let epoch = read_u32(&mut c)?;
        let arena_capacity = read_u64(&mut c)? as usize;
        let shard_id = read_u32(&mut c)?;
        let num_shards = read_u32(&mut c)?;
        let active_arena = read_u32(&mut c)?;
        let total_live_records = read_u64(&mut c)? as usize;
        let num_arenas = read_u32(&mut c)? as usize;
        if arena_capacity < 256 || num_shards == 0 || shard_id >= num_shards || num_arenas == 0 {
            return None;
        }
        if (active_arena as usize) >= num_arenas {
            return None;
        }

        let mut arenas = Vec::with_capacity(num_arenas);
        let mut remaps = Vec::with_capacity(num_arenas);
        for _ in 0..num_arenas {
            let a_epoch = read_u32(&mut c)?;
            let live_records = read_u64(&mut c)? as usize;
            let live_bytes = read_u64(&mut c)? as usize;
            let total_bytes = read_u64(&mut c)? as usize;
            let relocated = match read_u8(&mut c)? {
                0 => false,
                1 => true,
                _ => return None,
            };
            let data_len = read_u64(&mut c)? as usize;
            let data_end = c.checked_add(data_len)?;
            let data = buf.get(c..data_end)?.to_vec();
            c = data_end;
            arenas.push(ValueArena {
                epoch: a_epoch,
                data,
                live_records,
                live_bytes,
                total_bytes,
                relocated,
            });

            let has_remap = match read_u8(&mut c)? {
                0 => false,
                1 => true,
                _ => return None,
            };
            if has_remap {
                let new_arena_id = read_u32(&mut c)?;
                let base_offset = read_u64(&mut c)?;
                let num_granules = read_u64(&mut c)? as usize;
                let bits_len = read_u64(&mut c)? as usize;
                let bits_bytes = bits_len.checked_mul(8)?;
                let bits_slice = buf.get(c..c.checked_add(bits_bytes)?)?;
                let mut bits = Vec::with_capacity(bits_len);
                for ch in bits_slice.as_chunks::<8>().0 {
                    bits.push(u64::from_le_bytes(*ch));
                }
                c += bits_bytes;
                let ranks_len = read_u64(&mut c)? as usize;
                let ranks_bytes = ranks_len.checked_mul(4)?;
                let ranks_slice = buf.get(c..c.checked_add(ranks_bytes)?)?;
                let mut block_ranks = Vec::with_capacity(ranks_len);
                for ch in ranks_slice.as_chunks::<4>().0 {
                    block_ranks.push(u32::from_le_bytes(*ch));
                }
                c += ranks_bytes;
                if (new_arena_id as usize) >= num_arenas || ranks_len != bits_len.div_ceil(4) {
                    return None;
                }
                remaps.push(Some(GranuleRankRemap {
                    new_arena_id,
                    base_offset,
                    num_granules,
                    bits: bits.into_boxed_slice(),
                    block_ranks: block_ranks.into_boxed_slice(),
                }));
            } else {
                remaps.push(None);
            }
        }

        Some((
            Self {
                epoch,
                arena_capacity,
                shard_id,
                num_shards,
                arenas,
                remaps,
                active_arena,
                total_live_records,
            },
            c,
        ))
    }

    #[cfg(test)]
    pub(crate) fn corrupt_byte_for_test(&mut self, arena_id: u32, byte_offset: usize) {
        let local_idx = self
            .to_local_arena(arena_id)
            .expect("arena_id belongs to another shard");
        self.arenas[local_idx].data[byte_offset] ^= 0x01;
    }
}

impl Default for ValueManifold {
    fn default() -> Self {
        Self::new()
    }
}

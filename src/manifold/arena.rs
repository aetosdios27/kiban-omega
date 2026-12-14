//! Append-only epoch-binned Value Manifold with zero-index `MemoryId` lookup
//! and per-epoch arena remap table for live-set GC relocation.

use crate::manifold::memory_id::{MemoryId, fast_crc32};

/// Record header magic (`"KΩ"`).
const RECORD_MAGIC: u16 = 0x4B57;
const FLAG_LIVE: u16 = 0x0001;
const FLAG_TOMBSTONE: u16 = 0x0002;

/// Fixed 28-byte record header stored inline before every payload in an arena:
/// - `[0..2]`   magic (`u16`)
/// - `[2..4]`   flags (`u16`: `FLAG_LIVE` or `FLAG_TOMBSTONE`)
/// - `[4..8]`   payload_len (`u32`)
/// - `[8..24]`  stored_id (`u128`)
/// - `[24..28]` payload_crc (`u32`)
pub const RECORD_HEADER_LEN: usize = 28;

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

/// Single append-only arena storing contiguous value records.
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

/// Per-arena remap entry used when an arena has been GC-relocated.
///
/// For un-relocated arenas, the remap slot is `None` (0 bytes of offset map!).
/// When an arena IS relocated, `offsets` stores sorted `(old_offset, new_arena_id, new_offset)`
/// pairs (binary searched in `O(log live_moved)`), allowing multi-generation GC
/// without ever mutating any caller's `MemoryId`!
#[derive(Clone, Debug)]
struct ArenaRemap {
    /// Sorted by `old_offset` (strictly increasing because arenas are append-only).
    entries: Vec<(u64, u32, u64)>,
}

impl ArenaRemap {
    #[inline]
    fn resolve(&self, old_offset: u64) -> Option<(u32, u64)> {
        self.entries
            .binary_search_by_key(&old_offset, |&(off, _, _)| off)
            .ok()
            .map(|idx| {
                let (_, new_arena, new_off) = self.entries[idx];
                (new_arena, new_off)
            })
    }

    fn memory_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<(u64, u32, u64)>()
    }
}

/// Append-only Value Manifold supporting zero-index `MemoryId` lookups and GC relocation.
#[derive(Clone, Debug)]
pub struct ValueManifold {
    epoch: u32,
    arena_capacity: usize,
    arenas: Vec<ValueArena>,
    /// Parallel table indexed by `arena_id`: `None` for active/un-relocated arenas.
    remaps: Vec<Option<ArenaRemap>>,
    active_arena: u32,
    total_live_records: usize,
}

impl ValueManifold {
    /// Default arena size: 4 MiB.
    pub const DEFAULT_ARENA_CAPACITY: usize = 4 * 1024 * 1024;

    /// Creates a new `ValueManifold` with the default 4 MiB arena size.
    pub fn new() -> Self {
        Self::with_arena_capacity(Self::DEFAULT_ARENA_CAPACITY)
    }

    /// Creates a new `ValueManifold` with an explicit arena capacity in bytes.
    pub fn with_arena_capacity(arena_capacity: usize) -> Self {
        assert!(arena_capacity >= 256, "arena_capacity must be >= 256 bytes");
        let first = ValueArena::new(0, arena_capacity);
        Self {
            epoch: 0,
            arena_capacity,
            arenas: vec![first],
            remaps: vec![None],
            active_arena: 0,
            total_live_records: 0,
        }
    }

    /// Advances the manifold epoch (e.g. on checkpoint/compaction boundary).
    pub fn advance_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1) & MemoryId::MAX_EPOCH;
    }

    /// Total number of live records currently stored.
    #[inline]
    pub const fn live_records(&self) -> usize {
        self.total_live_records
    }

    /// Total number of arenas allocated (including relocated stubs).
    #[inline]
    pub fn num_arenas(&self) -> usize {
        self.arenas.len()
    }

    /// Total memory occupied by the remap table (the ONLY index overhead for `MemoryId`s!).
    pub fn remap_table_bytes(&self) -> usize {
        let base = self.remaps.capacity() * std::mem::size_of::<Option<ArenaRemap>>();
        let entries: usize = self
            .remaps
            .iter()
            .filter_map(|r| r.as_ref())
            .map(ArenaRemap::memory_bytes)
            .sum();
        base + entries
    }

    /// Index bytes per live key (target: ~0.00 B/key when un-relocated).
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
        let rec_len = RECORD_HEADER_LEN + value.len();
        let mut arena_id = self.active_arena;
        if self.arenas[arena_id as usize].data.len() + rec_len > self.arena_capacity
            && !self.arenas[arena_id as usize].data.is_empty()
        {
            arena_id = self.alloc_arena(rec_len);
            self.active_arena = arena_id;
        }

        let arena = &mut self.arenas[arena_id as usize];
        let offset = arena.data.len() as u64;
        let payload_crc = fast_crc32(value);
        let id = MemoryId::mint(arena.epoch, arena_id, offset, value.len(), payload_crc);

        Self::append_raw_record(arena, id, payload_crc, value);
        self.total_live_records += 1;
        id
    }

    #[inline]
    fn append_raw_record(arena: &mut ValueArena, id: MemoryId, payload_crc: u32, value: &[u8]) {
        let rec_len = RECORD_HEADER_LEN + value.len();
        arena.data.reserve(rec_len);
        arena.data.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        arena.data.extend_from_slice(&FLAG_LIVE.to_le_bytes());
        arena.data.extend_from_slice(&(value.len() as u32).to_le_bytes());
        arena.data.extend_from_slice(&id.to_le_bytes());
        arena.data.extend_from_slice(&payload_crc.to_le_bytes());
        arena.data.extend_from_slice(value);

        arena.live_records += 1;
        arena.live_bytes += rec_len;
        arena.total_bytes += rec_len;
    }

    /// Resolves `(arena_id, offset)` through the remap table (0 hops for active arenas).
    #[inline]
    fn resolve_location(&self, mut arena_id: u32, mut offset: u64) -> Option<(u32, u64)> {
        // Follow remap chain (bounded by generation count; typically 0 hops).
        for _ in 0..16 {
            let idx = arena_id as usize;
            if idx >= self.remaps.len() {
                return None;
            }
            match &self.remaps[idx] {
                None => return Some((arena_id, offset)),
                Some(remap) => {
                    let (next_arena, next_off) = remap.resolve(offset)?;
                    arena_id = next_arena;
                    offset = next_off;
                }
            }
        }
        None
    }

    /// Direct zero-index point read by `MemoryId`.
    ///
    /// Decodes `(arena_id, offset)`, follows any GC remap if the arena was
    /// compacted, reads the record, and verifies BOTH `stored_id == id` and
    /// `payload_crc == fast_crc32(payload)` and `id.verify_check_bits(payload_crc)`.
    #[inline]
    pub fn get(&self, id: MemoryId) -> Result<Option<&[u8]>, ManifoldError> {
        let Some((arena_id, offset)) = self.resolve_location(id.arena_id(), id.offset()) else {
            return Ok(None);
        };
        let arena = self
            .arenas
            .get(arena_id as usize)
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
        if flags == FLAG_TOMBSTONE {
            return Ok(None);
        }
        let end = off + RECORD_HEADER_LEN + payload_len;
        if end > arena.data.len() {
            return Err(ManifoldError::OutOfBounds);
        }
        let payload = &arena.data[off + RECORD_HEADER_LEN..end];
        let computed_crc = fast_crc32(payload);
        if computed_crc != stored_crc || !id.verify_check_bits(computed_crc) {
            return Err(ManifoldError::ChecksumMismatch);
        }
        Ok(Some(payload))
    }

    /// Marks the record identified by `id` as deleted (tombstoned).
    /// Returns `true` if the record was live and is now deleted.
    pub fn delete(&mut self, id: MemoryId) -> Result<bool, ManifoldError> {
        let Some((arena_id, offset)) = self.resolve_location(id.arena_id(), id.offset()) else {
            return Ok(false);
        };
        let arena = self
            .arenas
            .get_mut(arena_id as usize)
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
        if flags == FLAG_TOMBSTONE {
            return Ok(false);
        }
        let payload_len = u32::from_le_bytes([
            arena.data[off + 4],
            arena.data[off + 5],
            arena.data[off + 6],
            arena.data[off + 7],
        ]) as usize;
        let tomb = FLAG_TOMBSTONE.to_le_bytes();
        arena.data[off + 2] = tomb[0];
        arena.data[off + 3] = tomb[1];

        let rec_len = RECORD_HEADER_LEN + payload_len;
        arena.live_records = arena.live_records.saturating_sub(1);
        arena.live_bytes = arena.live_bytes.saturating_sub(rec_len);
        self.total_live_records = self.total_live_records.saturating_sub(1);
        Ok(true)
    }

    /// Relocates all live records from `old_arena_id` into a fresh arena,
    /// populates the remap table so existing `MemoryId`s stay valid forever,
    /// and frees the old arena's byte buffer.
    pub fn gc_relocate_arena(&mut self, old_arena_id: u32) -> Option<GcStats> {
        let old_idx = old_arena_id as usize;
        if old_idx >= self.arenas.len() || self.arenas[old_idx].relocated {
            return None;
        }

        // Take the old arena bytes out so we can scan & copy live records.
        let old_data = std::mem::take(&mut self.arenas[old_idx].data);
        let old_total = self.arenas[old_idx].total_bytes;
        self.arenas[old_idx].relocated = true;
        self.arenas[old_idx].live_records = 0;
        self.arenas[old_idx].live_bytes = 0;

        let new_arena_id = self.alloc_arena(old_total.min(self.arena_capacity));
        if self.active_arena == old_arena_id {
            self.active_arena = new_arena_id;
        }

        let mut remap_entries = Vec::new();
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
            let rec_len = RECORD_HEADER_LEN + payload_len;

            if flags == FLAG_LIVE {
                let payload = &old_data[cursor + RECORD_HEADER_LEN..cursor + rec_len];
                let new_arena = &mut self.arenas[new_arena_id as usize];
                let new_off = new_arena.data.len() as u64;
                Self::append_raw_record(new_arena, stored_id, stored_crc, payload);
                remap_entries.push((cursor as u64, new_arena_id, new_off));
                live_records_moved += 1;
                live_bytes_moved += rec_len;
            }
            cursor += rec_len;
        }

        self.remaps[old_idx] = Some(ArenaRemap {
            entries: remap_entries,
        });

        Some(GcStats {
            old_arena_id,
            new_arena_id,
            live_records_moved,
            live_bytes_moved,
            dead_bytes_reclaimed: old_total.saturating_sub(live_bytes_moved),
        })
    }

    /// Runs GC on any sealed (non-active) arena whose live density dropped below
    /// `density_threshold` (e.g., `0.40`).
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
            .map(|(idx, _)| idx as u32)
            .collect();

        candidates
            .into_iter()
            .filter_map(|id| self.gc_relocate_arena(id))
            .collect()
    }

    /// Test-only helper to corrupt a single byte inside an arena for fault-injection testing.
    #[cfg(test)]
    pub(crate) fn corrupt_byte_for_test(&mut self, arena_id: u32, byte_offset: usize) {
        self.arenas[arena_id as usize].data[byte_offset] ^= 0x01;
    }
}

impl Default for ValueManifold {
    fn default() -> Self {
        Self::new()
    }
}

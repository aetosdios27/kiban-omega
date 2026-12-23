//! Prototype on-disk arena using Linux `FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`
//! to reclaim dead 4 KiB blocks in-place with **zero relocation** and **0.00 B/key**
//! remap table overhead.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
use std::path::Path;

use crate::manifold::arena::{ManifoldError, RECORD_HEADER_LEN};
use crate::manifold::memory_id::{MemoryId, fast_crc32};

const RECORD_MAGIC: u16 = 0x4B57;
const FLAG_LIVE: u16 = 0x0001;
const FLAG_TOMBSTONE: u16 = 0x0002;

/// Filesystem hole-punch block granularity (4 KiB).
pub const PUNCH_BLOCK_SIZE: usize = 4096;

/// On-disk arena that reclaims empty 4 KiB blocks via `FALLOC_FL_PUNCH_HOLE`
/// without relocating live records (zero remap table).
pub struct PunchHoleArena {
    file: File,
    arena_id: u32,
    epoch: u32,
    /// Current append cursor (records never cross a 4 KiB block boundary when <= 4068B).
    write_pos: u64,
    /// Live record count per 4 KiB block (`block_live[blk] == 0` => punch hole!).
    block_live: Vec<u16>,
    /// Whether block `blk` has already been punched.
    block_punched: Vec<bool>,
    live_records: usize,
    holes_punched: usize,
}

impl PunchHoleArena {
    /// Opens or creates an on-disk `PunchHoleArena` at `path`.
    pub fn create(path: &Path, arena_id: u32, epoch: u32) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Ok(Self {
            file,
            arena_id,
            epoch,
            write_pos: 0,
            block_live: Vec::new(),
            block_punched: Vec::new(),
            live_records: 0,
            holes_punched: 0,
        })
    }

    #[inline]
    pub const fn live_records(&self) -> usize {
        self.live_records
    }

    #[inline]
    pub const fn holes_punched(&self) -> usize {
        self.holes_punched
    }

    /// Remap bytes per key is identically `0.0` (no relocation ever occurs).
    #[inline]
    pub const fn remap_bytes_per_key(&self) -> f64 {
        0.0
    }

    /// Per-block tracking metadata overhead in bytes (2B/4KB block + 1B punched flag).
    pub fn block_meta_bytes(&self) -> usize {
        self.block_live.len() * (std::mem::size_of::<u16>() + 1)
    }

    /// Actual physical disk bytes allocated by the filesystem (`st_blocks * 512`).
    pub fn allocated_disk_bytes(&self) -> io::Result<u64> {
        Ok(self.file.metadata()?.blocks() * 512)
    }

    /// Appends `value` (must fit within a single 4 KiB block, i.e. `<= 4068` bytes)
    /// and returns an immutable `MemoryId`.
    pub fn put_new(&mut self, value: &[u8]) -> io::Result<MemoryId> {
        let rec_len = RECORD_HEADER_LEN + value.len();
        assert!(
            rec_len <= PUNCH_BLOCK_SIZE,
            "PunchHoleArena prototype requires record <= 4096 bytes"
        );

        // Do not straddle a 4 KiB block boundary so deleting all records in a block
        // allows punching the entire 4 KiB block cleanly!
        let rem_in_block = PUNCH_BLOCK_SIZE - (self.write_pos as usize % PUNCH_BLOCK_SIZE);
        if rec_len > rem_in_block {
            self.write_pos += rem_in_block as u64;
        }

        let offset = self.write_pos;
        let blk = (offset as usize) / PUNCH_BLOCK_SIZE;
        if self.block_live.len() <= blk {
            self.block_live.resize(blk + 1, 0);
            self.block_punched.resize(blk + 1, false);
        }

        let crc = fast_crc32(value);
        let id = MemoryId::mint(self.epoch, self.arena_id, offset, value.len(), crc);

        let mut buf = Vec::with_capacity(rec_len);
        buf.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        buf.extend_from_slice(&FLAG_LIVE.to_le_bytes());
        buf.extend_from_slice(&(value.len() as u32).to_le_bytes());
        buf.extend_from_slice(&id.to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(value);

        self.file.write_all_at(&buf, offset)?;
        self.write_pos += rec_len as u64;
        self.block_live[blk] += 1;
        self.live_records += 1;
        Ok(id)
    }

    /// Reads and verifies a record directly from disk via `pread` (`read_exact_at`).
    pub fn get(&self, id: MemoryId) -> Result<Option<Vec<u8>>, ManifoldError> {
        if id.arena_id() != self.arena_id {
            return Ok(None);
        }
        let offset = id.offset();
        let blk = (offset as usize) / PUNCH_BLOCK_SIZE;
        if blk >= self.block_punched.len() || self.block_punched[blk] {
            return Ok(None);
        }

        let mut hdr = [0u8; RECORD_HEADER_LEN];
        if self.file.read_exact_at(&mut hdr, offset).is_err() {
            return Err(ManifoldError::OutOfBounds);
        }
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

        let mut payload = vec![0u8; payload_len];
        if self
            .file
            .read_exact_at(&mut payload, offset + RECORD_HEADER_LEN as u64)
            .is_err()
        {
            return Err(ManifoldError::OutOfBounds);
        }
        let crc = fast_crc32(&payload);
        if crc != stored_crc || !id.verify_check_bits(crc) {
            return Err(ManifoldError::ChecksumMismatch);
        }
        Ok(Some(payload))
    }

    /// Deletes a record and automatically invokes `FALLOC_FL_PUNCH_HOLE` when
    /// its 4 KiB block reaches 0 live records (and is no longer the active block).
    pub fn delete(&mut self, id: MemoryId) -> io::Result<bool> {
        if id.arena_id() != self.arena_id {
            return Ok(false);
        }
        let offset = id.offset();
        let blk = (offset as usize) / PUNCH_BLOCK_SIZE;
        if blk >= self.block_live.len() || self.block_punched[blk] {
            return Ok(false);
        }

        let mut flags_buf = [0u8; 2];
        self.file.read_exact_at(&mut flags_buf, offset + 2)?;
        if u16::from_le_bytes(flags_buf) == FLAG_TOMBSTONE {
            return Ok(false);
        }
        self.file
            .write_all_at(&FLAG_TOMBSTONE.to_le_bytes(), offset + 2)?;

        self.block_live[blk] = self.block_live[blk].saturating_sub(1);
        self.live_records = self.live_records.saturating_sub(1);

        let active_blk = (self.write_pos as usize) / PUNCH_BLOCK_SIZE;
        if self.block_live[blk] == 0 && blk < active_blk {
            self.punch_block(blk)?;
        }
        Ok(true)
    }

    /// Flushes data to disk via `fdatasync`.
    pub fn sync(&self) -> io::Result<()> {
        self.file.sync_data()
    }

    /// Elsewhere the block is only zeroed: the space is not given back, but nothing of what was
    /// deleted stays readable.
    #[cfg(not(target_os = "linux"))]
    fn punch_block(&mut self, blk: usize) -> io::Result<()> {
        self.file.write_all_at(&[0; PUNCH_BLOCK_SIZE], (blk * PUNCH_BLOCK_SIZE) as u64)?;
        self.block_punched[blk] = true;
        self.holes_punched += 1;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn punch_block(&mut self, blk: usize) -> io::Result<()> {
        let fd = self.file.as_raw_fd();
        let off = (blk * PUNCH_BLOCK_SIZE) as libc::off_t;
        let len = PUNCH_BLOCK_SIZE as libc::off_t;
        // SAFETY: `fd` is a valid open file descriptor; `FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`
        // is a standard Linux syscall releasing backing blocks without changing logical file size.
        let rc = unsafe {
            libc::fallocate(
                fd,
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                off,
                len,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        self.block_punched[blk] = true;
        self.holes_punched += 1;
        Ok(())
    }
}

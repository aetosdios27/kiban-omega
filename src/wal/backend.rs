//! Storage backend abstraction for multi-lane WAL + `GF(2^8)` parity files.
//!
//! Implemented by:
//! - `FileBackend`: real Linux files with per-lane `pwrite`/`pread` and `fdatasync`.
//! - `SimBackend` (`src/sim/`): deterministic volatile page-cache & crash simulator.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::manifold::fast_crc32;
use crate::wal::checkpoint::CheckpointGate;
use crate::wal::cold_segments::{ColdCommit, ColdManifest, ColdSegment};
use crate::wal::engine::in_parallel;
use crate::wal::frame::{FRAME_SIZE, PARITY_STRIPE_K};

const META_MAGIC: &[u8; 8] = b"KOMEGA01";
/// For a store whose log 0.2.0 and earlier cannot read: see [`StorageBackend::use_third_slot`].
const META_MAGIC_2: &[u8; 8] = b"KOMEGA02";

/// Writes the superblock of `dir`, durably once `dir` itself is synced.
fn write_superblock(dir: &Path, magic: &[u8; 8], num_lanes: usize) -> io::Result<()> {
    let mut buf = [0u8; 16];
    buf[0..8].copy_from_slice(magic);
    buf[8..12].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    let crc = fast_crc32(&buf[0..12]);
    buf[12..16].copy_from_slice(&crc.to_le_bytes());
    let tmp_path = dir.join("kiban_omega.meta.tmp");
    let mut tf = OpenOptions::new().write(true).create(true).truncate(true).open(&tmp_path)?;
    tf.write_all(&buf)?;
    tf.sync_all()?;
    std::fs::rename(&tmp_path, dir.join("kiban_omega.meta"))
}
const EXT_MAGIC: &[u8; 8] = b"KOSEG001";
const EXT_FLAG_TAIL_PARITY: u8 = 1;
const EXT_HEADER_LEN: usize = 52;

/// Durable commit metadata for a lane's immutable cold-extent file (`wal_lane_XX.ext`).
///
/// Cold extents store compacted, CRC32C- and hash-chained, `GF(2^8)` parity-protected
/// records separately from the active hot WAL (`wal_lane_XX.log`), allowing subsequent
/// compactions to append only newly-dirty delta frames instead of rewriting unchanged
/// cold records every epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdExtentMeta {
    /// Monotonic generation counter; `generation & 1` selects the active ping-pong slot.
    pub generation: u64,
    /// Authoritative committed frame count in the active cold data file.
    pub data_frames: u64,
    /// Authoritative committed parity frame count in the active cold parity file.
    pub parity_frames: u64,
    /// Upper-bound HLC tick (`stamp.hlc_ns()`) covered by this cold extent (`0` if unset).
    pub cut_stamp_ns: u64,
    /// Total records written into this cold extent (used for staggered dead-ratio GC).
    pub total_records: u64,
    /// Durable copy of the trailing partial stripe's parity frame when
    /// `data_frames % PARITY_STRIPE_K != 0`. Protects the committed prefix if a
    /// subsequent delta append crashes while updating that stripe in `.par`.
    pub tail_parity: Option<[u8; FRAME_SIZE]>,
}

impl ColdExtentMeta {
    fn encode(&self) -> Vec<u8> {
        let has_tail = self.tail_parity.is_some();
        let mut buf = Vec::with_capacity(EXT_HEADER_LEN + if has_tail { FRAME_SIZE } else { 0 } + 4);
        buf.extend_from_slice(EXT_MAGIC);
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.extend_from_slice(&self.data_frames.to_le_bytes());
        buf.extend_from_slice(&self.parity_frames.to_le_bytes());
        buf.extend_from_slice(&self.cut_stamp_ns.to_le_bytes());
        buf.extend_from_slice(&self.total_records.to_le_bytes());
        buf.push(if has_tail { EXT_FLAG_TAIL_PARITY } else { 0 });
        buf.extend_from_slice(&[0u8; 3]);
        if let Some(tp) = &self.tail_parity {
            buf.extend_from_slice(tp);
        }
        let crc = fast_crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < EXT_HEADER_LEN + 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt cold extent superblock: truncated",
            ));
        }
        if &buf[0..8] != EXT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt cold extent superblock magic",
            ));
        }
        let payload_len = buf.len() - 4;
        let stored_crc = u32::from_le_bytes(buf[payload_len..].try_into().unwrap());
        if fast_crc32(&buf[..payload_len]) != stored_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt cold extent superblock checksum",
            ));
        }
        let generation = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let data_frames = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let parity_frames = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let cut_stamp_ns = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let total_records = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let flags = buf[48];
        if flags & !EXT_FLAG_TAIL_PARITY != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown cold extent superblock flags",
            ));
        }
        let tail_parity = if (flags & EXT_FLAG_TAIL_PARITY) != 0 {
            if buf.len() != EXT_HEADER_LEN + FRAME_SIZE + 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt cold extent superblock tail parity length",
                ));
            }
            let mut tp = [0u8; FRAME_SIZE];
            tp.copy_from_slice(&buf[EXT_HEADER_LEN..EXT_HEADER_LEN + FRAME_SIZE]);
            Some(tp)
        } else {
            if buf.len() != EXT_HEADER_LEN + 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt cold extent superblock length",
                ));
            }
            None
        };
        Ok(Self {
            generation,
            data_frames,
            parity_frames,
            cut_stamp_ns,
            total_records,
            tail_parity,
        })
    }
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    let d = File::open(dir)?;
    d.sync_all()
}

/// Makes the next reads of `file` return what is on the disk.
///
/// When Linux cannot write a page, it reports that once, takes the page for clean and goes on
/// returning it to readers. No later sync writes it. An open that builds on such a page confirms
/// records that the next power cut takes away. So this has to come before the first read, and not
/// after the failed sync, where the process may end first. Pages that are still to be written stay.
fn read_from_disk(file: &File) {
    #[cfg(target_os = "linux")]
    // SAFETY: no pointers involved.
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

/// Opens `path`, drops what the page cache holds, and reads the rest from the disk.
fn read_file_from_disk(path: &Path) -> io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    read_from_disk(&file);
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Name of the exclusive per-store lock file. It is never unlinked; closing the
/// handle or the process releases the OS lock.
const STORE_LOCK_FILE: &str = "kiban.lock";
const STORE_LOCKED_MESSAGE: &str = "store is locked by another process (kiban.lock)";

/// Acquires an exclusive non-blocking OS lock on `dir/kiban.lock` and checks that
/// the locked descriptor still names the file at that path (guards against another
/// process unlinking or replacing it between open and lock).
fn acquire_store_lock(dir: &Path) -> io::Result<File> {
    let path = dir.join(STORE_LOCK_FILE);
    loop {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        // SAFETY: `flock` takes a valid open descriptor and plain flags.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return match err.kind() {
                io::ErrorKind::WouldBlock => {
                    Err(io::Error::new(io::ErrorKind::WouldBlock, STORE_LOCKED_MESSAGE))
                }
                io::ErrorKind::Interrupted => continue,
                _ => Err(err),
            };
        }
        let file_meta = file.metadata()?;
        match std::fs::metadata(&path) {
            Ok(path_meta)
                if path_meta.dev() == file_meta.dev() && path_meta.ino() == file_meta.ino() =>
            {
                return Ok(file);
            }
            // The path disappeared or now names another inode: retry on the new file.
            Ok(_) => continue,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Durably replaces `dir/name` with `bytes`: the old or the new content survives a crash.
fn write_file_atomic(dir: &Path, name: &str, bytes: &[u8]) -> io::Result<()> {
    let tmp_path = dir.join(format!("{name}.tmp"));
    {
        let mut tf = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        tf.write_all(bytes)?;
        tf.sync_all()?;
    }
    std::fs::rename(&tmp_path, dir.join(name))?;
    sync_dir(dir)
}

/// Abstraction over durable per-lane WAL files and `GF(2^8)` parity stripe storage.
pub trait StorageBackend: Send + Sync + 'static {
    /// Writes a 4 KiB data frame at `(lane_id, frame_idx)` (into OS page cache until `fdatasync_lane`).
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE])
    -> io::Result<()>;

    /// Called before a frame that is still filling is written to a third position for the first
    /// time. 0.2.0 and earlier only look at two, and would take the log to end there: they must not
    /// open the store from now on.
    fn use_third_slot(&self) -> io::Result<()> {
        Ok(())
    }

    /// Flushes all buffered writes on `lane_id` to durable storage (`fdatasync`).
    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()>;

    /// Reads a 4 KiB frame at `(lane_id, frame_idx)`. Returns `Ok(false)` if beyond EOF.
    fn read_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool>;

    /// Returns the number of 4 KiB frames currently stored in `lane_id`.
    fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64>;

    /// Writes a 4 KiB `GF(2^8)` parity frame for `(lane_id, stripe_id)`.
    fn write_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()>;

    /// Flushes parity frames for `lane_id` to durable storage.
    fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()>;

    /// Reads the 4 KiB `GF(2^8)` parity frame for `(lane_id, stripe_id)`.
    fn read_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool>;

    /// Truncates a lane's WAL and parity files to exact frame counts (used after cold compaction).
    fn truncate_lane(
        &self,
        _lane_id: u16,
        _data_frames: u64,
        _parity_frames: u64,
    ) -> io::Result<()> {
        Ok(())
    }

    /// Returns the filesystem directory backing this storage engine, if any.
    /// Backends returning `Some(dir)` opt into crash-safe binary checkpoints.
    fn checkpoint_dir(&self) -> Option<&Path> {
        None
    }

    /// Atomically replaces a lane's entire WAL + parity files (write temp -> fdatasync ->
    /// atomic rename -> dir fsync) so a crash mid-compaction never corrupts the live WAL.
    fn replace_lane_atomic(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
    ) -> io::Result<()> {
        for (idx, frame) in data_frames.iter().enumerate() {
            self.write_frame(lane_id, idx as u64, frame)?;
        }
        for (sid, pframe) in parity_frames.iter().enumerate() {
            self.write_parity_frame(lane_id, sid as u64, pframe)?;
        }
        self.fdatasync_lane(lane_id)?;
        if !parity_frames.is_empty() {
            self.fdatasync_parity(lane_id)?;
        }
        self.truncate_lane(
            lane_id,
            data_frames.len() as u64,
            parity_frames.len() as u64,
        )
    }

    /// Reads `count` contiguous 4 KiB hot WAL frames starting at `start_idx`.
    /// Default implementation falls back to per-frame `read_frame` calls.
    fn read_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut frame = [0u8; FRAME_SIZE];
            if !self.read_frame(lane_id, start_idx + i as u64, &mut frame)? {
                break;
            }
            out.push(frame);
        }
        Ok(out)
    }

    /// Returns `true` if this backend supports immutable append-only cold extents
    /// (separate from the active hot WAL) with atomic superblock commits.
    ///
    /// Backends returning `false` (the default) continue to use `replace_lane_atomic`.
    fn supports_cold_extents(&self) -> bool {
        false
    }

    /// Reads the durable commit metadata for `lane_id`'s cold extent, if any exists.
    fn read_cold_extent_meta(&self, _lane_id: u16) -> io::Result<Option<ColdExtentMeta>> {
        Ok(None)
    }

    /// Reads a single 4 KiB frame from `lane_id`'s active cold extent.
    fn read_cold_frame(
        &self,
        _lane_id: u16,
        _frame_idx: u64,
        _out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        Ok(false)
    }

    /// Reads `count` contiguous 4 KiB frames from `lane_id`'s active cold extent.
    fn read_cold_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut frame = [0u8; FRAME_SIZE];
            if !self.read_cold_frame(lane_id, start_idx + i as u64, &mut frame)? {
                break;
            }
            out.push(frame);
        }
        Ok(out)
    }

    /// Reads the 4 KiB `GF(2^8)` parity frame for stripe `stripe_id` in `lane_id`'s
    /// active cold extent. For an unaligned trailing partial stripe, backends must
    /// return the durable `tail_parity` copy stored in the committed extent superblock.
    fn read_cold_parity_frame(
        &self,
        _lane_id: u16,
        _stripe_id: u64,
        _out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        Ok(false)
    }

    /// Persists a parity-repaired 4 KiB frame back into `lane_id`'s active cold extent.
    fn write_cold_frame(
        &self,
        _lane_id: u16,
        _frame_idx: u64,
        _frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        Ok(())
    }

    /// Flushes `lane_id`'s active cold extent data file (`fdatasync`).
    fn fdatasync_cold_extent(&self, _lane_id: u16) -> io::Result<()> {
        Ok(())
    }

    /// Truncates any uncommitted tail frames past the committed prefix in `lane_id`'s
    /// active cold extent (called during recovery after parity-healing).
    fn truncate_cold_extent(
        &self,
        _lane_id: u16,
        _data_frames: u64,
        _parity_frames: u64,
    ) -> io::Result<()> {
        Ok(())
    }

    /// Appends verified cold delta frames + parity frames to `lane_id`'s active cold
    /// extent, syncs both, atomically flips the extent superblock to `new_meta`, and
    /// truncates the active hot WAL files (since all live hot records are now durable
    /// inside the cold extent).
    fn commit_cold_delta(
        &self,
        _lane_id: u16,
        _base_data_frames: u64,
        _delta_data_frames: &[[u8; FRAME_SIZE]],
        _delta_parity_start_stripe: u64,
        _delta_parity_frames: &[[u8; FRAME_SIZE]],
        _new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "cold extents not supported by backend",
        ))
    }

    /// Writes a full new cold-extent generation (base build or major GC) into the
    /// inactive ping-pong slot, syncs both files, atomically flips the extent superblock
    /// to `new_meta`, truncates the active hot WAL, and clears the superseded slot.
    fn replace_cold_extent_atomic(
        &self,
        _lane_id: u16,
        _data_frames: &[[u8; FRAME_SIZE]],
        _parity_frames: &[[u8; FRAME_SIZE]],
        _new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "cold extents not supported by backend",
        ))
    }

    /// Returns `true` if this backend supports rotating the active hot WAL into an
    /// immutable sealed segment so foreground puts and commit flushes continue
    /// unblocked during cold-extent compaction.
    fn supports_hot_rotation(&self) -> bool {
        false
    }

    /// Returns `true` if `lane_id` currently has an immutable sealed hot segment
    /// awaiting cold compaction and retirement.
    fn has_sealed_hot_segment(&self, _lane_id: u16) -> io::Result<bool> {
        Ok(false)
    }

    /// Atomically rotates `lane_id`'s active hot WAL into an immutable sealed segment
    /// and opens a fresh empty active hot WAL for subsequent foreground flushes.
    ///
    /// Callers must guarantee no sealed segment currently exists for `lane_id`.
    fn rotate_hot_lane(&self, _lane_id: u16) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "hot WAL rotation not supported by backend",
        ))
    }

    /// [`Self::rotate_hot_lane`] without waiting for the new file names to be durable. They become
    /// so with the next [`Self::fdatasync_lane`] or [`Self::commit_staged`], whichever is first.
    /// The names of the old files moved out of the way are durable before the new ones go in.
    fn rotate_hot_lane_sync_later(&self, lane_id: u16) -> io::Result<()> {
        self.rotate_hot_lane(lane_id)
    }

    /// Returns the number of 4 KiB frames in `lane_id`'s sealed hot segment (`0` if none).
    fn sealed_frame_count(&self, _lane_id: u16) -> io::Result<u64> {
        Ok(0)
    }

    /// Reads `count` contiguous 4 KiB frames starting at `start_idx` from `lane_id`'s
    /// sealed hot segment.
    fn read_sealed_frames_batch(
        &self,
        _lane_id: u16,
        _start_idx: u64,
        _count: usize,
    ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
        Ok(Vec::new())
    }

    /// Reads the 4 KiB `GF(2^8)` parity frame for `stripe_id` from `lane_id`'s sealed
    /// hot segment.
    fn read_sealed_parity_frame(
        &self,
        _lane_id: u16,
        _stripe_id: u64,
        _out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        Ok(false)
    }

    /// Writes a 4 KiB `GF(2^8)` parity frame for `(lane_id, stripe_id)` into `lane_id`'s
    /// sealed hot segment.
    fn write_sealed_parity_frame(
        &self,
        _lane_id: u16,
        _stripe_id: u64,
        _frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        Ok(())
    }

    /// Flushes sealed hot parity frames for `lane_id` to durable storage.
    fn fdatasync_sealed_parity(&self, _lane_id: u16) -> io::Result<()> {
        Ok(())
    }

    /// Persists a parity-repaired 4 KiB frame back into `lane_id`'s sealed hot segment.
    fn write_sealed_frame(
        &self,
        _lane_id: u16,
        _frame_idx: u64,
        _frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        Ok(())
    }

    /// Flushes `lane_id`'s sealed hot segment data file (`fdatasync`).
    fn fdatasync_sealed_hot(&self, _lane_id: u16) -> io::Result<()> {
        Ok(())
    }

    /// Removes `lane_id`'s sealed hot segment and syncs the directory. Must only be
    /// called after every record in the sealed segment is durably committed to the
    /// cold extent.
    fn retire_sealed_hot_segment(&self, _lane_id: u16) -> io::Result<()> {
        Ok(())
    }

    /// Non-truncating variant of [`Self::commit_cold_delta`]: leaves the active hot
    /// WAL untouched so concurrent foreground flushes are never discarded.
    fn commit_cold_delta_no_truncate(
        &self,
        lane_id: u16,
        base_data_frames: u64,
        delta_data_frames: &[[u8; FRAME_SIZE]],
        delta_parity_start_stripe: u64,
        delta_parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.commit_cold_delta(
            lane_id,
            base_data_frames,
            delta_data_frames,
            delta_parity_start_stripe,
            delta_parity_frames,
            new_meta,
        )
    }

    /// Non-truncating variant of [`Self::replace_cold_extent_atomic`]: leaves the
    /// active hot WAL untouched so concurrent foreground flushes are never discarded.
    fn replace_cold_extent_atomic_no_truncate(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.replace_cold_extent_atomic(lane_id, data_frames, parity_frames, new_meta)
    }

    /// Returns `true` if cold data is stored as independently replaceable segments. The
    /// engine then never rewrites a whole lane, and `read_cold_extent_meta` only reports
    /// data written by an older version that has not been migrated yet.
    fn supports_cold_segments(&self) -> bool {
        false
    }

    /// Committed segments of `lane_id`, or `None` if it has never committed any.
    fn read_cold_manifest(&self, _lane_id: u16) -> io::Result<Option<ColdManifest>> {
        Ok(None)
    }

    /// Reads the data and parity frames of one committed segment.
    #[allow(clippy::type_complexity)]
    fn read_cold_segment(
        &self,
        _lane_id: u16,
        _segment: &ColdSegment,
    ) -> io::Result<(Vec<[u8; FRAME_SIZE]>, Vec<[u8; FRAME_SIZE]>)> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "cold segments not supported by backend",
        ))
    }

    /// Durably writes back one parity-repaired data frame of a committed segment.
    fn repair_cold_segment_frame(
        &self,
        _lane_id: u16,
        _segment: &ColdSegment,
        _frame_idx: u64,
        _frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        Ok(())
    }

    /// Durably adds and removes segments in one atomic step and returns the new manifest.
    /// A lane's first commit must also contain everything `read_cold_extent_meta` reported,
    /// which is discarded afterwards. The hot log is not touched.
    fn commit_cold_segments(
        &self,
        _lane_id: u16,
        _commit: &ColdCommit<'_>,
    ) -> io::Result<ColdManifest> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "cold segments not supported by backend",
        ))
    }

    /// Durably clears all space of `lane_id`'s cold file that no segment uses. It can hold old
    /// copies of any record that was ever moved by a compaction.
    fn wipe_free_cold_space(&self, _lane_id: u16) -> io::Result<()> {
        Ok(())
    }

    /// Whether the lanes of a purge can be committed together, in the steps below.
    fn supports_staged_commits(&self) -> bool {
        false
    }

    /// Writes out what [`Self::commit_cold_segments`] would commit, without waiting for the drive
    /// or changing what is committed.
    fn stage_cold_segments(&self, _lane_id: u16, _commit: &ColdCommit<'_>) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "staged commits not supported by backend"))
    }

    /// Durably commits what is staged for `lanes`. If this fails each may be committed after a
    /// crash, or not.
    fn commit_staged(&self, _lanes: &[u16]) -> io::Result<()> {
        Ok(())
    }

    /// Durably removes everything that the committed segments of `lanes` replaced: their sealed
    /// hot segments, the cold space that is free now, and any checkpoint older than them. All of
    /// what is in the sealed segments must be committed.
    fn drop_replaced(&self, _lanes: &[u16]) -> io::Result<()> {
        Ok(())
    }

    /// Identifies the committed cold data of `lane_id` as `(generation, data_frames)`.
    fn cold_version(&self, lane_id: u16) -> io::Result<Option<(u64, u64)>> {
        if let Some(m) = self.read_cold_manifest(lane_id)? {
            return Ok(Some((m.generation, m.data_frames())));
        }
        Ok(self
            .read_cold_extent_meta(lane_id)?
            .map(|m| (m.generation, m.data_frames)))
    }
}

/// Makes `start..end` of `file` read as zeros, giving the space back where possible.
pub(crate) fn clear_range(file: &File, start: u64, end: u64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let mode = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
        // SAFETY: takes an open descriptor and plain numbers.
        if unsafe { libc::fallocate(file.as_raw_fd(), mode, start as _, (end - start) as _) } == 0 {
            return Ok(());
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let hole = libc::fpunchhole_t { fp_flags: 0, reserved: 0, fp_offset: start as _, fp_length: (end - start) as _ };
        // SAFETY: takes an open descriptor and a pointer to `hole`, which outlives the call.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PUNCHHOLE, &hole) } == 0 {
            return Ok(());
        }
    }
    // Not every file system can punch holes.
    let zeros = [0u8; 16 * FRAME_SIZE];
    let mut at = start;
    while at < end {
        let n = (end - at).min(zeros.len() as u64);
        file.write_all_at(&zeros[..n as usize], at)?;
        at += n;
    }
    Ok(())
}

/// The size of the pieces that large reads are split into.
const IO_PIECE_FRAMES: usize = 1024;

/// Reads `count` frames that begin at frame `start`.
fn read_frames_at(file: &File, start: u64, count: usize) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
    let mut frames = vec![[0u8; FRAME_SIZE]; count];
    let pieces: Vec<_> = frames.chunks_mut(IO_PIECE_FRAMES).map(Mutex::new).zip(0u64..).collect();
    in_parallel(&pieces, |(piece, at)| {
        let at = start + at * IO_PIECE_FRAMES as u64;
        file.read_exact_at(piece.lock().unwrap().as_flattened_mut(), at * FRAME_SIZE as u64)
    })
    .into_iter()
    .collect::<io::Result<()>>()?;
    drop(pieces);
    Ok(frames)
}

/// Replaces `.ext` once a lane has moved to segments, so that a build that does not know
/// about segments refuses to open the directory instead of missing the data in them.
const EXT_MOVED_TO_SEGMENTS: &[u8] = b"KOMOVED1: cold data is in .cold; open with a newer version";

#[derive(Default)]
struct ColdSegmentSlot {
    manifest: Option<ColdManifest>,
    file: Option<Arc<File>>,
    /// Manifests whose commit failed in a way that may still have reached the disk.
    uncertain: Vec<ColdManifest>,
    /// Written to the `.next` file but not committed yet. Also in `uncertain`.
    staged: Option<(ColdManifest, Arc<File>)>,
    /// The committed manifest is still only in the `.next` file, which must not be written to.
    next_is_live: bool,
    /// The free space of `file` may hold old records. Not known after opening.
    free_dirty: bool,
    /// The cold files from before there were segments are gone, and [`EXT_MOVED_TO_SEGMENTS`] is
    /// in place.
    migrated: bool,
}

impl ColdSegmentSlot {
    /// The free ranges of `file`, in frames, and its length in bytes.
    fn free_ranges(&self, file: &File) -> io::Result<(Vec<(u64, u64)>, u64)> {
        let len = file.metadata()?.len();
        let mut used: Vec<(u64, u64)> = self
            .manifest
            .iter()
            .chain(&self.uncertain)
            .flat_map(|m| m.segments.iter().map(|s| (s.offset, s.end())))
            .collect();
        used.push((len.div_ceil(FRAME_SIZE as u64), u64::MAX));
        used.sort_unstable();
        let mut at = 0;
        let mut free = Vec::new();
        for (start, end) in used {
            if start > at {
                free.push((at, start));
            }
            at = at.max(end);
        }
        Ok((free, len))
    }

    /// Clears what no segment uses. Returns the file if that has to be synced.
    fn clear_free_space(&self) -> io::Result<Option<Arc<File>>> {
        let Some(file) = self.file.as_ref().filter(|_| self.free_dirty) else {
            return Ok(None);
        };
        let size = FRAME_SIZE as u64;
        let (mut free, len) = self.free_ranges(file)?;
        if let Some(&(start, end)) = free.last()
            && end * size >= len
        {
            free.pop();
            file.set_len(start * size)?;
        }
        for (start, end) in free {
            clear_range(file, start * size, end * size)?;
        }
        Ok(Some(Arc::clone(file)))
    }
}

struct ColdLaneSlot {
    meta: Option<ColdExtentMeta>,
    data_file: Option<File>,
    parity_file: Option<File>,
}

struct SealedLaneSlot {
    data_file: Arc<File>,
    parity_file: Option<Arc<File>>,
}

/// Real Linux filesystem backend: one WAL file + one parity file per lane,
/// using `pwrite`/`pread` and per-lane `fdatasync` (`File::sync_data`), plus
/// ping-pong immutable cold extents (`wal_lane_XX.seg{0,1}.{log,par}`) committed
/// via atomic superblock (`wal_lane_XX.ext`) and an optional immutable sealed
/// hot segment (`wal_lane_XX.seal.{log,par}`) for non-blocking compaction.
pub struct FileBackend {
    dir: PathBuf,
    /// Exclusive lock on `<dir>/kiban.lock`, held for the whole lifetime of the backend.
    /// Never unlinked; dropping the file releases the OS lock.
    _lock: File,
    lanes: Vec<Mutex<Arc<File>>>,
    parities: Vec<Mutex<Arc<File>>>,
    cold: Vec<Mutex<ColdLaneSlot>>,
    segments: Vec<Mutex<ColdSegmentSlot>>,
    sealed: Vec<Mutex<Option<SealedLaneSlot>>>,
    /// Set while a lane's active file name may not be durable yet (a rotation's directory
    /// sync is pending or failed). `fdatasync_lane` syncs the directory before reporting
    /// success, so no write is acknowledged into a file a crash could unlink.
    dir_dirty: Vec<AtomicBool>,
    /// Set while a lane's active file has writes that no `fdatasync` covered. Not known after
    /// opening.
    unsynced: Vec<AtomicBool>,
    /// Set while files may have been removed or renamed that a crash could bring back.
    names_unsynced: AtomicBool,
    /// Whether the superblock has [`META_MAGIC_2`].
    third_slot: Mutex<bool>,
    checkpoints: Arc<CheckpointGate>,
}

/// Retries a rename while the file system refuses it for a moment. An error can last longer
/// than one call, and leaving half of a rotation in place would make the open state disagree
/// with the names on disk.
fn retry_rename(
    rename: &mut impl FnMut(&Path, &Path) -> io::Result<()>,
    from: &Path,
    to: &Path,
) -> io::Result<()> {
    const ATTEMPTS: usize = 8;
    let mut last = None;
    for _ in 0..ATTEMPTS {
        match rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) => last = Some(e),
        }
    }
    Err(last.expect("at least one attempt"))
}

/// Runs `syncs` at the same time. The drive takes about as long for all of them as for one.
fn sync_together(syncs: Vec<Box<dyn FnOnce() -> io::Result<()> + Send + '_>>) -> io::Result<()> {
    const MAX_THREADS: usize = 16;
    let threads = syncs.len().min(MAX_THREADS);
    let queue = Mutex::new(syncs.into_iter());
    // All are tried even if one fails, so that none is left waiting for a sync nobody makes.
    let work = || {
        let mut result = Ok(());
        loop {
            let next = queue.lock().unwrap().next();
            let Some(sync) = next else { return result };
            result = result.and(sync());
        }
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads).map(|_| scope.spawn(work)).collect();
        let own = work();
        others.into_iter().map(|t| t.join().unwrap()).fold(own, io::Result::and)
    })
}

impl FileBackend {
    /// Opens or creates `num_lanes` WAL lane files + parity files in `dir`,
    /// persisting and validating `kiban_omega.meta` (`num_lanes` superblock) and
    /// `fsync`-ing the directory so newly created WAL entries survive power loss.
    pub fn open(dir: &Path, num_lanes: usize) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        // Take the store lock before reading metadata, recovering WAL files, or
        // touching any staging files.
        let lock = acquire_store_lock(dir)?;
        let meta_path = dir.join("kiban_omega.meta");
        let mut third_slot = false;
        if meta_path.exists() {
            let mut meta = File::open(&meta_path)?;
            read_from_disk(&meta);
            let mut buf = [0u8; 16];
            meta.read_exact(&mut buf)?;
            third_slot = &buf[0..8] == META_MAGIC_2;
            if !third_slot && &buf[0..8] != META_MAGIC {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt kiban_omega.meta superblock magic",
                ));
            }
            let stored_lanes = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
            let stored_crc = u32::from_le_bytes(buf[12..16].try_into().unwrap());
            if fast_crc32(&buf[0..12]) != stored_crc {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt kiban_omega.meta superblock checksum",
                ));
            }
            if stored_lanes != num_lanes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "num_lanes mismatch: database created with {stored_lanes} lanes, opened with {num_lanes}"
                    ),
                ));
            }
        } else {
            write_superblock(dir, META_MAGIC, num_lanes)?;
        }

        let mut lanes = Vec::with_capacity(num_lanes);
        let mut parities = Vec::with_capacity(num_lanes);
        let mut cold = Vec::with_capacity(num_lanes);
        let mut segments = Vec::with_capacity(num_lanes);
        let mut sealed = Vec::with_capacity(num_lanes);
        for id in 0..num_lanes {
            let wal_path = dir.join(format!("wal_lane_{id:02}.log"));
            let par_path = dir.join(format!("wal_lane_{id:02}.par"));
            let seal_wal_path = dir.join(format!("wal_lane_{id:02}.seal.log"));
            let seal_par_path = dir.join(format!("wal_lane_{id:02}.seal.par"));
            let tmp_wal_path = dir.join(format!("wal_lane_{id:02}.log.new"));
            let tmp_par_path = dir.join(format!("wal_lane_{id:02}.par.new"));

            // Clean up any leftover staging files from a crash mid-rotate. Those of
            // `replace_lane_atomic` hold records.
            let _ = std::fs::remove_file(&tmp_wal_path);
            let _ = std::fs::remove_file(&tmp_par_path);
            for kind in ["log", "par"] {
                let _ = std::fs::remove_file(dir.join(format!("wal_lane_{id:02}.{kind}.tmp")));
            }

            // If a crash occurred between renaming `.par -> .seal.par` and
            // `.log -> .seal.log`, restore `.seal.par` back to `.par`.
            if !seal_wal_path.exists() && seal_par_path.exists() {
                if !par_path.exists() {
                    std::fs::rename(&seal_par_path, &par_path)?;
                } else {
                    let _ = std::fs::remove_file(&seal_par_path);
                }
            }

            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(wal_path)?;
            read_from_disk(&f);
            lanes.push(Mutex::new(Arc::new(f)));

            let pf = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(par_path)?;
            read_from_disk(&pf);
            parities.push(Mutex::new(Arc::new(pf)));

            let seal_slot = if seal_wal_path.exists() {
                let data_file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&seal_wal_path)?;
                read_from_disk(&data_file);
                let parity_file = if seal_par_path.exists() {
                    let parity = OpenOptions::new().read(true).write(true).open(&seal_par_path)?;
                    read_from_disk(&parity);
                    Some(parity)
                } else {
                    None
                };
                Some(SealedLaneSlot {
                    data_file: Arc::new(data_file),
                    parity_file: parity_file.map(Arc::new),
                })
            } else {
                None
            };
            sealed.push(Mutex::new(seal_slot));

            let manifest_path = dir.join(format!("wal_lane_{id:02}.cold.manifest"));
            let manifest = match read_file_from_disk(&manifest_path) {
                Ok(raw) => Some(ColdManifest::decode(&raw)?),
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            let manifest = match Self::adopt_staged(dir, id as u16, manifest.as_ref())? {
                Some(newer) => Some(newer),
                None => manifest,
            };
            let migrated = manifest.is_some();
            let cold_path = dir.join(format!("wal_lane_{id:02}.cold"));
            if migrated {
                Self::retire_legacy_cold_files(dir, id as u16)?;
            }
            let file = match OpenOptions::new().read(true).write(true).open(cold_path) {
                Ok(file) => {
                    read_from_disk(&file);
                    Some(Arc::new(file))
                }
                // Without a manifest it is what a commit that did not happen left behind, if that.
                Err(e) if !migrated && e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            segments.push(Mutex::new(ColdSegmentSlot {
                manifest,
                free_dirty: file.is_some(),
                migrated,
                file,
                ..ColdSegmentSlot::default()
            }));

            let ext_path = dir.join(format!("wal_lane_{id:02}.ext"));
            let slot = if !migrated && ext_path.exists() {
                let raw = read_file_from_disk(&ext_path)?;
                let meta = ColdExtentMeta::decode(&raw)?;
                let active = (meta.generation & 1) as u8;
                let data_path = dir.join(format!("wal_lane_{id:02}.seg{active}.log"));
                let par_path = dir.join(format!("wal_lane_{id:02}.seg{active}.par"));
                let data_file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(data_path)?;
                read_from_disk(&data_file);
                let parity_file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(par_path)?;
                read_from_disk(&parity_file);
                ColdLaneSlot {
                    meta: Some(meta),
                    data_file: Some(data_file),
                    parity_file: Some(parity_file),
                }
            } else {
                ColdLaneSlot {
                    meta: None,
                    data_file: None,
                    parity_file: None,
                }
            };
            cold.push(Mutex::new(slot));
        }
        sync_dir(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            _lock: lock,
            lanes,
            parities,
            cold,
            segments,
            sealed,
            dir_dirty: (0..num_lanes).map(|_| AtomicBool::new(false)).collect(),
            unsynced: (0..num_lanes).map(|_| AtomicBool::new(true)).collect(),
            names_unsynced: AtomicBool::new(false),
            third_slot: Mutex::new(third_slot),
            checkpoints: CheckpointGate::of(dir, num_lanes),
        })
    }

    fn manifest_name(lane_id: u16) -> String {
        format!("wal_lane_{lane_id:02}.cold.manifest")
    }

    /// Where a manifest is written before [`StorageBackend::commit_staged`]. Unlike `.tmp` files
    /// this one counts, once it and the segments it adds are whole.
    fn next_manifest_name(lane_id: u16) -> String {
        format!("wal_lane_{lane_id:02}.cold.manifest.next")
    }

    /// Completes a staged commit that a crash interrupted, if all of it had reached the disk, and
    /// removes it otherwise. Only complete ones can have been followed by the removal of what they
    /// replace.
    fn adopt_staged(
        dir: &Path,
        lane_id: u16,
        committed: Option<&ColdManifest>,
    ) -> io::Result<Option<ColdManifest>> {
        let next_path = dir.join(Self::next_manifest_name(lane_id));
        let raw = match read_file_from_disk(&next_path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let next = ColdManifest::decode(&raw)
            .ok()
            .filter(|next| committed.is_none_or(|m| next.generation > m.generation));
        if let Some(next) = next {
            let cold = OpenOptions::new()
                .read(true)
                .write(true)
                .open(dir.join(format!("wal_lane_{lane_id:02}.cold")));
            let first_new = committed.map_or(0, |m| m.next_id);
            let cold = match cold {
                Ok(file) => {
                    read_from_disk(&file);
                    Some(file)
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            let mut whole = cold.is_some();
            for segment in next.segments.iter().filter(|s| s.id >= first_new) {
                whole = whole && segment.is_whole(lane_id, cold.as_ref().expect("checked first"))?;
            }
            if let Some(cold) = cold.filter(|_| whole) {
                // Write back what was read from the disk. A failed sync in an earlier process can
                // leave clean pages that no later sync writes, so a plain sync of them promises
                // nothing.
                for segment in next.segments.iter().filter(|s| s.id >= first_new) {
                    let mut frames = vec![[0u8; FRAME_SIZE]; segment.frames() as usize];
                    let at = segment.offset * FRAME_SIZE as u64;
                    cold.read_exact_at(frames.as_flattened_mut(), at)?;
                    cold.write_all_at(frames.as_flattened(), at)?;
                }
                cold.sync_data()?;
                let next_file = OpenOptions::new().write(true).open(&next_path)?;
                next_file.set_len(raw.len() as u64)?;
                next_file.write_all_at(&raw, 0)?;
                next_file.sync_data()?;
                std::fs::rename(&next_path, dir.join(Self::manifest_name(lane_id)))?;
                sync_dir(dir)?;
                return Ok(Some(next));
            }
        }
        std::fs::remove_file(&next_path)?;
        Ok(None)
    }

    /// Writes the segments that `commit` adds to free space, and returns the manifest it leads to.
    fn write_segments(
        &self,
        lane_id: u16,
        slot: &mut ColdSegmentSlot,
        commit: &ColdCommit<'_>,
    ) -> io::Result<ColdManifest> {
        let mut base = slot.manifest.clone().unwrap_or_default();
        if slot.manifest.is_none() {
            // Keep `cold_version` moving forward across the change of format.
            let old = self.cold[lane_id as usize].lock().unwrap().meta;
            base.generation = old.map_or(0, |m| m.generation);
        }
        let mut reserved = Vec::new();
        for u in &slot.uncertain {
            base.generation = base.generation.max(u.generation);
            reserved.extend(u.segments.iter().map(|s| (s.offset, s.end())));
        }
        let new = commit.plan(&base, &reserved);

        if slot.file.is_none() {
            slot.file = Some(Arc::new(
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(self.dir.join(format!("wal_lane_{lane_id:02}.cold")))?,
            ));
        }
        let file = slot.file.as_ref().expect("opened above");
        // If a write fails, what it left there belongs to nobody. If the commit fails, `uncertain`
        // has it.
        let dirty = slot.free_dirty | !commit.remove.is_empty();
        slot.free_dirty = true;
        for s in new.segments.iter().filter(|s| s.id >= base.next_id) {
            let img = &commit.add[(s.id - base.next_id) as usize];
            let offset = s.offset * FRAME_SIZE as u64;
            file.write_all_at(img.data.as_flattened(), offset)?;
            file.write_all_at(
                img.parity.as_flattened(),
                offset + s.data_frames * FRAME_SIZE as u64,
            )?;
        }
        slot.free_dirty = dirty;
        Ok(new)
    }

    /// Makes a manifest that is durable under its `.next` name the committed one. The new name is
    /// durable once the directory is synced; until then a crash leaves one name or the other.
    fn publish(&self, lane_id: u16, slot: &mut ColdSegmentSlot) -> io::Result<()> {
        if slot.next_is_live {
            std::fs::rename(
                self.dir.join(Self::next_manifest_name(lane_id)),
                self.dir.join(Self::manifest_name(lane_id)),
            )?;
            slot.next_is_live = false;
            self.names_unsynced.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Finishes the last commit, if that is still to do: the `.next` file is about to be written
    /// again, or about to become older than the manifest.
    fn settle(&self, lane_id: u16, slot: &mut ColdSegmentSlot) -> io::Result<()> {
        self.publish(lane_id, slot)?;
        self.sync_names()
    }

    fn sync_names(&self) -> io::Result<()> {
        // Cleared first: a change that comes later may miss this sync.
        if self.names_unsynced.swap(false, Ordering::AcqRel) {
            sync_dir(&self.dir).inspect_err(|_| self.names_unsynced.store(true, Ordering::Release))?;
        }
        Ok(())
    }

    /// Forgets a lane's cold data from before there were segments, which are committed now.
    fn finish_migration(&self, lane_id: u16) -> io::Result<()> {
        *self.cold[lane_id as usize].lock().unwrap() =
            ColdLaneSlot { meta: None, data_file: None, parity_file: None };
        Self::retire_legacy_cold_files(&self.dir, lane_id)
    }

    /// Closes a lane that never had such data to earlier versions. The directory is not synced yet.
    ///
    /// The content does not have to be: they refuse to open a store where it is damaged or missing
    /// just as well, and this version writes it again.
    fn mark_migrated(&self, lane_id: u16) -> io::Result<()> {
        let ext = self.dir.join(format!("wal_lane_{lane_id:02}.ext"));
        let tmp = self.dir.join(format!("wal_lane_{lane_id:02}.ext.tmp"));
        std::fs::write(&tmp, EXT_MOVED_TO_SEGMENTS)?;
        std::fs::rename(&tmp, ext)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn write_ext_meta_atomic(&self, lane_id: u16, meta: &ColdExtentMeta) -> io::Result<()> {
        write_file_atomic(&self.dir, &format!("wal_lane_{lane_id:02}.ext"), &meta.encode())
    }

    /// Discards a lane's pre-segment cold files. Only valid once a manifest is durable.
    fn retire_legacy_cold_files(dir: &Path, lane_id: u16) -> io::Result<()> {
        let ext = format!("wal_lane_{lane_id:02}.ext");
        if std::fs::read(dir.join(&ext)).ok().as_deref() != Some(EXT_MOVED_TO_SEGMENTS) {
            write_file_atomic(dir, &ext, EXT_MOVED_TO_SEGMENTS)?;
        }
        for slot in 0..2 {
            for kind in ["log", "par"] {
                match std::fs::remove_file(dir.join(format!("wal_lane_{lane_id:02}.seg{slot}.{kind}"))) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// [`Self::sync_names`] makes it durable.
    fn remove_sealed_hot_segment(&self, lane_id: u16) -> io::Result<()> {
        let mut seal_guard = self.sealed[lane_id as usize].lock().unwrap();
        for kind in ["log", "par"] {
            match std::fs::remove_file(self.dir.join(format!("wal_lane_{lane_id:02}.seal.{kind}"))) {
                Ok(()) => self.names_unsynced.store(true, Ordering::Release),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        *seal_guard = None;
        Ok(())
    }

    fn truncate_hot_lane_zero(&self, lane_id: u16) -> io::Result<()> {
        // Called only AFTER the cold-extent superblock `.ext` is durably renamed
        // and dir-synced. Reclaiming the superseded hot WAL does not require an
        // extra flush barrier on the compaction critical path: if power fails
        // before truncation persists, recovery replays hot first then cold so
        // compressed cold records win equal-stamp ties and newer hot writes win.
        {
            let f = self.lanes[lane_id as usize].lock().unwrap();
            f.set_len(0)?;
        }
        {
            let pf = self.parities[lane_id as usize].lock().unwrap();
            pf.set_len(0)?;
        }
        Ok(())
    }

    fn seg_data_path(&self, lane_id: u16, slot: u8) -> PathBuf {
        self.dir.join(format!("wal_lane_{lane_id:02}.seg{slot}.log"))
    }

    fn sync_dir_if_dirty(&self, lane_id: u16) -> io::Result<()> {
        let dirty = &self.dir_dirty[lane_id as usize];
        if dirty.load(Ordering::Acquire) {
            sync_dir(&self.dir)?;
            dirty.store(false, Ordering::Release);
        }
        Ok(())
    }

    fn seg_parity_path(&self, lane_id: u16, slot: u8) -> PathBuf {
        self.dir.join(format!("wal_lane_{lane_id:02}.seg{slot}.par"))
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_cold_delta_inner(
        &self,
        lane_id: u16,
        base_data_frames: u64,
        delta_data_frames: &[[u8; FRAME_SIZE]],
        delta_parity_start_stripe: u64,
        delta_parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
        truncate_hot: bool,
    ) -> io::Result<()> {
        let mut g = self.cold[lane_id as usize].lock().unwrap();
        let old_meta = g.meta.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "commit_cold_delta requires an existing cold extent",
            )
        })?;
        if old_meta.generation != new_meta.generation || old_meta.data_frames != base_data_frames {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "commit_cold_delta metadata mismatch",
            ));
        }
        let data_file = g.data_file.as_ref().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "cold extent data file not open")
        })?;
        let parity_file = g.parity_file.as_ref().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "cold extent parity file not open")
        })?;

        if !delta_data_frames.is_empty() {
            data_file.write_all_at(
                delta_data_frames.as_flattened(),
                base_data_frames * FRAME_SIZE as u64,
            )?;
            data_file.sync_data()?;
        }
        if !delta_parity_frames.is_empty() {
            parity_file.write_all_at(
                delta_parity_frames.as_flattened(),
                delta_parity_start_stripe * FRAME_SIZE as u64,
            )?;
            parity_file.sync_data()?;
        }
        // Atomic commit point: flips committed length, watermark, and boundary tail parity.
        self.write_ext_meta_atomic(lane_id, new_meta)?;
        g.meta = Some(*new_meta);
        drop(g);

        if truncate_hot {
            self.truncate_hot_lane_zero(lane_id)?;
        }
        Ok(())
    }

    fn replace_cold_extent_atomic_inner(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
        truncate_hot: bool,
    ) -> io::Result<()> {
        let mut g = self.cold[lane_id as usize].lock().unwrap();
        if let Some(old) = g.meta
            && new_meta.generation != old.generation.wrapping_add(1)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "replace_cold_extent_atomic requires generation + 1",
            ));
        }
        let new_slot = (new_meta.generation & 1) as u8;
        let old_slot = new_slot ^ 1;
        let data_path = self.seg_data_path(lane_id, new_slot);
        let par_path = self.seg_parity_path(lane_id, new_slot);

        let stage = |path: &Path, frames: &[[u8; FRAME_SIZE]]| -> io::Result<File> {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)?;
            if !frames.is_empty() {
                file.write_all(frames.as_flattened())?;
            }
            file.sync_data()?;
            Ok(file)
        };
        let new_data_file = stage(&data_path, data_frames)?;
        let new_parity_file = stage(&par_path, parity_frames)?;

        // Single atomic superblock rename switches from old_slot to new_slot.
        self.write_ext_meta_atomic(lane_id, new_meta)?;
        g.meta = Some(*new_meta);
        g.data_file = Some(new_data_file);
        g.parity_file = Some(new_parity_file);
        drop(g);

        if truncate_hot {
            self.truncate_hot_lane_zero(lane_id)?;
        }

        // Reclaim obsolete ping-pong slot data blocks without unlinking inodes.
        for obsolete in [
            self.seg_data_path(lane_id, old_slot),
            self.seg_parity_path(lane_id, old_slot),
        ] {
            if obsolete.exists()
                && let Ok(f) = OpenOptions::new().write(true).open(&obsolete)
            {
                let _ = f.set_len(0);
            }
        }
        Ok(())
    }
}

impl FileBackend {
    fn rotate_hot_lane_with(
        &self,
        lane_id: u16,
        mut rename: impl FnMut(&Path, &Path) -> io::Result<()>,
    ) -> io::Result<()> {
        let idx = lane_id as usize;
        let wal_path = self.dir.join(format!("wal_lane_{lane_id:02}.log"));
        let par_path = self.dir.join(format!("wal_lane_{lane_id:02}.par"));
        let seal_wal_path = self.dir.join(format!("wal_lane_{lane_id:02}.seal.log"));
        let seal_par_path = self.dir.join(format!("wal_lane_{lane_id:02}.seal.par"));
        let tmp_wal_path = self.dir.join(format!("wal_lane_{lane_id:02}.log.new"));
        let tmp_par_path = self.dir.join(format!("wal_lane_{lane_id:02}.par.new"));

        let mut lane_guard = self.lanes[idx].lock().unwrap();
        let mut par_guard = self.parities[idx].lock().unwrap();
        let mut seal_guard = self.sealed[idx].lock().unwrap();
        if seal_guard.is_some() || seal_wal_path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("sealed hot segment already exists for lane {lane_id}"),
            ));
        }

        // Ensure the segment being sealed is durable before renaming it out. It usually is: the
        // engine has just flushed the lane.
        if self.unsynced[idx].load(Ordering::Acquire) {
            lane_guard.sync_data()?;
            self.unsynced[idx].store(false, Ordering::Release);
        }

        // Pre-create fresh empty active files before touching the live paths.
        let new_wal = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_wal_path)?;
        let new_par = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_par_path)?;

        let (mut par_moved, mut log_moved, mut new_log_in) = (false, false, false);
        let rotated = (|| -> io::Result<()> {
            // Rename parity first so a crash between the two renames leaves `.log`
            // intact and `open()` restores `.seal.par -> .par`.
            rename(&par_path, &seal_par_path)?;
            par_moved = true;
            rename(&wal_path, &seal_wal_path)?;
            log_moved = true;

            // Strict POSIX filesystems may persist the rename that installs a fresh active file
            // while dropping the earlier rename that moved the old file to its seal name. That
            // would lose confirmed records. Make the sealed names durable before installing the
            // new ones.
            sync_dir(&self.dir)?;

            // Install the fresh empty active files.
            rename(&tmp_wal_path, &wal_path)?;
            new_log_in = true;
            rename(&tmp_par_path, &par_path)?;
            Ok(())
        })();
        let Err(original) = rotated else {
            self.dir_dirty[idx].store(true, Ordering::Release);
            let sealed_data = std::mem::replace(&mut *lane_guard, Arc::new(new_wal));
            let sealed_par = std::mem::replace(&mut *par_guard, Arc::new(new_par));
            *seal_guard = Some(SealedLaneSlot {
                data_file: sealed_data,
                parity_file: Some(sealed_par),
            });
            return Ok(());
        };

        if new_log_in {
            // The old segment is already sealed and the fresh active log is in place. Finish
            // installing its parity file instead of putting the old names back, which could
            // leave the open handles pointing at files with other names.
            if retry_rename(&mut rename, &tmp_par_path, &par_path).is_err() {
                return Err(original);
            }
            self.dir_dirty[idx].store(true, Ordering::Release);
            let sealed_data = std::mem::replace(&mut *lane_guard, Arc::new(new_wal));
            let sealed_par = std::mem::replace(&mut *par_guard, Arc::new(new_par));
            *seal_guard = Some(SealedLaneSlot {
                data_file: sealed_data,
                parity_file: Some(sealed_par),
            });
            return Err(original);
        }

        // The swap never installed a new active log. Put the old names back.
        if log_moved && retry_rename(&mut rename, &seal_wal_path, &wal_path).is_err() {
            return Err(original);
        }
        if par_moved && retry_rename(&mut rename, &seal_par_path, &par_path).is_err() {
            return Err(original);
        }
        let _ = std::fs::remove_file(&tmp_wal_path);
        let _ = std::fs::remove_file(&tmp_par_path);
        Err(original)
    }
}

impl StorageBackend for FileBackend {
    fn write_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        let f = self.lanes[lane_id as usize].lock().unwrap();
        self.unsynced[lane_id as usize].store(true, Ordering::Release);
        f.write_all_at(frame, frame_idx * FRAME_SIZE as u64)
    }

    fn use_third_slot(&self) -> io::Result<()> {
        let mut used = self.third_slot.lock().unwrap();
        if !*used {
            write_superblock(&self.dir, META_MAGIC_2, self.lanes.len())?;
            sync_dir(&self.dir)?;
            *used = true;
        }
        Ok(())
    }

    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
        // Not under the lock: `write_frame` goes on meanwhile.
        let unsynced = &self.unsynced[lane_id as usize];
        let f = {
            let f = self.lanes[lane_id as usize].lock().unwrap();
            // Cleared first: a write that comes during the sync may miss it.
            unsynced.store(false, Ordering::Release);
            f.clone()
        };
        f.sync_data().inspect_err(|_| unsynced.store(true, Ordering::Release))?;
        self.sync_dir_if_dirty(lane_id)
    }

    fn read_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        let f = self.lanes[lane_id as usize].lock().unwrap();
        let len = f.metadata()?.len();
        let off = frame_idx * FRAME_SIZE as u64;
        if off + FRAME_SIZE as u64 > len {
            return Ok(false);
        }
        f.read_exact_at(out, off)?;
        Ok(true)
    }

    fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        let f = self.lanes[lane_id as usize].lock().unwrap();
        Ok(f.metadata()?.len() / FRAME_SIZE as u64)
    }

    fn write_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        let f = self.parities[lane_id as usize].lock().unwrap();
        f.write_all_at(frame, stripe_id * FRAME_SIZE as u64)
    }

    fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
        let f = self.parities[lane_id as usize].lock().unwrap().clone();
        f.sync_data()
    }

    fn read_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        let f = self.parities[lane_id as usize].lock().unwrap();
        let len = f.metadata()?.len();
        let off = stripe_id * FRAME_SIZE as u64;
        if off + FRAME_SIZE as u64 > len {
            return Ok(false);
        }
        f.read_exact_at(out, off)?;
        Ok(true)
    }

    fn truncate_lane(&self, lane_id: u16, data_frames: u64, parity_frames: u64) -> io::Result<()> {
        {
            let f = self.lanes[lane_id as usize].lock().unwrap();
            f.set_len(data_frames * FRAME_SIZE as u64)?;
            f.sync_data()?;
        }
        {
            let pf = self.parities[lane_id as usize].lock().unwrap();
            pf.set_len(parity_frames * FRAME_SIZE as u64)?;
            pf.sync_data()?;
        }
        Ok(())
    }

    fn checkpoint_dir(&self) -> Option<&Path> {
        Some(&self.dir)
    }

    fn replace_lane_atomic(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
    ) -> io::Result<()> {
        let wal_tmp = self.dir.join(format!("wal_lane_{lane_id:02}.log.tmp"));
        let wal_final = self.dir.join(format!("wal_lane_{lane_id:02}.log"));
        let par_tmp = self.dir.join(format!("wal_lane_{lane_id:02}.par.tmp"));
        let par_final = self.dir.join(format!("wal_lane_{lane_id:02}.par"));

        // Frames are already contiguous. Avoid a syscall per 4 KiB frame and
        // keep both descriptors open across rename for subsequent positional I/O.
        let stage = |path: &Path, frames: &[[u8; FRAME_SIZE]]| -> io::Result<File> {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)?;
            file.write_all(frames.as_flattened())?;
            file.sync_data()?;
            Ok(file)
        };
        let data = stage(&wal_tmp, data_frames)?;
        let parity = stage(&par_tmp, parity_frames)?;

        let mut lane_guard = self.lanes[lane_id as usize].lock().unwrap();
        let mut par_guard = self.parities[lane_id as usize].lock().unwrap();
        std::fs::rename(&wal_tmp, &wal_final)?;
        std::fs::rename(&par_tmp, &par_final)?;
        sync_dir(&self.dir)?;

        *lane_guard = Arc::new(data);
        *par_guard = Arc::new(parity);
        Ok(())
    }

    fn read_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let f = self.lanes[lane_id as usize].lock().unwrap();
        let len = f.metadata()?.len();
        let off = start_idx * FRAME_SIZE as u64;
        if off >= len {
            return Ok(Vec::new());
        }
        let avail = ((len - off) / FRAME_SIZE as u64) as usize;
        let to_read = count.min(avail);
        let mut frames = vec![[0u8; FRAME_SIZE]; to_read];
        f.read_exact_at(frames.as_flattened_mut(), off)?;
        Ok(frames)
    }

    fn supports_cold_extents(&self) -> bool {
        true
    }

    fn read_cold_extent_meta(&self, lane_id: u16) -> io::Result<Option<ColdExtentMeta>> {
        let g = self.cold[lane_id as usize].lock().unwrap();
        Ok(g.meta)
    }

    fn read_cold_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        let g = self.cold[lane_id as usize].lock().unwrap();
        let (Some(meta), Some(f)) = (g.meta, g.data_file.as_ref()) else {
            return Ok(false);
        };
        if frame_idx >= meta.data_frames {
            return Ok(false);
        }
        let off = frame_idx * FRAME_SIZE as u64;
        let len = f.metadata()?.len();
        if off + FRAME_SIZE as u64 > len {
            return Ok(false);
        }
        f.read_exact_at(out, off)?;
        Ok(true)
    }

    fn read_cold_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let g = self.cold[lane_id as usize].lock().unwrap();
        let (Some(meta), Some(f)) = (g.meta, g.data_file.as_ref()) else {
            return Ok(Vec::new());
        };
        if start_idx >= meta.data_frames {
            return Ok(Vec::new());
        }
        let file_frames = f.metadata()?.len() / FRAME_SIZE as u64;
        let limit = meta.data_frames.min(file_frames);
        if start_idx >= limit {
            return Ok(Vec::new());
        }
        let to_read = count.min((limit - start_idx) as usize);
        let mut frames = vec![[0u8; FRAME_SIZE]; to_read];
        f.read_exact_at(frames.as_flattened_mut(), start_idx * FRAME_SIZE as u64)?;
        Ok(frames)
    }

    fn read_cold_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        let g = self.cold[lane_id as usize].lock().unwrap();
        let (Some(meta), Some(pf)) = (g.meta, g.parity_file.as_ref()) else {
            return Ok(false);
        };
        // If the committed prefix ends mid-stripe, serve its parity from the atomic
        // superblock rather than `.par` (which an interrupted delta append may have overwritten).
        if !meta.data_frames.is_multiple_of(PARITY_STRIPE_K as u64)
            && stripe_id == meta.data_frames / PARITY_STRIPE_K as u64
            && let Some(tp) = meta.tail_parity
        {
            *out = tp;
            return Ok(true);
        }
        if stripe_id >= meta.parity_frames {
            return Ok(false);
        }
        let off = stripe_id * FRAME_SIZE as u64;
        let len = pf.metadata()?.len();
        if off + FRAME_SIZE as u64 > len {
            return Ok(false);
        }
        pf.read_exact_at(out, off)?;
        Ok(true)
    }

    fn write_cold_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        let g = self.cold[lane_id as usize].lock().unwrap();
        let f = g.data_file.as_ref().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "cold extent data file not open")
        })?;
        f.write_all_at(frame, frame_idx * FRAME_SIZE as u64)
    }

    fn fdatasync_cold_extent(&self, lane_id: u16) -> io::Result<()> {
        let g = self.cold[lane_id as usize].lock().unwrap();
        if let Some(f) = g.data_file.as_ref() {
            f.sync_data()?;
        }
        Ok(())
    }

    fn truncate_cold_extent(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        let g = self.cold[lane_id as usize].lock().unwrap();
        if g.meta.is_none() {
            return Ok(());
        }
        if let Some(f) = g.data_file.as_ref() {
            let target = data_frames * FRAME_SIZE as u64;
            if f.metadata()?.len() > target {
                f.set_len(target)?;
                f.sync_data()?;
            }
        }
        if let Some(pf) = g.parity_file.as_ref() {
            let target = parity_frames * FRAME_SIZE as u64;
            if pf.metadata()?.len() > target {
                pf.set_len(target)?;
                pf.sync_data()?;
            }
        }
        Ok(())
    }

    fn commit_cold_delta(
        &self,
        lane_id: u16,
        base_data_frames: u64,
        delta_data_frames: &[[u8; FRAME_SIZE]],
        delta_parity_start_stripe: u64,
        delta_parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.commit_cold_delta_inner(
            lane_id,
            base_data_frames,
            delta_data_frames,
            delta_parity_start_stripe,
            delta_parity_frames,
            new_meta,
            true,
        )
    }

    fn replace_cold_extent_atomic(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.replace_cold_extent_atomic_inner(lane_id, data_frames, parity_frames, new_meta, true)
    }

    fn supports_hot_rotation(&self) -> bool {
        true
    }

    fn has_sealed_hot_segment(&self, lane_id: u16) -> io::Result<bool> {
        let g = self.sealed[lane_id as usize].lock().unwrap();
        Ok(g.is_some())
    }

    fn rotate_hot_lane(&self, lane_id: u16) -> io::Result<()> {
        // Ensure the parity of the segment being sealed is durable before renaming it out.
        let parity = self.parities[lane_id as usize].lock().unwrap().clone();
        parity.sync_data()?;
        self.rotate_hot_lane_sync_later(lane_id)?;
        self.sync_dir_if_dirty(lane_id)
    }

    fn rotate_hot_lane_sync_later(&self, lane_id: u16) -> io::Result<()> {
        self.rotate_hot_lane_with(lane_id, |from, to| std::fs::rename(from, to))
    }

    fn sealed_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        let g = self.sealed[lane_id as usize].lock().unwrap();
        let Some(slot) = g.as_ref() else {
            return Ok(0);
        };
        Ok(slot.data_file.metadata()?.len() / FRAME_SIZE as u64)
    }

    fn read_sealed_frames_batch(
        &self,
        lane_id: u16,
        start_idx: u64,
        count: usize,
    ) -> io::Result<Vec<[u8; FRAME_SIZE]>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let g = self.sealed[lane_id as usize].lock().unwrap();
        let Some(slot) = g.as_ref() else {
            return Ok(Vec::new());
        };
        let len = slot.data_file.metadata()?.len();
        let off = start_idx * FRAME_SIZE as u64;
        if off >= len {
            return Ok(Vec::new());
        }
        let avail = ((len - off) / FRAME_SIZE as u64) as usize;
        let to_read = count.min(avail);
        read_frames_at(&slot.data_file, start_idx, to_read)
    }

    fn read_sealed_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        let g = self.sealed[lane_id as usize].lock().unwrap();
        let Some(pf) = g.as_ref().and_then(|s| s.parity_file.as_ref()) else {
            return Ok(false);
        };
        let len = pf.metadata()?.len();
        let off = stripe_id * FRAME_SIZE as u64;
        if off + FRAME_SIZE as u64 > len {
            return Ok(false);
        }
        pf.read_exact_at(out, off)?;
        Ok(true)
    }

    fn write_sealed_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        let mut g = self.sealed[lane_id as usize].lock().unwrap();
        let Some(slot) = g.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "sealed hot segment not open",
            ));
        };
        if slot.parity_file.is_none() {
            let path = self.dir.join(format!("wal_lane_{lane_id:02}.seal.par"));
            let pf = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)?;
            slot.parity_file = Some(Arc::new(pf));
            self.names_unsynced.store(true, Ordering::Release);
        }
        slot.parity_file
            .as_ref()
            .unwrap()
            .write_all_at(frame, stripe_id * FRAME_SIZE as u64)
    }

    fn fdatasync_sealed_parity(&self, lane_id: u16) -> io::Result<()> {
        let parity = self.sealed[lane_id as usize]
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|s| s.parity_file.as_ref())
            .cloned();
        if let Some(pf) = parity {
            pf.sync_data()?;
        }
        self.sync_names()
    }

    fn write_sealed_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        let g = self.sealed[lane_id as usize].lock().unwrap();
        let slot = g.as_ref().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "sealed hot segment not open")
        })?;
        slot.data_file
            .write_all_at(frame, frame_idx * FRAME_SIZE as u64)
    }

    fn fdatasync_sealed_hot(&self, lane_id: u16) -> io::Result<()> {
        let g = self.sealed[lane_id as usize].lock().unwrap();
        if let Some(slot) = g.as_ref() {
            slot.data_file.sync_data()?;
        }
        Ok(())
    }

    fn retire_sealed_hot_segment(&self, lane_id: u16) -> io::Result<()> {
        self.remove_sealed_hot_segment(lane_id)?;
        self.sync_names()
    }

    fn commit_cold_delta_no_truncate(
        &self,
        lane_id: u16,
        base_data_frames: u64,
        delta_data_frames: &[[u8; FRAME_SIZE]],
        delta_parity_start_stripe: u64,
        delta_parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.commit_cold_delta_inner(
            lane_id,
            base_data_frames,
            delta_data_frames,
            delta_parity_start_stripe,
            delta_parity_frames,
            new_meta,
            false,
        )
    }

    fn replace_cold_extent_atomic_no_truncate(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
        new_meta: &ColdExtentMeta,
    ) -> io::Result<()> {
        self.replace_cold_extent_atomic_inner(lane_id, data_frames, parity_frames, new_meta, false)
    }

    fn supports_cold_segments(&self) -> bool {
        true
    }

    fn read_cold_manifest(&self, lane_id: u16) -> io::Result<Option<ColdManifest>> {
        Ok(self.segments[lane_id as usize].lock().unwrap().manifest.clone())
    }

    fn read_cold_segment(
        &self,
        lane_id: u16,
        segment: &ColdSegment,
    ) -> io::Result<(Vec<[u8; FRAME_SIZE]>, Vec<[u8; FRAME_SIZE]>)> {
        // Not under the lock, so that several can be read at a time.
        let file = self.segments[lane_id as usize].lock().unwrap().file.clone();
        let file =
            file.ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "cold file not open"))?;
        let mut data = vec![[0u8; FRAME_SIZE]; segment.data_frames as usize];
        let mut parity = vec![[0u8; FRAME_SIZE]; segment.parity_frames as usize];
        let offset = segment.offset * FRAME_SIZE as u64;
        file.read_exact_at(data.as_flattened_mut(), offset)?;
        file.read_exact_at(
            parity.as_flattened_mut(),
            offset + segment.data_frames * FRAME_SIZE as u64,
        )?;
        Ok((data, parity))
    }

    fn repair_cold_segment_frame(
        &self,
        lane_id: u16,
        segment: &ColdSegment,
        frame_idx: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        let slot = self.segments[lane_id as usize].lock().unwrap();
        let file = slot
            .file
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "cold file not open"))?;
        file.write_all_at(frame, (segment.offset + frame_idx) * FRAME_SIZE as u64)?;
        file.sync_data()
    }

    fn commit_cold_segments(
        &self,
        lane_id: u16,
        commit: &ColdCommit<'_>,
    ) -> io::Result<ColdManifest> {
        let mut slot = self.segments[lane_id as usize].lock().unwrap();
        self.settle(lane_id, &mut slot)?;
        let first = slot.manifest.is_none();
        let new = self.write_segments(lane_id, &mut slot, commit)?;
        if !commit.add.is_empty() {
            slot.file.as_ref().expect("segments were written to it").sync_data()?;
        }

        // Commit point. If this fails we cannot tell which manifest a crash would leave, so
        // the space of all of them stays reserved until a later commit succeeds.
        slot.uncertain.push(new.clone());
        write_file_atomic(&self.dir, &Self::manifest_name(lane_id), &new.encode())?;
        slot.free_dirty |= slot.uncertain.len() > 1;
        slot.uncertain.clear();
        slot.staged = None;
        slot.manifest = Some(new.clone());

        // The commit is durable: from here on, failures only delay reclaiming space.
        let end = new.segments.iter().map(ColdSegment::end).max().unwrap_or(0) * FRAME_SIZE as u64;
        if let Some(file) = &slot.file
            && file.metadata().is_ok_and(|m| m.len() > end)
        {
            let _ = file.set_len(end);
        }
        if first {
            slot.migrated = self.finish_migration(lane_id).is_ok();
        }
        Ok(new)
    }

    fn wipe_free_cold_space(&self, lane_id: u16) -> io::Result<()> {
        let mut slot = self.segments[lane_id as usize].lock().unwrap();
        if let Some(file) = slot.clear_free_space()? {
            file.sync_data()?;
            // What a failed commit left behind stays until the next one succeeds.
            slot.free_dirty = !slot.uncertain.is_empty();
        }
        Ok(())
    }

    fn supports_staged_commits(&self) -> bool {
        true
    }

    fn stage_cold_segments(&self, lane_id: u16, commit: &ColdCommit<'_>) -> io::Result<()> {
        let mut slot = self.segments[lane_id as usize].lock().unwrap();
        self.settle(lane_id, &mut slot)?;
        slot.staged = None;
        let new = self.write_segments(lane_id, &mut slot, commit)?;
        slot.uncertain.push(new.clone());
        let mut next = File::create(self.dir.join(Self::next_manifest_name(lane_id)))?;
        next.write_all(&new.encode())?;
        slot.staged = Some((new, Arc::new(next)));
        Ok(())
    }

    fn commit_staged(&self, lanes: &[u16]) -> io::Result<()> {
        let mut slots: Vec<_> =
            lanes.iter().map(|&lane| (lane, self.segments[lane as usize].lock().unwrap())).collect();
        // These may reach the disk in any order. A `.next` file only counts if all of it and all of
        // the segments it adds can be read back, and nothing that it replaces goes before all of
        // these syncs are done. The one of the directory covers the names of the `.next` files and
        // those of the lanes' log files too, which a rotation has just changed.
        let mut syncs: Vec<Box<dyn FnOnce() -> io::Result<()> + Send>> = Vec::new();
        for (_, slot) in &slots {
            let (Some((_, next)), Some(cold)) = (&slot.staged, &slot.file) else {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "nothing is staged for the lane"));
            };
            for file in [next, cold].map(Arc::clone) {
                syncs.push(Box::new(move || file.sync_data()));
            }
        }
        syncs.push(Box::new(|| sync_dir(&self.dir)));
        sync_together(syncs)?;

        for (lane, slot) in &mut slots {
            slot.free_dirty |= slot.uncertain.len() > 1;
            slot.uncertain.clear();
            slot.manifest = slot.staged.take().map(|(manifest, _)| manifest);
            slot.next_is_live = true;
            self.dir_dirty[*lane as usize].store(false, Ordering::Release);
        }
        Ok(())
    }

    fn drop_replaced(&self, lanes: &[u16]) -> io::Result<()> {
        let mut wiped = Vec::new();
        for (lane_id, slot) in (0..).zip(&self.segments) {
            let mut slot = slot.lock().unwrap();
            self.publish(lane_id, &mut slot)?;
            // For other lanes too: an earlier process may have moved records without getting here.
            if let Some(file) = slot.clear_free_space()? {
                wiped.push((lane_id, file));
            }
            if slot.manifest.is_some() && !slot.migrated {
                self.finish_migration(lane_id)?;
                self.mark_migrated(lane_id)?;
                slot.migrated = true;
                self.names_unsynced.store(true, Ordering::Release);
            }
            drop(slot);
            if lanes.contains(&lane_id) {
                self.remove_sealed_hot_segment(lane_id)?;
            }
        }

        // A checkpoint has copies of records. One that is older than any of the segments does not
        // fit them anyway. It stays out until this is durable.
        let generations: Vec<u64> = (0..self.segments.len())
            .map(|lane| Ok(self.cold_version(lane as u16)?.map_or(0, |(generation, _)| generation)))
            .collect::<io::Result<_>>()?;
        let dropped = self.checkpoints.drop_older(generations);
        if !matches!(dropped, Ok(false)) {
            self.names_unsynced.store(true, Ordering::Release);
        }
        dropped?;

        // Nothing depends on the order of these: each only removes something. With the old name of
        // a manifest still there after a crash, opening the store changes it again.
        let mut syncs: Vec<Box<dyn FnOnce() -> io::Result<()> + Send>> = Vec::new();
        if self.names_unsynced.load(Ordering::Acquire) {
            syncs.push(Box::new(|| self.sync_names()));
        }
        for (_, file) in &wiped {
            syncs.push(Box::new(|| file.sync_data()));
        }
        sync_together(syncs)?;
        for (lane_id, _) in wiped {
            let mut slot = self.segments[lane_id as usize].lock().unwrap();
            slot.free_dirty = !slot.uncertain.is_empty();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_rotation_keeps_handles_and_names_together() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "ko-rotate-fail-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let db = FileBackend::open(&dir, 1)?;
        let old_frames = [[0x11; FRAME_SIZE], [0x22; FRAME_SIZE]];
        let old_parity = [0xA5; FRAME_SIZE];
        for (i, frame) in old_frames.iter().enumerate() {
            db.write_frame(0, i as u64, frame)?;
        }
        db.write_parity_frame(0, 0, &old_parity)?;
        db.fdatasync_lane(0)?;
        db.fdatasync_parity(0)?;

        let mut calls = 0;
        let err = db
            .rotate_hot_lane_with(0, |from, to| {
                calls += 1;
                if calls == 4 || calls == 5 {
                    return Err(io::Error::other("injected rename failure"));
                }
                std::fs::rename(from, to)
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(db.has_sealed_hot_segment(0)?);
        assert_eq!(db.sealed_frame_count(0)?, 2);
        assert_eq!(db.lane_frame_count(0)?, 0);
        let mut got = [0u8; FRAME_SIZE];
        assert!(db.read_sealed_parity_frame(0, 0, &mut got)?);
        assert_eq!(got, old_parity);

        let new_frame = [0x33; FRAME_SIZE];
        let new_parity = [0x5A; FRAME_SIZE];
        db.write_frame(0, 0, &new_frame)?;
        db.write_parity_frame(0, 0, &new_parity)?;
        db.fdatasync_lane(0)?;
        db.fdatasync_parity(0)?;
        drop(db);

        let reopened = FileBackend::open(&dir, 1)?;
        assert_eq!(reopened.sealed_frame_count(0)?, 2);
        assert_eq!(reopened.lane_frame_count(0)?, 1);
        assert_eq!(reopened.read_sealed_frames_batch(0, 0, 2)?, old_frames);
        assert_eq!(reopened.read_frames_batch(0, 0, 1)?[0], new_frame);
        assert!(reopened.read_sealed_parity_frame(0, 0, &mut got)?);
        assert_eq!(got, old_parity);
        assert!(reopened.read_parity_frame(0, 0, &mut got)?);
        assert_eq!(got, new_parity);
        drop(reopened);
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn bulk_replacement_preserves_frame_order_and_positional_writes() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "ko-bulk-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let db = FileBackend::open(&dir, 2)?;
        let mut data: Vec<_> = (0..257).map(|n| [n as u8; FRAME_SIZE]).collect();
        let mut parity: Vec<_> = (0..65).map(|n| [255 - n; FRAME_SIZE]).collect();
        db.replace_lane_atomic(1, &data, &parity)?;
        data[4].fill(99);
        parity[1].fill(37);
        db.write_frame(1, 4, &data[4])?;
        db.write_parity_frame(1, 1, &parity[1])?;
        db.fdatasync_lane(1)?;
        db.fdatasync_parity(1)?;
        drop(db);
        let db = FileBackend::open(&dir, 2)?;
        let mut frame = [0; FRAME_SIZE];
        for (idx, expected) in data.iter().enumerate() {
            assert!(db.read_frame(1, idx as u64, &mut frame)?);
            assert_eq!(&frame, expected);
        }
        for (idx, expected) in parity.iter().enumerate() {
            assert!(db.read_parity_frame(1, idx as u64, &mut frame)?);
            assert_eq!(&frame, expected);
        }
        assert_eq!(db.lane_frame_count(0)?, 0);
        db.replace_lane_atomic(1, &[], &[])?;
        assert_eq!(db.lane_frame_count(1)?, 0);
        assert!(!db.read_parity_frame(1, 0, &mut frame)?);
        drop(db);
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn a_log_with_third_slots_is_closed_to_earlier_builds() {
        let dir = std::env::temp_dir().join(format!("kiban-third-slot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let magic = || std::fs::read(dir.join("kiban_omega.meta")).unwrap()[..8].to_vec();
        let backend = FileBackend::open(&dir, 2).unwrap();
        assert_eq!(magic(), META_MAGIC);
        backend.use_third_slot().unwrap();
        assert_eq!(magic(), META_MAGIC_2);
        drop(backend);
        // Not closed to this one, and it stays that way.
        drop(FileBackend::open(&dir, 2).unwrap());
        assert_eq!(magic(), META_MAGIC_2);
        assert!(FileBackend::open(&dir, 3).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cold_extent_meta_roundtrip_and_corruption_detection() {
        let m_aligned = ColdExtentMeta {
            generation: 3,
            data_frames: 16,
            parity_frames: 4,
            cut_stamp_ns: 99_999,
            total_records: 500,
            tail_parity: None,
        };
        let enc = m_aligned.encode();
        assert_eq!(enc.len(), EXT_HEADER_LEN + 4);
        assert_eq!(ColdExtentMeta::decode(&enc).unwrap(), m_aligned);

        let mut bad = enc.clone();
        bad[10] ^= 1;
        assert!(ColdExtentMeta::decode(&bad).is_err());

        let m_partial = ColdExtentMeta {
            generation: 4,
            data_frames: 17,
            parity_frames: 5,
            cut_stamp_ns: 123_456,
            total_records: 550,
            tail_parity: Some([0xA7; FRAME_SIZE]),
        };
        let enc_p = m_partial.encode();
        assert_eq!(enc_p.len(), EXT_HEADER_LEN + FRAME_SIZE + 4);
        assert_eq!(ColdExtentMeta::decode(&enc_p).unwrap(), m_partial);

        let mut bad_p = enc_p.clone();
        bad_p[EXT_HEADER_LEN + 77] ^= 0x55;
        assert!(ColdExtentMeta::decode(&bad_p).is_err());
    }

    #[test]
    fn file_backend_cold_extent_ping_pong_delta_and_boundary_parity_isolation() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "ko-ext-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let db = FileBackend::open(&dir, 2)?;
        assert!(db.supports_cold_extents());
        assert_eq!(db.read_cold_extent_meta(0)?, None);

        // Seed hot WAL frame so we can confirm cold commit truncates hot WAL to zero.
        db.write_frame(0, 0, &[0x11; FRAME_SIZE])?;
        db.fdatasync_lane(0)?;

        // Generation 1: 5 data frames (unaligned: stripe 1 holds only frame 4).
        let base_data: Vec<[u8; FRAME_SIZE]> = (0..5).map(|i| [10 + i; FRAME_SIZE]).collect();
        let base_par: Vec<[u8; FRAME_SIZE]> = vec![[0xC0; FRAME_SIZE], [0xC1; FRAME_SIZE]];
        let meta1 = ColdExtentMeta {
            generation: 1,
            data_frames: 5,
            parity_frames: 2,
            cut_stamp_ns: 42,
            total_records: 50,
            tail_parity: Some(base_par[1]),
        };
        db.replace_cold_extent_atomic(0, &base_data, &base_par, &meta1)?;
        assert_eq!(db.lane_frame_count(0)?, 0);

        // Simulate a crashed delta append that overwrote stripe 1 in `.seg1.par`
        // BEFORE `.ext` flipped: durable `read_cold_parity_frame` MUST still serve
        // the committed `tail_parity` from `.ext`, NOT the torn/overwritten `.par`.
        {
            let par_path = dir.join("wal_lane_00.seg1.par");
            let pf = OpenOptions::new().write(true).open(&par_path)?;
            pf.write_all_at(&[0xEE; FRAME_SIZE], FRAME_SIZE as u64)?;
            pf.sync_data()?;
        }
        let mut p_out = [0u8; FRAME_SIZE];
        assert!(db.read_cold_parity_frame(0, 1, &mut p_out)?);
        assert_eq!(p_out, base_par[1]);

        // Commit a valid 3-frame delta (aligns total frames to 8, clearing tail_parity).
        let delta_data: Vec<[u8; FRAME_SIZE]> = (5..8).map(|i| [10 + i; FRAME_SIZE]).collect();
        let delta_par: Vec<[u8; FRAME_SIZE]> = vec![[0xD1; FRAME_SIZE]];
        let meta2 = ColdExtentMeta {
            generation: 1,
            data_frames: 8,
            parity_frames: 2,
            cut_stamp_ns: 84,
            total_records: 80,
            tail_parity: None,
        };
        db.commit_cold_delta(0, 5, &delta_data, 1, &delta_par, &meta2)?;

        // Reopen and verify batch read + updated parity.
        drop(db);
        let db = FileBackend::open(&dir, 2)?;
        assert_eq!(db.read_cold_extent_meta(0)?, Some(meta2));
        let all = db.read_cold_frames_batch(0, 0, 16)?;
        assert_eq!(all.len(), 8);
        for (i, frame) in all.iter().enumerate() {
            assert_eq!(*frame, [10 + i as u8; FRAME_SIZE]);
        }
        assert!(db.read_cold_parity_frame(0, 1, &mut p_out)?);
        assert_eq!(p_out, [0xD1; FRAME_SIZE]);

        // Generation 2 ping-pong GC replaces slot 1 -> slot 0 and truncates slot 1.
        let gc_data: Vec<[u8; FRAME_SIZE]> = (0..4).map(|i| [90 + i; FRAME_SIZE]).collect();
        let gc_par: Vec<[u8; FRAME_SIZE]> = vec![[0xE0; FRAME_SIZE]];
        let meta3 = ColdExtentMeta {
            generation: 2,
            data_frames: 4,
            parity_frames: 1,
            cut_stamp_ns: 120,
            total_records: 40,
            tail_parity: None,
        };
        db.replace_cold_extent_atomic(0, &gc_data, &gc_par, &meta3)?;
        assert_eq!(std::fs::metadata(dir.join("wal_lane_00.seg1.log"))?.len(), 0);
        let gc_read = db.read_cold_frames_batch(0, 0, 8)?;
        assert_eq!(gc_read, gc_data);

        drop(db);
        std::fs::remove_dir_all(dir)
    }
}

//! Storage backend abstraction for multi-lane WAL + `GF(2^8)` parity files.
//!
//! Implemented by:
//! - `FileBackend`: real Linux files with per-lane `pwrite`/`pread` and `fdatasync`.
//! - `SimBackend` (`src/sim/`): deterministic volatile page-cache & crash simulator.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::manifold::fast_crc32;
use crate::wal::frame::FRAME_SIZE;

const META_MAGIC: &[u8; 8] = b"KOMEGA01";

fn sync_dir(dir: &Path) -> io::Result<()> {
    let d = File::open(dir)?;
    d.sync_all()
}

/// Abstraction over durable per-lane WAL files and `GF(2^8)` parity stripe storage.
pub trait StorageBackend: Send + Sync + 'static {
    /// Writes a 4 KiB data frame at `(lane_id, frame_idx)` (into OS page cache until `fdatasync_lane`).
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE])
    -> io::Result<()>;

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
}

/// Real Linux filesystem backend: one WAL file + one parity file per lane,
/// using `pwrite`/`pread` and per-lane `fdatasync` (`File::sync_data`).
pub struct FileBackend {
    dir: PathBuf,
    lanes: Vec<Mutex<File>>,
    parities: Vec<Mutex<File>>,
}

impl FileBackend {
    /// Opens or creates `num_lanes` WAL lane files + parity files in `dir`,
    /// persisting and validating `kiban_omega.meta` (`num_lanes` superblock) and
    /// `fsync`-ing the directory so newly created WAL entries survive power loss.
    pub fn open(dir: &Path, num_lanes: usize) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let meta_path = dir.join("kiban_omega.meta");
        if meta_path.exists() {
            let mut buf = [0u8; 16];
            File::open(&meta_path)?.read_exact(&mut buf)?;
            if &buf[0..8] != META_MAGIC {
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
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(META_MAGIC);
            buf[8..12].copy_from_slice(&(num_lanes as u32).to_le_bytes());
            let crc = fast_crc32(&buf[0..12]);
            buf[12..16].copy_from_slice(&crc.to_le_bytes());
            let tmp_path = dir.join("kiban_omega.meta.tmp");
            {
                let mut tf = OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(&tmp_path)?;
                tf.write_all(&buf)?;
                tf.sync_all()?;
            }
            std::fs::rename(&tmp_path, &meta_path)?;
        }

        let mut lanes = Vec::with_capacity(num_lanes);
        let mut parities = Vec::with_capacity(num_lanes);
        for id in 0..num_lanes {
            let wal_path = dir.join(format!("wal_lane_{id:02}.log"));
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(wal_path)?;
            lanes.push(Mutex::new(f));

            let par_path = dir.join(format!("wal_lane_{id:02}.par"));
            let pf = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(par_path)?;
            parities.push(Mutex::new(pf));
        }
        sync_dir(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            lanes,
            parities,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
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
        f.write_all_at(frame, frame_idx * FRAME_SIZE as u64)
    }

    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
        let f = self.lanes[lane_id as usize].lock().unwrap();
        f.sync_data()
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
        let f = self.parities[lane_id as usize].lock().unwrap();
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

        *lane_guard = data;
        *par_guard = parity;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

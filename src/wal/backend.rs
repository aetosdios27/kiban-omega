//! Storage backend abstraction for multi-lane WAL + `GF(2^8)` parity files.
//!
//! Implemented by:
//! - `FileBackend`: real Linux files with per-lane `pwrite`/`pread` and `fdatasync`.
//! - `SimBackend` (`src/sim/`): deterministic volatile page-cache & crash simulator.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::wal::frame::FRAME_SIZE;

/// Abstraction over durable per-lane WAL files and `GF(2^8)` parity stripe storage.
pub trait StorageBackend: Send + Sync + 'static {
    /// Writes a 4 KiB data frame at `(lane_id, frame_idx)` (into OS page cache until `fdatasync_lane`).
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()>;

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
}

/// Real Linux filesystem backend: one WAL file + one parity file per lane,
/// using `pwrite`/`pread` and per-lane `fdatasync` (`File::sync_data`).
pub struct FileBackend {
    dir: PathBuf,
    lanes: Vec<Mutex<File>>,
    parities: Vec<Mutex<File>>,
}

impl FileBackend {
    /// Opens or creates `num_lanes` WAL lane files + parity files in `dir`.
    pub fn open(dir: &Path, num_lanes: usize) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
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
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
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

    fn truncate_lane(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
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
}

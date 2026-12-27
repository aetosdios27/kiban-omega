//! F3.2 — Linux `io_uring` WAL Backend with Pre-Registered Fixed Frame Buffers
//! and Automatic Runtime Fallback (`SQPOLL` → standard `io_uring` → `FileBackend`).
//!
//! Uses `io-uring` directly on Linux (`IORING_REGISTER_BUFFERS`, `IORING_OP_WRITE_FIXED`,
//! and `IORING_OP_FSYNC`), falling back transparently to `FileBackend` if `EPERM`/`ENOSYS`
//! blocks ring creation (e.g., restricted containers or older kernels).

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Mutex;

use crate::wal::backend::{FileBackend, StorageBackend};
use crate::wal::frame::FRAME_SIZE;

/// Active I/O submission mode selected at runtime by `IoUringBackend::open()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UringMode {
    /// Kernel polling thread (`IORING_SETUP_SQPOLL`) + registered fixed buffers.
    SqPollFixedBuffers,
    /// Standard `io_uring` submission + registered fixed buffers.
    StandardFixedBuffers,
    /// Graceful fallback to `FileBackend` (`pwrite`/`fdatasync`) on `EPERM`/`ENOSYS`.
    FallbackFileBackend,
}

#[cfg(target_os = "linux")]
struct UringLaneRing {
    ring: io_uring::IoUring,
    /// Pre-registered 4 KiB staging buffer (`buf_index = 0`).
    fixed_buf: Box<[u8; FRAME_SIZE]>,
    data_file: File,
    parity_file: File,
}

#[cfg(target_os = "linux")]
impl UringLaneRing {
    fn new(
        dir: &Path,
        lane_id: usize,
        try_sqpoll: bool,
    ) -> io::Result<(Self, UringMode)> {
        let wal_path = dir.join(format!("wal_lane_{lane_id:02}.log"));
        let par_path = dir.join(format!("wal_lane_{lane_id:02}.par"));
        let data_file = OpenOptions::new().read(true).write(true).open(&wal_path)?;
        let parity_file = OpenOptions::new().read(true).write(true).open(&par_path)?;

        let (ring, mode) = if try_sqpoll {
            match io_uring::IoUring::builder().setup_sqpoll(500).build(32) {
                Ok(r) => (r, UringMode::SqPollFixedBuffers),
                Err(_) => (io_uring::IoUring::new(32)?, UringMode::StandardFixedBuffers),
            }
        } else {
            (io_uring::IoUring::new(32)?, UringMode::StandardFixedBuffers)
        };

        let mut fixed_buf = Box::new([0u8; FRAME_SIZE]);
        let iov = libc::iovec {
            iov_base: fixed_buf.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: FRAME_SIZE,
        };
        // SAFETY: `fixed_buf` is heap-allocated (`Box`) and lives inside `Self` for the
        // entire lifetime of `ring`; we unregister or drop `ring` before `fixed_buf`.
        unsafe {
            ring.submitter().register_buffers(&[iov])?;
        }

        Ok((
            Self {
                ring,
                fixed_buf,
                data_file,
                parity_file,
            },
            mode,
        ))
    }

    fn write_fixed(&mut self, is_parity: bool, offset: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
        self.fixed_buf.copy_from_slice(frame);
        let fd = if is_parity {
            self.parity_file.as_raw_fd()
        } else {
            self.data_file.as_raw_fd()
        };
        let entry = io_uring::opcode::WriteFixed::new(
            io_uring::types::Fd(fd),
            self.fixed_buf.as_ptr(),
            FRAME_SIZE as u32,
            0,
        )
        .offset(offset)
        .build()
        .user_data(1);

        // SAFETY: `fixed_buf` is registered at index 0 and remains valid until completion.
        unsafe {
            self.ring
                .submission()
                .push(&entry)
                .map_err(|_| io::Error::other("io_uring SQ full"))?;
        }
        self.ring.submit_and_wait(1)?;
        let cqe = self
            .ring
            .completion()
            .next()
            .ok_or_else(|| io::Error::other("io_uring missing CQE"))?;
        let res = cqe.result();
        if res < 0 {
            return Err(io::Error::from_raw_os_error(-res));
        }
        if res as usize != FRAME_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                format!("short io_uring write: {res}/{FRAME_SIZE}"),
            ));
        }
        Ok(())
    }

    fn fsync_fd(&mut self, is_parity: bool) -> io::Result<()> {
        let fd = if is_parity {
            self.parity_file.as_raw_fd()
        } else {
            self.data_file.as_raw_fd()
        };
        let entry = io_uring::opcode::Fsync::new(io_uring::types::Fd(fd))
            .flags(io_uring::types::FsyncFlags::DATASYNC)
            .build()
            .user_data(2);
        // SAFETY: `fd` is owned by `self` and stays open until completion.
        unsafe {
            self.ring
                .submission()
                .push(&entry)
                .map_err(|_| io::Error::other("io_uring SQ full"))?;
        }
        self.ring.submit_and_wait(1)?;
        let cqe = self
            .ring
            .completion()
            .next()
            .ok_or_else(|| io::Error::other("io_uring missing CQE"))?;
        let res = cqe.result();
        if res < 0 {
            return Err(io::Error::from_raw_os_error(-res));
        }
        Ok(())
    }

    fn reopen_files(&mut self, dir: &Path, lane_id: usize) -> io::Result<()> {
        let wal_path = dir.join(format!("wal_lane_{lane_id:02}.log"));
        let par_path = dir.join(format!("wal_lane_{lane_id:02}.par"));
        self.data_file = OpenOptions::new().read(true).write(true).open(&wal_path)?;
        self.parity_file = OpenOptions::new().read(true).write(true).open(&par_path)?;
        Ok(())
    }
}

/// Linux `io_uring` WAL backend with pre-registered fixed buffers and graceful
/// runtime fallback (`SQPOLL → standard io_uring → FileBackend`).
pub struct IoUringBackend {
    fallback: FileBackend,
    mode: UringMode,
    #[cfg(target_os = "linux")]
    rings: Option<Vec<Mutex<UringLaneRing>>>,
}

impl IoUringBackend {
    /// Opens an `IoUringBackend` in `dir` with `num_lanes`, probing `SQPOLL` first,
    /// then standard `io_uring`, and falling back cleanly to `FileBackend` on `EPERM`/`ENOSYS`.
    pub fn open(dir: &Path, num_lanes: usize) -> io::Result<Self> {
        let fallback = FileBackend::open(dir, num_lanes)?;

        #[cfg(target_os = "linux")]
        {
            let mut rings = Vec::with_capacity(num_lanes);
            let mut selected_mode = UringMode::SqPollFixedBuffers;
            let mut ok = true;
            for lane_id in 0..num_lanes {
                match UringLaneRing::new(dir, lane_id, selected_mode == UringMode::SqPollFixedBuffers)
                {
                    Ok((r, m)) => {
                        if m == UringMode::StandardFixedBuffers {
                            selected_mode = UringMode::StandardFixedBuffers;
                        }
                        rings.push(Mutex::new(r));
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return Ok(Self {
                    fallback,
                    mode: selected_mode,
                    rings: Some(rings),
                });
            }
            Ok(Self {
                fallback,
                mode: UringMode::FallbackFileBackend,
                rings: None,
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            Ok(Self {
                fallback,
                mode: UringMode::FallbackFileBackend,
            })
        }
    }

    #[inline]
    pub const fn mode(&self) -> UringMode {
        self.mode
    }
}

impl StorageBackend for IoUringBackend {
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(ref rings) = self.rings {
            let mut r = rings[lane_id as usize].lock().unwrap();
            return r.write_fixed(false, frame_idx * FRAME_SIZE as u64, frame);
        }
        self.fallback.write_frame(lane_id, frame_idx, frame)
    }

    fn use_third_slot(&self) -> io::Result<()> {
        self.fallback.use_third_slot()
    }

    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(ref rings) = self.rings {
            let mut r = rings[lane_id as usize].lock().unwrap();
            return r.fsync_fd(false);
        }
        self.fallback.fdatasync_lane(lane_id)
    }

    fn read_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        self.fallback.read_frame(lane_id, frame_idx, out)
    }

    fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        self.fallback.lane_frame_count(lane_id)
    }

    fn write_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(ref rings) = self.rings {
            let mut r = rings[lane_id as usize].lock().unwrap();
            return r.write_fixed(true, stripe_id * FRAME_SIZE as u64, frame);
        }
        self.fallback.write_parity_frame(lane_id, stripe_id, frame)
    }

    fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(ref rings) = self.rings {
            let mut r = rings[lane_id as usize].lock().unwrap();
            return r.fsync_fd(true);
        }
        self.fallback.fdatasync_parity(lane_id)
    }

    fn read_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        self.fallback.read_parity_frame(lane_id, stripe_id, out)
    }

    fn truncate_lane(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        self.fallback
            .truncate_lane(lane_id, data_frames, parity_frames)
    }

    fn replace_lane_atomic(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
    ) -> io::Result<()> {
        self.fallback
            .replace_lane_atomic(lane_id, data_frames, parity_frames)?;
        #[cfg(target_os = "linux")]
        if let Some(ref rings) = self.rings {
            let mut r = rings[lane_id as usize].lock().unwrap();
            r.reopen_files(self.fallback.dir(), lane_id as usize)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::IoUringBackend;
    use crate::db::{KibanOmega, KibanOmegaOptions};

    #[test]
    fn io_uring_backend_roundtrip_and_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "kiban_omega_uring_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let opts = KibanOmegaOptions {
            num_lanes: 2,
            ..KibanOmegaOptions::default()
        };
        let mut minted = Vec::new();
        {
            let backend = Arc::new(IoUringBackend::open(&dir, 2).unwrap());
            let _mode = backend.mode();
            let db = KibanOmega::open_with_backend(backend, opts.clone()).unwrap();
            for i in 0..20u32 {
                let msg = format!("io_uring_record_{i}").into_bytes();
                let (id, _) = db.put_new(i % 4, 1.0 + i as f64, 100.0 + i as f64, &msg).unwrap();
                minted.push((id, msg));
            }
            db.sync_all().unwrap();
        }
        {
            let backend = Arc::new(IoUringBackend::open(&dir, 2).unwrap());
            let db = KibanOmega::open_with_backend(backend, opts).unwrap();
            for (id, expected) in &minted {
                assert_eq!(db.get_id(*id).unwrap().as_deref(), Some(expected.as_slice()));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! A1b — Deterministic Volatile-Device Crash & Torn-Sector Simulator.
//!
//! Models:
//! - Volatile OS page cache (`pending_data` / `pending_parity`)
//! - Per-lane `fdatasync` persistence boundaries
//! - Out-of-order writeback of unsynced frames on power loss
//! - Torn 512-byte and 4 KiB sectors
//! - Durable-frame sector corruption for testing A1c `GF(2^8)` parity healing

use std::collections::BTreeMap;
use std::io;
use std::sync::Mutex;

use crate::wal::backend::StorageBackend;
use crate::wal::frame::FRAME_SIZE;

#[cfg(test)]
mod tests;

struct SimInner {
    num_lanes: usize,
    /// Volatile (unsynced) page cache per `(lane_id, frame_idx)`.
    pending_data: BTreeMap<(u16, u64), [u8; FRAME_SIZE]>,
    /// Durable (fsynced) disk frames per `(lane_id, frame_idx)`.
    durable_data: BTreeMap<(u16, u64), [u8; FRAME_SIZE]>,
    /// Volatile (unsynced) parity frames per `(lane_id, stripe_id)`.
    pending_parity: BTreeMap<(u16, u64), [u8; FRAME_SIZE]>,
    /// Durable (fsynced) parity frames per `(lane_id, stripe_id)`.
    durable_parity: BTreeMap<(u16, u64), [u8; FRAME_SIZE]>,
}

/// Deterministic volatile-device storage backend for crash simulation.
pub struct SimBackend {
    inner: Mutex<SimInner>,
}

impl SimBackend {
    pub fn new(num_lanes: usize) -> Self {
        Self {
            inner: Mutex::new(SimInner {
                num_lanes,
                pending_data: BTreeMap::new(),
                durable_data: BTreeMap::new(),
                pending_parity: BTreeMap::new(),
                durable_parity: BTreeMap::new(),
            }),
        }
    }

    /// Simulates an instantaneous power loss driven by deterministic `seed`:
    /// - All `fdatasync`-ed frames survive.
    /// - Unsynced frames in the volatile page cache are randomly dropped,
    ///   flushed out-of-order, or torn at a 512B/4KB boundary.
    ///
    /// Returns a fresh `SimBackend` representing the post-reboot disk image.
    pub fn crash_and_reboot(&self, seed: u64) -> Self {
        let g = self.inner.lock().unwrap();
        let mut rng = SimRng::new(seed);

        let mut disk_data = g.durable_data.clone();
        let mut disk_parity = g.durable_parity.clone();

        // Unsynced data frames: arbitrary reordering, drops, or 512B/4KB tears.
        for (&(lane, idx), frame) in &g.pending_data {
            match rng.next_u64() % 4 {
                0 => {
                    // Dropped (lost in volatile page cache).
                }
                1 => {
                    // Flushed intact out-of-order before power loss.
                    disk_data.insert((lane, idx), *frame);
                }
                2 => {
                    // Torn 512-byte sector write: only first `k` 512B sectors made it to media.
                    let sectors = ((rng.next_u64() % 7) + 1) as usize; // 1..=7 sectors of 512B
                    let mut torn = [0u8; FRAME_SIZE];
                    let cut = sectors * 512;
                    torn[..cut].copy_from_slice(&frame[..cut]);
                    // Fill remaining bytes with stale/garbage pattern.
                    for b in &mut torn[cut..] {
                        *b = (rng.next_u64() & 0xFF) as u8;
                    }
                    disk_data.insert((lane, idx), torn);
                }
                _ => {
                    // Corrupted 4KB frame (bit flips mid-frame).
                    let mut torn = *frame;
                    let off = (rng.next_u64() as usize) % FRAME_SIZE;
                    torn[off] ^= 0xFF;
                    disk_data.insert((lane, idx), torn);
                }
            }
        }

        // Unsynced parity frames: drop or flush randomly.
        for (&(lane, sid), frame) in &g.pending_parity {
            if rng.next_u64().is_multiple_of(2) {
                disk_parity.insert((lane, sid), *frame);
            }
        }

        Self {
            inner: Mutex::new(SimInner {
                num_lanes: g.num_lanes,
                pending_data: BTreeMap::new(),
                durable_data: disk_data,
                pending_parity: BTreeMap::new(),
                durable_parity: disk_parity,
            }),
        }
    }

    /// The disk as a new process finds it when only the old one died: the page cache is still there.
    pub fn kill(&self) -> Self {
        let g = self.inner.lock().unwrap();
        Self {
            inner: Mutex::new(SimInner {
                num_lanes: g.num_lanes,
                pending_data: g.pending_data.clone(),
                durable_data: g.durable_data.clone(),
                pending_parity: g.pending_parity.clone(),
                durable_parity: g.durable_parity.clone(),
            }),
        }
    }

    /// Makes the data frames of `lane_id` durable that `covered`, an earlier state of this disk,
    /// already had. Frames written again since then stay in the page cache.
    #[cfg(test)]
    fn settle(&self, covered: &Self, lane_id: u16) {
        let mut g = self.inner.lock().unwrap();
        for (&at, frame) in covered.inner.lock().unwrap().pending_data.iter().filter(|(at, _)| at.0 == lane_id) {
            g.durable_data.insert(at, *frame);
            if g.pending_data.get(&at) == Some(frame) {
                g.pending_data.remove(&at);
            }
        }
    }

    /// Injects a torn 512-byte sector (or full 4 KiB corruption) into a durable
    /// data frame on disk to test A1c `GF(2^8)` parity self-healing.
    pub fn inject_durable_sector_tear(
        &self,
        lane_id: u16,
        frame_idx: u64,
        sector_512_idx: usize,
        full_frame_tear: bool,
    ) -> bool {
        let mut g = self.inner.lock().unwrap();
        let Some(frame) = g.durable_data.get_mut(&(lane_id, frame_idx)) else {
            return false;
        };
        if full_frame_tear {
            frame.fill(0xDE);
        } else {
            let start = (sector_512_idx % 8) * 512;
            for b in &mut frame[start..start + 512] {
                *b ^= 0xA5;
            }
        }
        true
    }

    /// Injects a torn 512-byte sector into a durable `GF(2^8)` parity frame on disk.
    pub fn inject_durable_parity_tear(
        &self,
        lane_id: u16,
        stripe_id: u64,
        sector_512_idx: usize,
    ) -> bool {
        let mut g = self.inner.lock().unwrap();
        let Some(frame) = g.durable_parity.get_mut(&(lane_id, stripe_id)) else {
            return false;
        };
        let start = (sector_512_idx % 8) * 512;
        for b in &mut frame[start..start + 512] {
            *b ^= 0x5A;
        }
        true
    }
}

impl StorageBackend for SimBackend {
    fn write_frame(&self, lane_id: u16, frame_idx: u64, frame: &[u8; FRAME_SIZE]) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.pending_data.insert((lane_id, frame_idx), *frame);
        Ok(())
    }

    fn fdatasync_lane(&self, lane_id: u16) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        let keys: Vec<(u16, u64)> = g
            .pending_data
            .keys()
            .copied()
            .filter(|&(l, _)| l == lane_id)
            .collect();
        for k in keys {
            if let Some(frame) = g.pending_data.remove(&k) {
                g.durable_data.insert(k, frame);
            }
        }
        Ok(())
    }

    fn read_frame(
        &self,
        lane_id: u16,
        frame_idx: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        let g = self.inner.lock().unwrap();
        if let Some(f) = g.pending_data.get(&(lane_id, frame_idx)) {
            *out = *f;
            return Ok(true);
        }
        if let Some(f) = g.durable_data.get(&(lane_id, frame_idx)) {
            *out = *f;
            return Ok(true);
        }
        Ok(false)
    }

    fn lane_frame_count(&self, lane_id: u16) -> io::Result<u64> {
        let g = self.inner.lock().unwrap();
        let max_durable = g
            .durable_data
            .keys()
            .filter(|&&(l, _)| l == lane_id)
            .map(|&(_, idx)| idx + 1)
            .max()
            .unwrap_or(0);
        let max_pending = g
            .pending_data
            .keys()
            .filter(|&&(l, _)| l == lane_id)
            .map(|&(_, idx)| idx + 1)
            .max()
            .unwrap_or(0);
        Ok(max_durable.max(max_pending))
    }

    fn write_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        frame: &[u8; FRAME_SIZE],
    ) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.pending_parity.insert((lane_id, stripe_id), *frame);
        Ok(())
    }

    fn fdatasync_parity(&self, lane_id: u16) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        let keys: Vec<(u16, u64)> = g
            .pending_parity
            .keys()
            .copied()
            .filter(|&(l, _)| l == lane_id)
            .collect();
        for k in keys {
            if let Some(frame) = g.pending_parity.remove(&k) {
                g.durable_parity.insert(k, frame);
            }
        }
        Ok(())
    }

    fn read_parity_frame(
        &self,
        lane_id: u16,
        stripe_id: u64,
        out: &mut [u8; FRAME_SIZE],
    ) -> io::Result<bool> {
        let g = self.inner.lock().unwrap();
        if let Some(f) = g.pending_parity.get(&(lane_id, stripe_id)) {
            *out = *f;
            return Ok(true);
        }
        if let Some(f) = g.durable_parity.get(&(lane_id, stripe_id)) {
            *out = *f;
            return Ok(true);
        }
        Ok(false)
    }

    fn truncate_lane(
        &self,
        lane_id: u16,
        data_frames: u64,
        parity_frames: u64,
    ) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.pending_data
            .retain(|&(l, idx), _| l != lane_id || idx < data_frames);
        g.durable_data
            .retain(|&(l, idx), _| l != lane_id || idx < data_frames);
        g.pending_parity
            .retain(|&(l, sid), _| l != lane_id || sid < parity_frames);
        g.durable_parity
            .retain(|&(l, sid), _| l != lane_id || sid < parity_frames);

        // Match FileBackend::truncate_lane which fdatasyncs both lane files after set_len.
        let data_keys: Vec<(u16, u64)> = g
            .pending_data
            .keys()
            .copied()
            .filter(|&(l, _)| l == lane_id)
            .collect();
        for k in data_keys {
            if let Some(frame) = g.pending_data.remove(&k) {
                g.durable_data.insert(k, frame);
            }
        }
        let parity_keys: Vec<(u16, u64)> = g
            .pending_parity
            .keys()
            .copied()
            .filter(|&(l, _)| l == lane_id)
            .collect();
        for k in parity_keys {
            if let Some(frame) = g.pending_parity.remove(&k) {
                g.durable_parity.insert(k, frame);
            }
        }
        Ok(())
    }

    fn replace_lane_atomic(
        &self,
        lane_id: u16,
        data_frames: &[[u8; FRAME_SIZE]],
        parity_frames: &[[u8; FRAME_SIZE]],
    ) -> io::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.pending_data.retain(|&(l, _), _| l != lane_id);
        g.durable_data.retain(|&(l, _), _| l != lane_id);
        g.pending_parity.retain(|&(l, _), _| l != lane_id);
        g.durable_parity.retain(|&(l, _), _| l != lane_id);

        for (idx, frame) in data_frames.iter().enumerate() {
            g.durable_data.insert((lane_id, idx as u64), *frame);
        }
        for (sid, pframe) in parity_frames.iter().enumerate() {
            g.durable_parity.insert((lane_id, sid as u64), *pframe);
        }
        Ok(())
    }
}

struct SimRng(u64);

impl SimRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15).max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

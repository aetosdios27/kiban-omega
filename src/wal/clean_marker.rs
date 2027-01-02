//! State of a store closed in order, so spoiled files are refused before anything changes.
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use crate::wal::frame::FRAME_SIZE;
const FILENAME: &str = "kiban_omega.closed";
const MAGIC: &[u8; 8] = b"KCLOSED1";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PocketTail {
    pub seq: u64,
    pub valid_bytes: u64,
    pub epoch: u64,
    pub digest: [u8; 32],
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CleanMarker {
    pub lanes: Vec<(u64, u64)>,
    pub pocket: Option<PocketTail>,
    pub cold: Option<[u8; 32]>,
}
fn path(dir: &Path) -> PathBuf { dir.join(FILENAME) }
fn sync_dir(dir: &Path) -> io::Result<()> { File::open(dir)?.sync_all() }
fn u64_at(b: &[u8], at: usize) -> u64 { u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) }
impl CleanMarker {
    fn encode(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend((self.lanes.len() as u32).to_le_bytes());
        for &(a, b) in &self.lanes {
            out.extend(a.to_le_bytes());
            out.extend(b.to_le_bytes());
        }
        out.push(self.pocket.is_some() as u8);
        if let Some(t) = &self.pocket {
            for v in [t.seq, t.valid_bytes, t.epoch] { out.extend(v.to_le_bytes()); }
            out.extend(t.digest);
        }
        out.push(self.cold.is_some() as u8);
        if let Some(h) = &self.cold { out.extend(h); }
        out
    }
    fn decode(buf: &[u8]) -> Option<Self> {
        let (body, footer) = buf.split_at_checked(buf.len().checked_sub(32)?)?;
        if buf.len() < 44 || &body[..8] != MAGIC || *blake3::hash(body).as_bytes() != footer {
            return None;
        }
        let mut at = 8usize;
        let n = u32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?) as usize;
        at += 4;
        let raw = body.get(at..at.checked_add(n.checked_mul(16)?)?)?;
        let lanes = raw.as_chunks::<16>().0.iter().map(|c| (u64_at(c, 0), u64_at(c, 8))).collect();
        at += n * 16;
        let flag = *body.get(at)?;
        at += 1;
        let pocket = match flag {
            0 => None,
            1 => {
                let b = body.get(at..at + 56)?;
                at += 56;
                Some(PocketTail {
                    seq: u64_at(b, 0),
                    valid_bytes: u64_at(b, 8),
                    epoch: u64_at(b, 16),
                    digest: b[24..56].try_into().ok()?,
                })
            }
            _ => return None,
        };
        let flag = *body.get(at)?;
        at += 1;
        let cold = match flag {
            0 => None,
            1 => {
                let h = body.get(at..at + 32)?.try_into().ok()?;
                at += 32;
                Some(h)
            }
            _ => return None,
        };
        (at == body.len()).then_some(Self { lanes, pocket, cold })
    }
    /// Hash of the committed cold tier: its manifest and the runs the manifest names. A failed
    /// install can leave a staging manifest or an unreferenced run, which the next open removes.
    pub(crate) fn cold_dir_hash(dir: &Path) -> io::Result<Option<[u8; 32]>> {
        let cold = dir.join("cold");
        let manifest = match fs::read(cold.join("MANIFEST")) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let Some(body_len) = manifest.len().checked_sub(32) else { return Ok(None) };
        let (body, footer) = manifest.split_at(body_len);
        if body.len() < 8
            || !(body.len() - 8).is_multiple_of(40)
            || blake3::hash(body).as_bytes() != footer
        {
            return Ok(None);
        }
        let mut names: Vec<String> =
            body[8..].as_chunks::<40>().0.iter().map(|c| format!("{:016x}.run", u64_at(c, 0))).collect();
        names.sort();
        names.dedup();
        let mut h = blake3::Hasher::new();
        h.update(b"cold-dir-v1");
        h.update(b"MANIFEST");
        h.update(&(manifest.len() as u64).to_le_bytes());
        h.update(&manifest);
        for name in names {
            let mut file = match File::open(cold.join(&name)) {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(e),
            };
            let len = file.metadata()?.len();
            h.update(name.as_bytes());
            h.update(&len.to_le_bytes());
            io::copy(&mut file, &mut h)?;
        }
        Ok(Some(*h.finalize().as_bytes()))
    }
    pub(crate) fn load(dir: &Path) -> Option<Self> {
        Self::decode(&fs::read(path(dir)).ok()?)
    }
    pub(crate) fn save(&self, dir: &Path) -> io::Result<()> {
        let mut bytes = self.encode();
        bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
        let tmp = dir.join(format!("{FILENAME}.tmp"));
        let r = (|| {
            let mut f = OpenOptions::new().write(true).create(true).truncate(true).open(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, path(dir))?;
            sync_dir(dir)
        })();
        if r.is_err() { let _ = fs::remove_file(&tmp); }
        r
    }
    pub(crate) fn consume(dir: &Path) -> io::Result<()> {
        match fs::remove_file(path(dir)) {
            Ok(()) => sync_dir(dir),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
    fn damaged_lane(lane: usize, frames: u64) -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "wal_lane_{lane:02}.log is damaged at byte {} and cannot be repaired. There are \
                 saved records after that, so the store was not opened and nothing in it was changed",
                frames * FRAME_SIZE as u64
            ),
        )
    }
    pub(crate) fn check_lane_files(&self, dir: &Path) -> io::Result<()> {
        for (lane, &(frames, _)) in self.lanes.iter().enumerate() {
            if frames == 0 { continue; }
            let len = fs::metadata(dir.join(format!("wal_lane_{lane:02}.log"))).map_or(0, |m| m.len());
            if len < frames.saturating_mul(FRAME_SIZE as u64) {
                return Err(Self::damaged_lane(lane, len / FRAME_SIZE as u64));
            }
        }
        Ok(())
    }
    pub(crate) fn check_lanes(&self, frame_counts: &[u64], chain_hashes: &[u64]) -> io::Result<()> {
        if self.lanes.len() != frame_counts.len() || frame_counts.len() != chain_hashes.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "different WAL lane count"));
        }
        for (lane, &(frames, chain)) in self.lanes.iter().enumerate() {
            if frames != frame_counts[lane] || chain != chain_hashes[lane] {
                return Err(Self::damaged_lane(lane, frame_counts[lane]));
            }
        }
        Ok(())
    }
    pub(crate) fn check_cold(&self, dir: &Path) -> io::Result<()> {
        let Some(want) = self.cold else { return Ok(()) };
        if matches!(Self::cold_dir_hash(dir), Ok(Some(got)) if got == want) { return Ok(()); }
        Err(io::Error::new(io::ErrorKind::InvalidData,
            "the cold tier is damaged or incomplete, so the store was not opened and nothing in it was changed"))
    }
}

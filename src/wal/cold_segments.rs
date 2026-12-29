//! Segmented cold storage: on-disk manifest, space allocation and cleaning policy.
//!
//! Each lane keeps its compacted records in one file made of immutable segments. A
//! manifest names the segments that are live; replacing it atomically is the commit
//! point. Space belonging to a segment in the committed manifest is never written, so a
//! crash at any moment leaves either the old or the new set of segments intact.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

use crate::manifold::fast_crc32;
use crate::simd::gf256::ldc_encode_parity;
use crate::wal::engine::initial_lane_hash;
use crate::wal::frame::{FRAME_SIZE, PARITY_STRIPE_K, chain_hash, compute_frame_crc};

const MANIFEST_MAGIC: &[u8; 8] = b"KOCSEG01";
const HEADER_LEN: usize = 8 + 8 * 5;
const SEGMENT_LEN: usize = 8 * 8;

/// Target data size of one segment, in 4 KiB frames (2 MiB).
pub const SEGMENT_TARGET_FRAMES: u64 = 512;

/// One immutable segment: `data_frames` data frames directly followed by their parity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdSegment {
    pub id: u64,
    /// First frame of the segment within the lane's cold file.
    pub offset: u64,
    pub data_frames: u64,
    pub parity_frames: u64,
    pub records: u64,
    /// Chain hash after the last data frame; ties the manifest to this exact content.
    pub chain_hash: u64,
    /// Smallest and largest `Put` stamp (raw `HlcStamp` bits) in the segment. Disjoint between
    /// segments, except that a segment holding only deletes uses the stamps of those.
    pub min_stamp: u64,
    pub max_stamp: u64,
}

impl ColdSegment {
    #[inline]
    pub fn frames(&self) -> u64 {
        self.data_frames + self.parity_frames
    }

    #[inline]
    pub fn end(&self) -> u64 {
        self.offset + self.frames()
    }

    /// Whether `file` has every data and parity frame of this segment of `lane_id`.
    pub(crate) fn is_whole(&self, lane_id: u16, file: &File) -> io::Result<bool> {
        if self.end() * FRAME_SIZE as u64 > file.metadata()?.len() {
            return Ok(false);
        }
        let mut frames = vec![[0u8; FRAME_SIZE]; self.frames() as usize];
        file.read_exact_at(frames.as_flattened_mut(), self.offset * FRAME_SIZE as u64)?;
        let (data, parity) = frames.split_at(self.data_frames as usize);
        let mut chain = initial_lane_hash(lane_id);
        for frame in data {
            let lsn = u64::from_le_bytes(frame[8..16].try_into().unwrap());
            let crc = compute_frame_crc(frame);
            if frame[44..48] != crc.to_le_bytes() {
                return Ok(false);
            }
            chain = chain_hash(chain, lane_id, lsn, crc);
        }
        let empty = [0u8; FRAME_SIZE];
        let parity_fits = parity.iter().enumerate().all(|(stripe, stored)| {
            let refs: [&[u8]; PARITY_STRIPE_K] = std::array::from_fn(|i| {
                data.get(stripe * PARITY_STRIPE_K + i).unwrap_or(&empty).as_slice()
            });
            let mut expected = [0u8; FRAME_SIZE];
            ldc_encode_parity(&refs, &mut expected);
            expected == *stored
        });
        Ok(chain == self.chain_hash && parity_fits)
    }
}

/// The committed set of segments of one lane, ordered by `min_stamp`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColdManifest {
    pub generation: u64,
    pub next_id: u64,
    /// Durability position of the last hot record absorbed. A sealed hot segment ending at
    /// or before it is already fully contained in the cold segments.
    pub sealed_end: u64,
    /// Highest frame LSN used by any segment so far.
    pub last_lsn: u64,
    /// Largest stamp of a `Put` absorbed from the hot log. Puts of one lane reach the log in
    /// stamp order, so every put of this lane up to here is durable in some segment.
    pub cut_put_stamp: u64,
    pub segments: Vec<ColdSegment>,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("cold manifest: {msg}"))
}

impl ColdManifest {
    pub fn data_frames(&self) -> u64 {
        self.segments.iter().map(|s| s.data_frames).sum()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + 8 + self.segments.len() * SEGMENT_LEN + 4);
        out.extend_from_slice(MANIFEST_MAGIC);
        for v in [
            self.generation,
            self.next_id,
            self.sealed_end,
            self.last_lsn,
            self.cut_put_stamp,
            self.segments.len() as u64,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for s in &self.segments {
            for v in [
                s.id,
                s.offset,
                s.data_frames,
                s.parity_frames,
                s.records,
                s.chain_hash,
                s.min_stamp,
                s.max_stamp,
            ] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let crc = fast_crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let fixed = HEADER_LEN + 8;
        if buf.len() < fixed + 4 || &buf[..8] != MANIFEST_MAGIC {
            return Err(invalid("bad header"));
        }
        let (body, crc) = buf.split_at(buf.len() - 4);
        if fast_crc32(body).to_le_bytes() != crc {
            return Err(invalid("checksum mismatch"));
        }
        let mut words = body[8..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|w| u64::from_le_bytes(*w));
        let mut next = || words.next().ok_or_else(|| invalid("truncated"));
        let mut m = Self {
            generation: next()?,
            next_id: next()?,
            sealed_end: next()?,
            last_lsn: next()?,
            cut_put_stamp: next()?,
            segments: Vec::new(),
        };
        let count = next()? as usize;
        if count.checked_mul(SEGMENT_LEN).and_then(|n| n.checked_add(fixed)) != Some(body.len()) {
            return Err(invalid("length mismatch"));
        }
        for _ in 0..count {
            m.segments.push(ColdSegment {
                id: next()?,
                offset: next()?,
                data_frames: next()?,
                parity_frames: next()?,
                records: next()?,
                chain_hash: next()?,
                min_stamp: next()?,
                max_stamp: next()?,
            });
        }
        let mut by_offset: Vec<_> = m.segments.iter().collect();
        by_offset.sort_unstable_by_key(|s| s.offset);
        if by_offset.windows(2).any(|w| w[0].end() > w[1].offset) {
            return Err(invalid("overlapping segments"));
        }
        Ok(m)
    }

    /// Every segment that may hold the `Put` with `stamp`.
    pub fn segments_spanning(&self, stamp: u64) -> impl Iterator<Item = usize> {
        (0..self.segments.len())
            .filter(move |&i| (self.segments[i].min_stamp..=self.segments[i].max_stamp).contains(&stamp))
    }

    /// Index of the segment whose stamp range contains `stamp`. Looks back over a few
    /// segments because ranges of delete-only segments can lie inside others; good enough for
    /// estimating live data, which is its only use.
    pub fn segment_of(&self, stamp: u64) -> Option<usize> {
        let end = self.segments.partition_point(|s| s.min_stamp <= stamp);
        (end.saturating_sub(4)..end)
            .rev()
            .find(|&i| stamp <= self.segments[i].max_stamp)
    }
}

/// A finished segment that has not been placed on disk yet.
pub struct SegmentImage {
    pub data: Vec<[u8; FRAME_SIZE]>,
    pub parity: Vec<[u8; FRAME_SIZE]>,
    pub records: u64,
    pub chain_hash: u64,
    pub min_stamp: u64,
    pub max_stamp: u64,
}

/// One atomic change to a lane's segments.
pub struct ColdCommit<'a> {
    /// Ids of segments whose surviving records are contained in `add`.
    pub remove: &'a [u64],
    pub add: &'a [SegmentImage],
    pub sealed_end: u64,
    pub last_lsn: u64,
    pub cut_put_stamp: u64,
}

impl ColdCommit<'_> {
    /// Computes the manifest this commit produces, placing new segments only in space that
    /// neither `base` nor `reserved` (frame ranges) occupies.
    pub fn plan(&self, base: &ColdManifest, reserved: &[(u64, u64)]) -> ColdManifest {
        let mut used: Vec<(u64, u64)> = base
            .segments
            .iter()
            .map(|s| (s.offset, s.end()))
            .chain(reserved.iter().copied())
            .collect();
        used.sort_unstable();
        let mut next_id = base.next_id;
        let mut segments: Vec<ColdSegment> = base
            .segments
            .iter()
            .filter(|s| !self.remove.contains(&s.id))
            .copied()
            .collect();
        for img in self.add {
            let need = (img.data.len() + img.parity.len()) as u64;
            let mut offset = 0u64;
            let mut at = used.len();
            for (i, &(start, end)) in used.iter().enumerate() {
                if start >= offset + need {
                    at = i;
                    break;
                }
                offset = offset.max(end);
            }
            used.insert(at, (offset, offset + need));
            segments.push(ColdSegment {
                id: next_id,
                offset,
                data_frames: img.data.len() as u64,
                parity_frames: img.parity.len() as u64,
                records: img.records,
                chain_hash: img.chain_hash,
                min_stamp: img.min_stamp,
                max_stamp: img.max_stamp,
            });
            next_id += 1;
        }
        segments.sort_unstable_by_key(|s| s.min_stamp);
        ColdManifest {
            generation: base.generation + 1,
            next_id,
            sealed_end: self.sealed_end,
            last_lsn: self.last_lsn,
            cut_put_stamp: self.cut_put_stamp,
            segments,
        }
    }
}

/// Chooses which segments to rewrite alongside `ingest_frames` frames of new data.
/// Returns indexes into `segments`; `live[i]` estimates the live records of segment `i`.
///
/// Cleaning starts once dead data outweighs live data and takes the segments with the least
/// live data first: rewriting a segment that is a fraction `p` live costs `p` and frees
/// `1 - p`, so this is the cheapest space available. The work per call is capped in
/// proportion to the new data, which keeps it even instead of arriving in bursts. The cap
/// is lifted if space use reaches three times the live data.
pub fn choose_victims(segments: &[ColdSegment], live: &[u64], ingest_frames: u64) -> Vec<usize> {
    debug_assert_eq!(segments.len(), live.len());
    let live_frames = |i: usize| {
        let s = &segments[i];
        (s.data_frames * live[i].min(s.records)).div_ceil(s.records.max(1))
    };
    let live_total: u64 = (0..segments.len()).map(live_frames).sum::<u64>() + ingest_frames;
    let mut total: u64 = segments.iter().map(|s| s.data_frames).sum::<u64>() + ingest_frames;
    let budget = ingest_frames.max(SEGMENT_TARGET_FRAMES);
    let mut order: Vec<usize> = (0..segments.len()).collect();
    order.sort_by(|&a, &b| {
        (live_frames(a) * segments[b].data_frames).cmp(&(live_frames(b) * segments[a].data_frames))
    });
    let mut picked = vec![false; segments.len()];
    let mut written = 0u64;
    for i in order {
        let keep = live_frames(i);
        let freed = segments[i].data_frames.saturating_sub(keep);
        let over = total > 2 * live_total + SEGMENT_TARGET_FRAMES / 4;
        let far_over = total > 3 * live_total + SEGMENT_TARGET_FRAMES;
        // A segment with nothing live costs no writes, so it is always worth dropping.
        if keep > 0 && (freed == 0 || !over || (written + keep > budget && !far_over)) {
            break;
        }
        picked[i] = true;
        written += keep;
        total -= freed;
    }

    // Many small compactions leave many small segments. Merge neighbours, smallest first, to
    // bound their number. Neighbours only, so stamp ranges stay disjoint.
    let max_segments = (2 * total / SEGMENT_TARGET_FRAMES + 16) as usize;
    let mut kept: Vec<usize> = (0..segments.len()).filter(|&i| !picked[i]).collect();
    while kept.len() > max_segments {
        let size = |k: usize| segments[kept[k]].data_frames;
        let k = (0..kept.len() - 1)
            .min_by_key(|&k| size(k) + size(k + 1))
            .expect("more than one segment");
        picked[kept[k]] = true;
        picked[kept[k + 1]] = true;
        kept.drain(k..k + 2);
    }
    (0..segments.len()).filter(|&i| picked[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(frames: usize, parity: usize, min: u64) -> SegmentImage {
        SegmentImage {
            data: vec![[0; FRAME_SIZE]; frames],
            parity: vec![[0; FRAME_SIZE]; parity],
            records: frames as u64 * 20,
            chain_hash: min ^ 0xABCD,
            min_stamp: min,
            max_stamp: min + 9,
        }
    }

    fn commit<'a>(remove: &'a [u64], add: &'a [SegmentImage]) -> ColdCommit<'a> {
        ColdCommit { remove, add, sealed_end: 5, last_lsn: 6, cut_put_stamp: 7 }
    }

    #[test]
    fn manifest_round_trips_and_rejects_every_damaged_byte() {
        let m = commit(&[], &[image(3, 1, 10), image(5, 1, 30)]).plan(&ColdManifest::default(), &[]);
        let bytes = m.encode();
        assert_eq!(ColdManifest::decode(&bytes).unwrap(), m);
        for i in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[i] ^= 0x10;
            assert!(ColdManifest::decode(&bad).is_err(), "byte {i}");
            assert!(ColdManifest::decode(&bytes[..i]).is_err(), "length {i}");
        }
    }

    #[test]
    fn new_segments_never_overlap_committed_or_reserved_space() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let mut base = ColdManifest::default();
        let mut peak = 0;
        for round in 0..500u64 {
            let reserved = [(next(40), 40 + next(20))];
            let add: Vec<_> = (0..next(4))
                .map(|k| image(1 + next(30) as usize, 1 + next(3) as usize, round * 100 + k * 10))
                .collect();
            let remove: Vec<u64> = base
                .segments
                .iter()
                .filter(|_| next(4) == 0)
                .map(|s| s.id)
                .collect();
            let new = commit(&remove, &add).plan(&base, &reserved);
            let old_ids: Vec<u64> = base.segments.iter().map(|s| s.id).collect();
            for s in new.segments.iter().filter(|s| !old_ids.contains(&s.id)) {
                for (a, b) in base
                    .segments
                    .iter()
                    .map(|o| (o.offset, o.end()))
                    .chain(reserved)
                {
                    assert!(s.end() <= a || s.offset >= b, "round {round}");
                }
            }
            assert_eq!(ColdManifest::decode(&new.encode()).unwrap(), new);
            peak = peak.max(new.segments.iter().map(ColdSegment::end).max().unwrap_or(0));
            base = new;
        }
        assert!(peak < 2_000, "freed space is not being reused: {peak}");
    }

    #[test]
    fn segment_lookup_respects_gaps() {
        let m = commit(&[], &[image(1, 0, 10), image(1, 0, 30)]).plan(&ColdManifest::default(), &[]);
        assert_eq!(m.segment_of(9), None);
        assert_eq!(m.segment_of(10), Some(0));
        assert_eq!(m.segment_of(19), Some(0));
        assert_eq!(m.segment_of(20), None);
        assert_eq!(m.segment_of(39), Some(1));
        assert_eq!(m.segment_of(40), None);
    }

    /// Uniform random overwrites: space stays bounded, and cleaning costs far less than the
    /// one extra write per write that rewriting everything at 2x space would.
    #[test]
    fn cleaning_is_bounded_cheap_and_even() {
        const KEYS: usize = 100_000;
        const PER_FRAME: u64 = 20;
        const INGEST: usize = 10_000;
        let mut rng = 1u64;
        let mut owner = vec![0u64; KEYS];
        let mut segments: Vec<ColdSegment> = Vec::new();
        let mut live: Vec<u64> = Vec::new();
        let mut next_id = 1u64;
        let mut seg = |records: u64, stamp: u64| {
            next_id += 1;
            ColdSegment {
                id: next_id,
                offset: 0,
                data_frames: records.div_ceil(PER_FRAME),
                parity_frames: 0,
                records,
                chain_hash: 0,
                min_stamp: stamp,
                max_stamp: stamp,
            }
        };
        for (i, chunk) in owner.chunks_mut(10_000).enumerate() {
            let s = seg(chunk.len() as u64, i as u64);
            chunk.fill(s.id);
            segments.push(s);
            live.push(10_000);
        }
        let (mut rewritten, mut worst, mut measured) = (0u64, 0u64, 0u64);
        for round in 0..400u64 {
            let mut fresh = Vec::new();
            for _ in 0..INGEST {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let key = (rng % KEYS as u64) as usize;
                if owner[key] != u64::MAX {
                    let i = segments.iter().position(|s| s.id == owner[key]).unwrap();
                    live[i] -= 1;
                    owner[key] = u64::MAX;
                    fresh.push(key);
                }
            }
            let ingest = (fresh.len() as u64).div_ceil(PER_FRAME);
            let victims = choose_victims(&segments, &live, ingest);
            let moved: u64 = victims.iter().map(|&i| live[i]).sum();
            if round >= 100 {
                rewritten += moved;
                measured += fresh.len() as u64;
                worst = worst.max(moved);
            }
            let ids: Vec<u64> = victims.iter().map(|&i| segments[i].id).collect();
            let merged = seg(moved.max(1), 1_000 + round * 2);
            for o in owner.iter_mut().filter(|o| ids.contains(o)) {
                *o = merged.id;
            }
            let new = seg(fresh.len() as u64, 1_001 + round * 2);
            for k in &fresh {
                owner[*k] = new.id;
            }
            for &i in victims.iter().rev() {
                segments.remove(i);
                live.remove(i);
            }
            if moved > 0 {
                segments.push(merged);
                live.push(moved);
            }
            segments.push(new);
            live.push(fresh.len() as u64);
            let total: u64 = segments.iter().map(|s| s.records).sum();
            assert!(total < 3 * KEYS as u64, "round {round}: {total}");
        }
        let extra = rewritten as f64 / measured as f64;
        assert!(extra < 0.6, "cleaning rewrote {extra:.2} records per new record");
        assert!(worst < 2 * INGEST as u64 + 10_000, "burst of {worst}");
    }

    #[test]
    fn tiny_segments_are_merged_into_a_bounded_number() {
        let mut segments = Vec::new();
        for i in 0..200u64 {
            segments.push(ColdSegment {
                id: i,
                offset: i,
                data_frames: 1,
                parity_frames: 0,
                records: 5,
                chain_hash: 0,
                min_stamp: i * 10,
                max_stamp: i * 10 + 5,
            });
        }
        let live = vec![5; 200];
        let victims = choose_victims(&segments, &live, 1);
        assert!(200 - victims.len() <= 17);
        assert!(choose_victims(&segments[..10], &live[..10], 1).is_empty());
    }
}

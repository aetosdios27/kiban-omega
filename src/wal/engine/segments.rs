//! Segmented cold compaction: folds a lane's sealed hot segment into immutable cold
//! segments, rewriting only the old segments with the most dead data.
//!
//! Which records may be dropped is decided by proof (see `drop_superseded`). How many
//! records of a segment are live is only an estimate, used to choose what to rewrite.

use super::*;
use crate::wal::cold_segments::{
    ColdCommit, ColdManifest, ColdSegment, SEGMENT_TARGET_FRAMES, SegmentImage, choose_victims,
};

/// Beyond this many unprocessed stamps, count live records by scanning the index instead.
const MAX_SUPERSEDED: usize = 1 << 21;

/// Index lookups per shard lock acquisition, so waiting puts are never held up for long.
const LOOKUP_SLICE: usize = 64;

/// Stamps of records that stopped being the current version of their key since the last
/// compaction of their lane.
#[derive(Default)]
pub struct SupersededLog {
    enabled: bool,
    overflowed: bool,
    stamps: Vec<u64>,
}

impl SupersededLog {
    pub(super) fn enabled(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    #[inline]
    pub(super) fn push(&mut self, stamp: HlcStamp, lane_idx: usize) {
        if !self.enabled || stamp.core_id() as usize != lane_idx {
            return;
        }
        if self.stamps.len() < MAX_SUPERSEDED {
            self.stamps.push(stamp.as_u64());
        } else {
            self.overflowed = true;
        }
    }
}

/// Live-record estimates for one lane's segments, kept between compactions.
#[derive(Default)]
pub(super) struct SegmentAccounting {
    /// Live records by segment id; `None` until counted for the first time.
    live: Option<HashMap<u64, u64>>,
    /// Superseded stamps not yet reflected in `live`.
    pending: Vec<u64>,
}

/// Loads one segment, repairing up to one damaged frame per parity stripe. Returns the frames,
/// their headers and the positions that were repaired.
#[allow(clippy::type_complexity)]
fn load_segment<B: StorageBackend>(
    backend: &B,
    lane_id: u16,
    seg: &ColdSegment,
    enable_parity: bool,
) -> io::Result<(
    Vec<[u8; FRAME_SIZE]>,
    Vec<Option<crate::wal::frame::FrameHeader>>,
    Vec<usize>,
)> {
    let (mut frames, parity) = backend.read_cold_segment(lane_id, seg)?;
    let mut headers: Vec<_> = frames.iter().map(validate_frame_header_and_body).collect();
    let healed = WalEngine::<B>::heal_stripe_frames(
        &mut frames,
        &mut headers,
        enable_parity,
        |stripe, out| {
            let Some(p) = parity.get(stripe as usize) else {
                return Ok(false);
            };
            *out = *p;
            Ok(true)
        },
    )?;
    Ok((frames, headers, healed))
}

/// Replays one segment into `latest`, failing unless every record in it is accounted for.
pub(super) fn replay_segment<B: StorageBackend>(
    backend: &B,
    lane_id: u16,
    seg: &ColdSegment,
    enable_parity: bool,
    latest: &mut HashMap<Vec<u8>, (WalRecord, bool)>,
    tombstones: &mut HashMap<Vec<u8>, WalRecord>,
    delete_mem_ids: &mut Vec<(HlcStamp, MemoryId)>,
) -> io::Result<Vec<(u64, [u8; FRAME_SIZE])>> {
    let (frames, headers, healed) = load_segment(backend, lane_id, seg, enable_parity)?;
    let end = replay_cold_chain(lane_id, &frames, &headers, latest, tombstones, delete_mem_ids);
    if !end.is_some_and(|e| e.chain_hash == seg.chain_hash && e.records as u64 == seg.records) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cold segment {} on lane {lane_id} is damaged beyond what parity can repair",
                seg.id
            ),
        ));
    }
    Ok(healed
        .into_iter()
        .map(|pos| (pos as u64, frames[pos]))
        .collect())
}

impl<B: StorageBackend> WalEngine<B> {
    pub(super) fn new_segment_accounting(num_lanes: usize) -> Box<[Mutex<SegmentAccounting>]> {
        (0..num_lanes).map(|_| Mutex::default()).collect()
    }

    /// Lets puts that are waiting for this lane's shard go first.
    fn yield_to_puts(&self, lane_idx: usize) {
        while self.shard_writers_waiting[lane_idx].load(Ordering::Acquire) > 0 {
            thread::yield_now();
        }
    }

    /// Counts the live records of every segment from the in-memory index, a slab chunk at a
    /// time. Writes that land in between can skew the result slightly.
    fn count_live(&self, lane_idx: usize, manifest: &ColdManifest) -> HashMap<u64, u64> {
        let mut live: HashMap<u64, u64> = manifest.segments.iter().map(|s| (s.id, 0)).collect();
        let mut count = |stamp: HlcStamp| {
            if stamp.core_id() as usize == lane_idx
                && let Some(i) = manifest.segment_of(stamp.as_u64())
            {
                *live.get_mut(&manifest.segments[i].id).expect("known id") += 1;
            }
        };
        for chunk_idx in 0.. {
            let st = self.shards[lane_idx].read().unwrap();
            let Some(chunk) = st.live_keys.chunk(chunk_idx) else {
                break;
            };
            chunk.iter().for_each(|e| count(e.stamp));
            drop(st);
            self.yield_to_puts(lane_idx);
        }
        for start in (0..).step_by(4096) {
            let st = self.shards[lane_idx].read().unwrap();
            let Some(rest) = st.minted_log.get(start..).filter(|r| !r.is_empty()) else {
                break;
            };
            rest.iter().take(4096).for_each(|m| count(m.stamp));
            drop(st);
            self.yield_to_puts(lane_idx);
        }
        live
    }

    /// Removes cold records whose key has a newer version that is certain to be durable in
    /// this lane's cold data once the current compaction commits.
    ///
    /// A lane's records reach its log in stamp order as long as they belong to the shard of
    /// the same number, because both the stamp and the append happen under that shard's lock.
    /// So everything of that shard up to `cut`, the largest `Put` stamp folded in so far, is
    /// durable. A newer version beyond `cut`, or logged by another lane, proves nothing: it
    /// could still be lost in a crash, and the old version must then come back.
    fn drop_superseded(&self, lane_idx: usize, cut: u64, records: &mut Vec<(WalRecord, bool)>) {
        let num_lanes = self.config.num_lanes;
        let mut dropped = vec![false; records.len()];
        let mut missing: Vec<usize> = Vec::new();
        let cold: Vec<usize> = (0..records.len()).filter(|&i| records[i].1).collect();
        for slice in cold.chunks(LOOKUP_SLICE) {
            let st = self.shards[lane_idx].read().unwrap();
            for &i in slice {
                let rec = &records[i].0;
                match st.live_keys.get(&rec.key) {
                    Some(e) => {
                        dropped[i] = e.stamp > rec.stamp
                            && e.stamp.core_id() as usize == lane_idx
                            && e.stamp.as_u64() <= cut;
                    }
                    None => missing.push(i),
                }
            }
            drop(st);
            self.yield_to_puts(lane_idx);
        }
        // Keys deleted before the last restart are only remembered as tombstones.
        for slice in missing.chunks(LOOKUP_SLICE) {
            let front = self.fronts[lane_idx].lock().unwrap();
            for &i in slice {
                let rec = &records[i].0;
                dropped[i] = front.tombstones.get(&rec.key).is_some_and(|t| {
                    t.stamp > rec.stamp
                        && t.memory_id.arena_id() as usize % num_lanes == lane_idx
                        && t.stamp.as_u64() <= cut
                });
            }
        }
        let mut it = dropped.into_iter();
        records.retain(|_| !it.next().expect("one flag per record"));
    }

    /// Folds the winners of the sealed hot segment (`latest`) into the lane's segments, then
    /// retires the sealed segment and installs the compressed payloads in memory. Puts and
    /// commits continue throughout.
    pub(super) fn compact_into_segments(
        &self,
        lane_idx: usize,
        codec: Option<&LangCodec>,
        mut latest: HashMap<Vec<u8>, (WalRecord, bool)>,
        seal_out: &HotSegmentScanOut,
    ) -> io::Result<(usize, LtHash, LtHash)> {
        let lane_id = lane_idx as u16;
        let mut accounting = self.segment_accounting[lane_idx].lock().unwrap();
        let committed = self.backend.read_cold_manifest(lane_id)?;
        let mut encoder = ColdEncoder::default();

        if committed
            .as_ref()
            .is_some_and(|m| m.sealed_end >= seal_out.durable_lsn)
        {
            // An earlier attempt committed these records but could not retire the segment.
            for (rec, _) in latest.values() {
                encoder.encode(codec, rec);
            }
            self.backend.retire_sealed_hot_segment(lane_id)?;
            return Ok(self.install_compressed(lane_idx, encoder));
        }

        let first_commit = committed.is_none();
        let manifest = committed.unwrap_or_default();
        if first_commit {
            let old = self.io_states[lane_idx].lock().unwrap().cold.clone();
            self.merge_cold_extent(lane_id, old.data_frames, &mut latest)?;
        }

        // Bring the live estimates up to date.
        let accounting = &mut *accounting;
        let mut stamps = Vec::new();
        let overflowed = {
            let mut st = self.lock_shard_foreground(lane_idx);
            std::mem::swap(&mut stamps, &mut st.superseded.stamps);
            std::mem::take(&mut st.superseded.overflowed)
        };
        accounting.pending.append(&mut stamps);
        if overflowed || accounting.live.is_none() {
            accounting.live = Some(self.count_live(lane_idx, &manifest));
            accounting
                .pending
                .retain(|&s| manifest.segment_of(s).is_none());
        }
        accounting.pending.sort_unstable();
        let known = accounting.live.as_ref().expect("counted above");
        let mut live: Vec<u64> = manifest
            .segments
            .iter()
            .map(|s| known.get(&s.id).copied().unwrap_or(s.records))
            .collect();
        for &stamp in &accounting.pending {
            if let Some(i) = manifest.segment_of(stamp) {
                live[i] = live[i].saturating_sub(1);
            }
        }

        let old_records: u64 = manifest.segments.iter().map(|s| s.records).sum();
        let ingest_frames = if old_records == 0 {
            seal_out.frames_replayed as u64
        } else {
            (latest.len() as u64 * manifest.data_frames()).div_ceil(old_records)
        };
        let mut victims = choose_victims(&manifest.segments, &live, ingest_frames);
        // Payloads to erase go out together with the deletes coming in: the rewrite below merges
        // the segments holding them with `latest`, where the delete wins.
        let erased = latest.values().filter(|(_, from_cold)| !from_cold).filter_map(|(r, _)| r.erases());
        victims.extend(erased.flat_map(|stamp| manifest.segments_spanning(stamp)));
        victims.sort_unstable();
        victims.dedup();
        for &i in &victims {
            replay_segment(
                self.backend.as_ref(),
                lane_id,
                &manifest.segments[i],
                self.config.enable_parity,
                &mut latest,
                &mut HashMap::new(),
                &mut Vec::new(),
            )?;
        }

        let cut = latest
            .values()
            .filter(|(r, _)| r.op == WalOp::Put)
            .map(|(r, _)| r.stamp.as_u64())
            .max()
            .unwrap_or(0)
            .max(manifest.cut_put_stamp);
        let mut records: Vec<(WalRecord, bool)> = latest.into_values().collect();
        self.drop_superseded(lane_idx, cut, &mut records);
        records.sort_unstable_by_key(|(r, _)| r.stamp);

        // Segments must not interleave in time, or stamps could not be mapped back to them.
        let survivors: Vec<ColdSegment> = (0..manifest.segments.len())
            .filter(|i| !victims.contains(i))
            .map(|i| manifest.segments[i])
            .collect();
        let survivor_between = |a: u64, b: u64| {
            survivors.partition_point(|s| s.min_stamp < a)
                != survivors.partition_point(|s| s.min_stamp < b)
        };
        let mut last_lsn = manifest.last_lsn.max(seal_out.max_lsn).max(
            // A lane that is still in the old format keeps numbering after it.
            self.io_states[lane_idx].lock().unwrap().cold.last_lsn,
        );
        let mut images: Vec<SegmentImage> = Vec::new();
        let mut new_live: Vec<u64> = Vec::new();
        let mut open = OpenSegment::default();
        for (rec, from_cold) in &records {
            let stamp = rec.stamp.as_u64();
            let is_put = rec.op == WalOp::Put;
            let split = is_put && open.puts.is_some_and(|(_, last)| survivor_between(last, stamp));
            if split || open.builder.frames.len() as u64 >= SEGMENT_TARGET_FRAMES {
                new_live.push(open.live);
                images.push(self.seal_segment(lane_id, std::mem::take(&mut open), &mut last_lsn)?);
            }
            // Records that did not shrink the first time will not shrink now either.
            let encoded = if *from_cold {
                None
            } else {
                encoder.encode(codec, rec)
            };
            let (value, compressed) = match &encoded {
                Some(enc) => (enc.as_slice(), true),
                None => (rec.value.as_slice(), rec.compressed),
            };
            open.builder.push_slices(
                rec.op,
                rec.stamp,
                rec.memory_id,
                rec.rank_metric,
                rec.decay_meta,
                &rec.prefix,
                &rec.key,
                rec.field.as_deref(),
                value,
                compressed,
            );
            let range = if is_put { &mut open.puts } else { &mut open.deletes };
            *range = Some((range.map_or(stamp, |(first, _)| first), stamp));
            open.live += u64::from(accounting.pending.binary_search(&stamp).is_err());
        }
        if open.builder.total_records > 0 {
            new_live.push(open.live);
            images.push(self.seal_segment(lane_id, open, &mut last_lsn)?);
        }

        let removed: Vec<u64> = victims.iter().map(|&i| manifest.segments[i].id).collect();
        let committed = self.backend.commit_cold_segments(
            lane_id,
            &ColdCommit {
                remove: &removed,
                add: &images,
                sealed_end: seal_out.durable_lsn,
                last_lsn,
                cut_put_stamp: cut,
            },
        )?;
        drop(images);

        let mut now_live: HashMap<u64, u64> = manifest
            .segments
            .iter()
            .zip(&live)
            .filter(|(s, _)| !removed.contains(&s.id))
            .map(|(s, &n)| (s.id, n))
            .collect();
        now_live.extend((manifest.next_id..).zip(new_live));
        accounting.live = Some(now_live);
        // Newer stamps belong to records still in the hot log.
        accounting.pending.retain(|&s| s > cut);
        self.io_states[lane_idx].lock().unwrap().cold =
            ColdExtentState::from_manifest(lane_id, &committed);

        self.backend.retire_sealed_hot_segment(lane_id)?;
        Ok(self.install_compressed(lane_idx, encoder))
    }

    /// Finalizes, protects and fully re-verifies one new segment.
    fn seal_segment(
        &self,
        lane_id: u16,
        open: OpenSegment,
        last_lsn: &mut u64,
    ) -> io::Result<SegmentImage> {
        let (min_stamp, max_stamp) = open.puts.or(open.deletes).expect("segment has records");
        let (mut data, metas, records) = open.builder.finish();
        let first_lsn = *last_lsn;
        let init = initial_lane_hash(lane_id);
        let (chain, last, _) =
            Self::finalize_compacted_lane_frames_from(lane_id, first_lsn, init, 0, &mut data, &metas)?;
        let parity = if self.config.enable_parity {
            Self::encode_delta_parity_frames(0, &[], &data)
        } else {
            Vec::new()
        };
        Self::verify_compacted_lane_image_from(
            lane_id,
            first_lsn,
            init,
            0,
            &[],
            records,
            &data,
            &parity,
            chain,
            self.config.enable_parity,
        )?;
        *last_lsn = last;
        Ok(SegmentImage {
            data,
            parity,
            records: records as u64,
            chain_hash: chain,
            min_stamp,
            max_stamp,
        })
    }
}

/// A segment being filled.
struct OpenSegment {
    builder: CompactedFrameBuilder,
    /// First and last stamp of the puts. Deletes are tracked apart because one can be logged
    /// after later puts, which would make the ranges of different segments overlap.
    puts: Option<(u64, u64)>,
    deletes: Option<(u64, u64)>,
    live: u64,
}

impl Default for OpenSegment {
    fn default() -> Self {
        Self {
            builder: CompactedFrameBuilder::new(),
            puts: None,
            deletes: None,
            live: 0,
        }
    }
}

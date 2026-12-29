//! Segmented cold compaction: folds a lane's sealed hot segment into immutable cold
//! segments, rewriting only the old segments with the most dead data.
//!
//! Which records may be dropped is decided by proof (see `drop_superseded`). How many
//! records of a segment are live is only an estimate, used to choose what to rewrite.

use std::hash::BuildHasher;

use super::*;
use crate::retrieval::seismic::FxBuildHasher;
use crate::wal::cold_segments::{
    ColdCommit, ColdManifest, ColdSegment, SEGMENT_TARGET_FRAMES, SegmentImage, choose_victims,
};
use crate::wal::frame::RecordView;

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
    let mut sink =
        LatestRecords { from_cold: true, latest, tombstones, hot_superseded_puts: None, delete_mem_ids };
    let end = replay_cold_chain(lane_id, &frames, &headers, &mut sink);
    check_segment(lane_id, seg, end)?;
    Ok(healed
        .into_iter()
        .map(|pos| (pos as u64, frames[pos]))
        .collect())
}

/// Fails unless every record of `seg` is accounted for.
fn check_segment(lane_id: u16, seg: &ColdSegment, end: Option<ColdChainEnd>) -> io::Result<()> {
    if !end.is_some_and(|e| e.chain_hash == seg.chain_hash && e.records as u64 == seg.records) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cold segment {} on lane {lane_id} is damaged beyond what parity can repair",
                seg.id
            ),
        ));
    }
    Ok(())
}

/// The records of a frame chain, left where they were read. Copying each into maps of its own was
/// most of what a compaction did besides waiting for the drive.
#[derive(Default)]
struct RecordSource {
    from_cold: bool,
    frames: Vec<[u8; FRAME_SIZE]>,
    /// Records that were spread over several frames.
    large: Vec<Vec<u8>>,
    places: Vec<Place>,
}

/// Where a record is, and what is needed of it until it is copied: by then it has long left the
/// processor's caches.
struct Place {
    /// `None` for one that is in `large`, at `start`.
    frame: Option<u32>,
    start: u32,
    end: u32,
    key_hash: u64,
    stamp: HlcStamp,
    is_put: bool,
    erases: Option<u64>,
}

impl RecordSource {
    fn note(&mut self, record: RecordView<'_>, frame: Option<u32>, start: usize) {
        self.places.push(Place {
            frame,
            start: start as u32,
            end: (start + record.bytes().len()) as u32,
            key_hash: FxBuildHasher.hash_one(record.key()),
            stamp: record.stamp(),
            is_put: record.is_put(),
            erases: record.erases(),
        });
    }

    fn record(&self, place: &Place) -> RecordView<'_> {
        let bytes = match place.frame {
            Some(frame) => &self.frames[frame as usize][place.start as usize..place.end as usize],
            None => self.large[place.start as usize].as_slice(),
        };
        RecordView::split_first(bytes).expect("checked when it was found").0
    }

    /// Every record of a committed segment.
    fn of_segment<B: StorageBackend>(
        backend: &B,
        lane_id: u16,
        seg: &ColdSegment,
        enable_parity: bool,
    ) -> io::Result<Self> {
        let (frames, headers, _) = load_segment(backend, lane_id, seg, enable_parity)?;
        let mut source = Self { from_cold: true, ..Self::default() };
        let end = replay_cold_chain(lane_id, &frames, &headers, &mut source);
        check_segment(lane_id, seg, end)?;
        source.frames = frames;
        Ok(source)
    }
}

impl RecordSink for RecordSource {
    fn data_frame(&mut self, at: usize, payload: &[u8], records: u32) -> usize {
        let mut rest = payload;
        for _ in 0..records {
            let (record, after) = RecordView::split_first(rest).expect("pre-validated record");
            self.note(record, Some(at as u32), FRAME_HEADER_LEN + payload.len() - rest.len());
            rest = after;
        }
        records as usize
    }

    fn large_record(&mut self, bytes: Vec<u8>) -> bool {
        let Some((record, [])) = RecordView::split_first(&bytes) else { return false };
        self.note(record, None, self.large.len());
        self.large.push(bytes);
        true
    }
}

/// A record that may go into a new segment.
#[derive(Clone, Copy)]
struct Candidate<'a> {
    source: &'a RecordSource,
    place: &'a Place,
}

impl<'a> Candidate<'a> {
    fn record(self) -> RecordView<'a> {
        self.source.record(self.place)
    }

    /// The length of [`Self::record`].
    fn len(self) -> usize {
        match self.place.frame {
            Some(_) => (self.place.end - self.place.start) as usize,
            None => self.source.large[self.place.start as usize].len(),
        }
    }
}

/// The newest version of every key in `sources`. Of two copies of the same one, that from cold
/// storage wins: it may be compressed already.
fn newest_versions(sources: &[RecordSource]) -> Vec<Candidate<'_>> {
    let total = sources.iter().map(|s| s.places.len()).sum();
    let mut by_hash: HashMap<u64, u32, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(total, FxBuildHasher);
    let mut newest: Vec<Option<Candidate<'_>>> = Vec::with_capacity(total);
    for source in sources {
        for place in &source.places {
            let new = Candidate { source, place };
            let mut hash = place.key_hash;
            loop {
                let next = newest.len() as u32;
                let slot = by_hash.entry(hash).or_insert(next);
                if *slot == next {
                    newest.push(Some(new));
                    break;
                }
                let old = &mut newest[*slot as usize];
                let version = old.expect("the map only has the newest");
                if version.record().key() == new.record().key() {
                    let wins_tie = source.from_cold || !version.source.from_cold;
                    let (stamp, before) = (place.stamp, version.place.stamp);
                    if stamp > before || (stamp == before && wins_tie) {
                        // At the end instead of in its place: most are in the order of their
                        // stamps, and stay so.
                        *old = None;
                        *slot = next;
                        newest.push(Some(new));
                    }
                    break;
                }
                // Another key with the same hash: take the next free one.
                hash = hash.wrapping_add(1);
            }
        }
    }
    newest.into_iter().flatten().collect()
}

/// What a sealed hot segment became.
enum Folded {
    /// All of it is in cold storage already, or there was nothing in it. The records only have to
    /// be compressed in memory.
    Absorbed(ColdEncoder),
    New(NewSegments),
}

/// Segments that are ready to be committed.
struct NewSegments {
    images: Vec<SegmentImage>,
    removed: Vec<u64>,
    sealed_end: u64,
    last_lsn: u64,
    cut: u64,
    /// Live records by segment id, as they will be after the commit.
    live: HashMap<u64, u64>,
    encoder: ColdEncoder,
}

impl NewSegments {
    fn commit(&self) -> ColdCommit<'_> {
        ColdCommit {
            remove: &self.removed,
            add: &self.images,
            sealed_end: self.sealed_end,
            last_lsn: self.last_lsn,
            cut_put_stamp: self.cut,
        }
    }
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
    fn drop_superseded(&self, lane_idx: usize, cut: u64, records: &mut Vec<Candidate<'_>>) {
        let num_lanes = self.config.num_lanes;
        let mut dropped = vec![false; records.len()];
        let mut missing: Vec<usize> = Vec::new();
        let cold: Vec<usize> = (0..records.len()).filter(|&i| records[i].source.from_cold).collect();
        for slice in cold.chunks(LOOKUP_SLICE) {
            let st = self.shards[lane_idx].read().unwrap();
            for &i in slice {
                let rec = &records[i];
                match st.live_keys.get(rec.record().key()) {
                    Some(e) => {
                        dropped[i] = e.stamp > rec.place.stamp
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
                let rec = &records[i];
                dropped[i] = front.tombstones.get(rec.record().key()).is_some_and(|t| {
                    t.stamp > rec.place.stamp
                        && t.memory_id.arena_id() as usize % num_lanes == lane_idx
                        && t.stamp.as_u64() <= cut
                });
            }
        }
        let mut it = dropped.into_iter();
        records.retain(|_| !it.next().expect("one flag per record"));
    }

    /// Folds the sealed hot segment into the lane's segments, then retires it and installs the
    /// compressed payloads in memory. Puts and commits continue throughout.
    pub(super) fn compact_into_segments(
        &self,
        lane_idx: usize,
        codec: Option<&LangCodec>,
    ) -> io::Result<(usize, LtHash, LtHash)> {
        let lane_id = lane_idx as u16;
        let encoder = match self.fold_sealed(lane_idx, codec)? {
            Folded::Absorbed(encoder) => encoder,
            Folded::New(new) => {
                let committed = self.backend.commit_cold_segments(lane_id, &new.commit())?;
                self.adopt_segments(lane_idx, new, &committed)
            }
        };
        self.backend.retire_sealed_hot_segment(lane_id)?;
        Ok(self.install_compressed(lane_idx, encoder))
    }

    /// Builds the segments that take in the sealed hot segment. Changes nothing yet.
    fn fold_sealed(&self, lane_idx: usize, codec: Option<&LangCodec>) -> io::Result<Folded> {
        let lane_id = lane_idx as u16;
        let sealed_end = self.io_states[lane_idx].lock().unwrap().sealed_end;
        let mut hot = RecordSource::default();
        let (seal_out, frames) = Self::walk_hot_segment(
            self.backend.as_ref(),
            lane_id,
            true,
            self.config.enable_parity,
            &mut hot,
        )?;
        hot.frames = frames;
        self.check_sealed_scan(lane_id, &seal_out, sealed_end)?;
        let mut encoder = ColdEncoder::default();
        if seal_out.records_replayed == 0 {
            return Ok(Folded::Absorbed(encoder));
        }

        let mut accounting = self.segment_accounting[lane_idx].lock().unwrap();
        let committed = self.backend.read_cold_manifest(lane_id)?;
        if committed
            .as_ref()
            .is_some_and(|m| m.sealed_end >= seal_out.durable_lsn)
        {
            // An earlier attempt committed these records but could not retire the segment.
            if codec.is_some() {
                for found in newest_versions(std::slice::from_ref(&hot)) {
                    encoder.encode(codec, &found.record().decode());
                }
            }
            return Ok(Folded::Absorbed(encoder));
        }

        let first_commit = committed.is_none();
        let manifest = committed.unwrap_or_default();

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

        // Payloads to erase go out together with the deletes coming in: the rewrite below merges
        // the segments holding them with the hot records, where the delete wins.
        let mut victims: Vec<usize> = hot
            .places
            .iter()
            .filter_map(|place| place.erases)
            .flat_map(|stamp| manifest.segments_spanning(stamp))
            .collect();
        let mut sources = vec![hot];
        if first_commit {
            let old = self.io_states[lane_idx].lock().unwrap().cold.clone();
            sources.extend(self.unsegmented_records(lane_id, old.data_frames)?);
        }
        let old_records: u64 = manifest.segments.iter().map(|s| s.records).sum();
        let ingest_frames = if old_records == 0 {
            seal_out.frames_replayed as u64
        } else {
            let keys = newest_versions(&sources).len() as u64;
            (keys * manifest.data_frames()).div_ceil(old_records)
        };
        victims.extend(choose_victims(&manifest.segments, &live, ingest_frames));
        victims.sort_unstable();
        victims.dedup();
        for old in in_parallel(&victims, |&i| {
            let backend = self.backend.as_ref();
            RecordSource::of_segment(backend, lane_id, &manifest.segments[i], self.config.enable_parity)
        }) {
            sources.push(old?);
        }

        let mut records = newest_versions(&sources);
        let cut = records
            .iter()
            .filter(|c| c.place.is_put)
            .map(|c| c.place.stamp.as_u64())
            .max()
            .unwrap_or(0)
            .max(manifest.cut_put_stamp);
        self.drop_superseded(lane_idx, cut, &mut records);
        // Mostly in order already, which this sort is fast for.
        records.sort_by_key(|c| c.place.stamp);

        // Segments must not interleave in time, or stamps could not be mapped back to them.
        let survivors: Vec<ColdSegment> = (0..manifest.segments.len())
            .filter(|i| !victims.contains(i))
            .map(|i| manifest.segments[i])
            .collect();
        let survivor_between = |a: u64, b: u64| {
            survivors.partition_point(|s| s.min_stamp < a)
                != survivors.partition_point(|s| s.min_stamp < b)
        };
        // Records that did not shrink the first time will not shrink now either.
        let mut packed: HashMap<usize, (WalRecord, Vec<u8>)> = HashMap::new();
        if codec.is_some() {
            for (i, c) in records.iter().enumerate().filter(|(_, c)| c.place.is_put && !c.source.from_cold) {
                if !c.record().is_compressed() {
                    let rec = c.record().decode();
                    if let Some(value) = encoder.encode(codec, &rec) {
                        packed.insert(i, (rec, value));
                    }
                }
            }
        }
        // Where each segment ends has to be known first, so that they can be filled side by side.
        let mut plans: Vec<SegmentPlan> = Vec::new();
        let mut size = PackedSize::default();
        let mut last_put = None;
        for (i, c) in records.iter().enumerate() {
            let stamp = c.place.stamp.as_u64();
            let split = c.place.is_put && last_put.is_some_and(|last| survivor_between(last, stamp));
            if plans.is_empty() || split || size.sealed_frames >= SEGMENT_TARGET_FRAMES {
                plans.push(SegmentPlan { records: i..i, frames: 0 });
                size = PackedSize::default();
                last_put = None;
            }
            if c.place.is_put {
                last_put = Some(stamp);
            }
            size.add(packed.get(&i).map_or_else(
                || c.len(),
                |(rec, value)| {
                    let field = rec.field.as_deref();
                    WalRecord::encoded_len_slices(rec.decay_meta, &rec.prefix, &rec.key, field, value)
                },
            ));
            let plan = plans.last_mut().expect("there is one now");
            plan.records.end = i + 1;
            plan.frames = size.frames();
        }

        let removed: Vec<u64> = victims.iter().map(|&i| manifest.segments[i].id).collect();
        let mut now_live: HashMap<u64, u64> = manifest
            .segments
            .iter()
            .zip(&live)
            .filter(|(s, _)| !removed.contains(&s.id))
            .map(|(s, &n)| (s.id, n))
            .collect();
        // A lane that is still in the old format keeps numbering after it.
        let mut last_lsn = manifest
            .last_lsn
            .max(seal_out.max_lsn)
            .max(self.io_states[lane_idx].lock().unwrap().cold.last_lsn);
        let mut jobs = Vec::with_capacity(plans.len());
        for plan in plans {
            let first_lsn = last_lsn;
            last_lsn = last_lsn
                .checked_add(plan.frames)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "compacted lane LSN overflow"))?;
            jobs.push((plan, first_lsn));
        }
        // Each has a chain of its own, so the order they are done in does not matter.
        let superseded = &accounting.pending;
        let made = in_parallel(&jobs, |(plan, first_lsn)| {
            let mut open = OpenSegment::default();
            for i in plan.records.clone() {
                let c = records[i];
                let stamp = c.place.stamp.as_u64();
                match packed.get(&i) {
                    Some((rec, value)) => open.builder.push_slices(
                        rec.op,
                        rec.stamp,
                        rec.memory_id,
                        rec.rank_metric,
                        rec.decay_meta,
                        &rec.prefix,
                        &rec.key,
                        rec.field.as_deref(),
                        value,
                        true,
                    ),
                    None => open.builder.push_encoded(c.place.stamp, c.record().bytes()),
                }
                let range = if c.place.is_put { &mut open.puts } else { &mut open.deletes };
                *range = Some((range.map_or(stamp, |(first, _)| first), stamp));
                open.live += u64::from(superseded.binary_search(&stamp).is_err());
            }
            let live = open.live;
            let image = self.seal_segment(lane_id, open, *first_lsn)?;
            if image.data.len() as u64 != plan.frames {
                return Err(io::Error::other("a compacted segment has another size than planned"));
            }
            Ok((image, live))
        });
        let mut images = Vec::with_capacity(made.len());
        for (id, made) in (manifest.next_id..).zip(made) {
            let (image, live) = made?;
            images.push(image);
            now_live.insert(id, live);
        }
        Ok(Folded::New(NewSegments {
            images,
            removed,
            sealed_end: seal_out.durable_lsn,
            last_lsn,
            cut,
            live: now_live,
            encoder,
        }))
    }

    /// Takes note of a commit that is durable. Returns what is left to install in memory.
    fn adopt_segments(&self, lane_idx: usize, new: NewSegments, committed: &ColdManifest) -> ColdEncoder {
        let mut accounting = self.segment_accounting[lane_idx].lock().unwrap();
        accounting.live = Some(new.live);
        // Newer stamps belong to records still in the hot log.
        accounting.pending.retain(|&s| s > new.cut);
        self.io_states[lane_idx].lock().unwrap().cold =
            ColdExtentState::from_manifest(lane_idx as u16, committed);
        new.encoder
    }

    /// The records of a lane that has cold data from before there were segments.
    fn unsegmented_records(&self, lane_id: u16, data_frames: u64) -> io::Result<Option<RecordSource>> {
        if data_frames == 0 {
            return Ok(None);
        }
        let mut source = RecordSource { from_cold: true, ..RecordSource::default() };
        source.frames = self.read_cold_extent(lane_id, data_frames, &mut source)?;
        Ok(Some(source))
    }

    /// Finalizes, protects and fully re-verifies a new segment.
    fn seal_segment(&self, lane_id: u16, open: OpenSegment, first_lsn: u64) -> io::Result<SegmentImage> {
        let (min_stamp, max_stamp) = open.puts.or(open.deletes).expect("segment has records");
        let (mut data, metas, records) = open.builder.finish();
        let init = initial_lane_hash(lane_id);
        let (chain, _, _) =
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
        Ok(SegmentImage {
            data,
            parity,
            records: records as u64,
            chain_hash: chain,
            min_stamp,
            max_stamp,
        })
    }

    /// Whether [`Self::purge_erased`] works with this backend.
    pub(crate) fn can_purge(&self) -> bool {
        self.backend.supports_staged_commits()
    }

    /// Removes everything erased so far from the files of the store. Only touches the lanes that
    /// hold any of it.
    ///
    /// All lanes wait for the drive together, twice: once until the survivors are durable in new
    /// places, and then until the old ones are gone. Neither wait can go. If the old copies went
    /// in the same step, a crash could keep that and lose the new ones.
    pub(crate) fn purge_erased(&self, codec: Option<&LangCodec>) -> io::Result<ColdCompactStats> {
        let _compactor = self.compaction_mu.lock().unwrap();
        // Cleared first: a delete that comes later may miss this purge.
        let (dirty, clean): (Vec<usize>, Vec<usize>) = (0..self.config.num_lanes)
            .partition(|&lane| self.erase_pending[lane].swap(false, Ordering::AcqRel));
        let result = self.purge_lanes(&dirty, &clean, codec);
        if result.is_err() {
            for lane in dirty {
                self.erase_pending[lane].store(true, Ordering::Release);
            }
        }
        result
    }

    fn purge_lanes(
        &self,
        dirty: &[usize],
        clean: &[usize],
        codec: Option<&LangCodec>,
    ) -> io::Result<ColdCompactStats> {
        let mut first_err = None;
        let mut folded = Vec::with_capacity(dirty.len());
        let staged = in_parallel(dirty, |&lane_idx| {
            // A segment left behind by a failed compaction goes first and does not include what
            // was logged since.
            if self.backend.has_sealed_hot_segment(lane_idx as u16)? {
                self.fold_hot_lane(lane_idx, codec)?;
            }
            if !self.rotate_lane_for_compaction(lane_idx, true)? {
                return Ok(Folded::Absorbed(ColdEncoder::default()));
            }
            let mut fold = self.fold_sealed(lane_idx, codec)?;
            if let Folded::New(new) = &mut fold {
                self.backend.stage_cold_segments(lane_idx as u16, &new.commit())?;
                // Not until all other lanes are done too.
                new.images = Vec::new();
            }
            Ok(fold)
        });
        for (&lane_idx, fold) in dirty.iter().zip(staged) {
            match fold {
                Ok(fold) => folded.push((lane_idx, fold)),
                Err(err) => first_err = first_err.or(Some(err)),
            }
        }

        // What other lanes have buffered becomes durable too, as with any compaction.
        let buffered: Vec<usize> = clean
            .iter()
            .copied()
            .filter(|&lane| {
                let durable = self.durability[lane].durable_lsn.load(Ordering::Acquire);
                self.newest_token(lane as u16).lsn > durable
                    || self.io_states[lane].lock().unwrap().parity_dirty
            })
            .collect();
        let new: Vec<u16> = folded
            .iter()
            .filter(|(_, fold)| matches!(fold, Folded::New(_)))
            .map(|&(lane, _)| lane as u16)
            .collect();
        thread::scope(|scope| {
            let others = (!buffered.is_empty()).then(|| {
                scope.spawn(|| {
                    in_parallel(&buffered, |&lane| self.flush_and_sync_lane(lane as u16))
                        .into_iter()
                        .try_for_each(|r| r.map(drop))
                })
            });
            let committed = if new.is_empty() { Ok(()) } else { self.backend.commit_staged(&new) };
            others.map_or(Ok(()), |o| o.join().unwrap()).and(committed)
        })?;

        let mut encoders = Vec::with_capacity(folded.len());
        for (lane_idx, fold) in folded {
            encoders.push((
                lane_idx,
                match fold {
                    Folded::Absorbed(encoder) => {
                        if let Some(committed) = self.backend.read_cold_manifest(lane_idx as u16)? {
                            self.io_states[lane_idx].lock().unwrap().cold =
                                ColdExtentState::from_manifest(lane_idx as u16, &committed);
                        }
                        encoder
                    }
                    Folded::New(new) => {
                        let committed = self.backend.read_cold_manifest(lane_idx as u16)?.unwrap_or_default();
                        self.adopt_segments(lane_idx, new, &committed)
                    }
                },
            ));
        }
        // From here on everything left in the sealed hot segments is in cold storage, durably.
        let done: Vec<u16> = encoders.iter().map(|&(lane, _)| lane as u16).collect();
        self.backend.drop_replaced(&done)?;

        let mut stats = ColdCompactStats::empty();
        for (lane_idx, encoder) in encoders {
            let (count, before, after) = self.install_compressed(lane_idx, encoder);
            stats.compressed_records += count;
            stats.in_lthash.add_assign(&before);
            stats.out_lthash.add_assign(&after);
        }
        first_err.map_or(Ok(stats), Err)
    }
}

/// Runs `f` for each of `items`, several at a time, and returns the results in order.
pub(crate) fn in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    // Leave at least half of the hardware threads to foreground work.
    let threads = thread::available_parallelism().map_or(4, |n| (n.get() / 2).max(1)).min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(at) else { return done };
            done.push((at, f(item)));
        }
    };
    let mut all = thread::scope(|scope| {
        let others: Vec<_> = (1..threads).map(|_| scope.spawn(work)).collect();
        let mut all = work();
        all.extend(others.into_iter().flat_map(|t| t.join().unwrap()));
        all
    });
    all.sort_unstable_by_key(|&(at, _)| at);
    all.into_iter().map(|(_, r)| r).collect()
}

/// What goes into one new segment.
struct SegmentPlan {
    /// By their place among all that are kept.
    records: std::ops::Range<usize>,
    frames: u64,
}

/// How many frames a [`CompactedFrameBuilder`] makes of some records.
#[derive(Default)]
struct PackedSize {
    sealed_frames: u64,
    /// Bytes in the frame that is still filling.
    open: usize,
}

impl PackedSize {
    fn add(&mut self, record_len: usize) {
        let large = record_len > FRAME_MAX_PAYLOAD;
        if self.open > 0 && (large || self.open + record_len > FRAME_MAX_PAYLOAD) {
            self.sealed_frames += 1;
            self.open = 0;
        }
        if large {
            self.sealed_frames += record_len.div_ceil(LARGE_CHUNK_MAX_DATA) as u64;
        } else {
            self.open += record_len;
        }
    }

    fn frames(&self) -> u64 {
        self.sealed_frames + u64::from(self.open > 0)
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

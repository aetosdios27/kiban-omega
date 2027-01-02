//! In-memory cognitive branches. Only winning records cross into the WAL.
//!
//! A branch reads the current main index plus its private delta. The shared
//! snapshot is used for CoW writes, not as a second copy of the search index.
//! Logical IDs stay in the lattice so WAL allocation order cannot affect LtHash.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{self, ErrorKind};
use std::sync::{Mutex, OnceLock, RwLock, RwLockWriteGuard};

use crate::algebra::cow_branch::BASE_BRANCH_ID;
use crate::algebra::{BranchEntry, CowMemoryStore, ShadowClone, diff_clones_iblt};
use crate::cognitive::{
    AgentCognitiveIndex, Bitemporal, CognitiveHit, CognitiveRecord, Extras, HybridWeights,
};
use crate::integrity::LtHash;
use crate::manifold::MemoryId;
use crate::security::{Provenance, ProvenanceDraft, SigningKey, TrustTier, strip_terminal_escapes};
use crate::wal::DurabilityToken;

pub type BranchId = u64;
pub const MAIN_BRANCH_ID: BranchId = BASE_BRANCH_ID;

pub(crate) fn agent_of(id: BranchId) -> u32 {
    (id >> 32) as u32
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BranchKind {
    Main,
    Speculative,
    Tainted { source: String, trust: TrustTier },
}

#[derive(Clone, Debug, PartialEq)]
pub struct BranchRecord {
    pub agent_id: u32,
    pub memory_id: MemoryId,
    pub scope: String,
    pub text: String,
    pub embedding: Vec<f32>,
    pub entities: Vec<String>,
    pub lambda: f64,
    pub s0: f64,
    pub t0: f64,
    pub fact_key: Option<String>,
    pub bitemporal: Bitemporal,
    pub provenance: Option<Provenance>,
}

impl BranchRecord {
    pub(crate) fn from_parts(rec: CognitiveRecord, extras: Extras, text: String) -> Self {
        Self {
            agent_id: rec.agent_id,
            memory_id: rec.memory_id,
            text,
            scope: extras.scope,
            embedding: rec.embedding,
            entities: rec.entities,
            lambda: rec.lambda,
            s0: rec.s0,
            t0: rec.t0,
            fact_key: rec.fact_key,
            bitemporal: rec.bitemporal,
            provenance: extras.provenance,
        }
    }

    /// Length-prefixed UTF-8 text followed by the existing KCG2/KSC1/KPR1 codec.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        let fits = |n| n <= u16::MAX as usize;
        if !fits(self.scope.len())
            || !fits(self.embedding.len())
            || !fits(self.entities.len())
            || self.entities.iter().any(|s| !fits(s.len()))
            || self.fact_key.as_ref().is_some_and(|s| !fits(s.len()))
            || self
                .provenance
                .as_ref()
                .is_some_and(|p| !fits(p.source.len()) || !fits(p.signer_id.len()))
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "branch field exceeds wire limit",
            ));
        }
        let rec = CognitiveRecord {
            agent_id: self.agent_id,
            memory_id: self.memory_id,
            lambda: self.lambda,
            s0: self.s0,
            t0: self.t0,
            fact_key: self.fact_key.clone(),
            entities: self.entities.clone(),
            embedding: self.embedding.clone(),
            bitemporal: self.bitemporal,
        };
        let extras = Extras {
            scope: self.scope.clone(),
            provenance: self.provenance.clone(),
            ..Default::default()
        };
        Ok(Self::pack(&self.text, &rec.encode_with(&extras)))
    }

    fn pack(text: &str, sidecar: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + text.len() + sidecar.len());
        bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
        bytes.extend_from_slice(text.as_bytes());
        bytes.extend_from_slice(sidecar);
        bytes
    }

    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        let invalid = || io::Error::new(ErrorKind::InvalidData, "invalid cognitive branch record");
        let (len, rest) = bytes.split_first_chunk().ok_or_else(invalid)?;
        let len = usize::try_from(u64::from_le_bytes(*len)).map_err(|_| invalid())?;
        let (text, sidecar) = rest.split_at_checked(len).ok_or_else(invalid)?;
        let text = std::str::from_utf8(text).map_err(|_| invalid())?;
        let (rec, extras) = CognitiveRecord::decode_with(sidecar).ok_or_else(invalid)?;
        // The WAL accepts unknown trailers. Reviewed branch data must be canonical.
        if rec.encode_with(&extras) != sidecar {
            return Err(invalid());
        }
        Ok(Self::from_parts(rec, extras, text.to_owned()))
    }

    pub(crate) fn index(&self, idx: &mut AgentCognitiveIndex, id: MemoryId, provenance: Option<Provenance>) {
        let entities: Vec<_> = self.entities.iter().map(String::as_str).collect();
        let trust = provenance
            .as_ref()
            .map_or(TrustTier::VerifiedAgent, |p| p.trust);
        idx.insert_bitemporal_scoped(
            id,
            &self.scope,
            &self.text,
            &self.embedding,
            &entities,
            self.lambda,
            self.s0,
            self.t0,
            self.fact_key.as_deref(),
            self.bitemporal,
            trust,
        );
        if let Some(p) = provenance {
            idx.set_provenance(id, p);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchInfo {
    pub branch_id: BranchId,
    pub agent_id: u32,
    pub name: String,
    pub parent_branch_id: BranchId,
    pub kind: BranchKind,
    pub created_at_stamp: u64,
    pub delta_count: usize,
    pub lthash_bytes: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffKind {
    Added,
    Removed,
    Modified,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchDiffEntry {
    pub key: Vec<u8>,
    pub memory_id: MemoryId,
    pub kind: DiffKind,
    pub text_preview: String,
    pub fact_key: Option<String>,
    pub trust: Option<TrustTier>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchDiff {
    pub source_branch: BranchId,
    pub target_branch: BranchId,
    pub entries: Vec<BranchDiffEntry>,
    pub diff_digest: [u8; 32],
    pub iblt_symbols_used: usize,
}

/// One side of a [`DetailedBranchDiffEntry`].
#[derive(Clone, Debug, PartialEq)]
pub struct BranchDiffSide {
    pub memory_id: MemoryId,
    pub agent_id: u32,
    /// Like the source and the text, without terminal escapes and invisible characters.
    pub scope: String,
    pub bitemporal: Bitemporal,
    pub source: Option<String>,
    pub text_preview: String,
    pub trust: Option<TrustTier>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DetailedBranchDiffEntry {
    pub entry: BranchDiffEntry,
    /// What the target has now. `None` if the branch adds this.
    pub before: Option<BranchDiffSide>,
    /// What the branch has instead. `None` if it removes this.
    pub after: Option<BranchDiffSide>,
}

/// A [`BranchDiff`] with both sides of every entry.
#[derive(Clone, Debug, PartialEq)]
pub struct DetailedBranchDiff {
    pub source_branch: BranchId,
    pub target_branch: BranchId,
    pub entries: Vec<DetailedBranchDiffEntry>,
    /// The same as [`BranchDiff::diff_digest`].
    pub diff_digest: [u8; 32],
    pub iblt_symbols_used: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchMergeOutcome {
    pub branch_id: BranchId,
    pub keys_applied: usize,
    pub keys_superseded: usize,
    pub tombstones_applied: usize,
    /// Durable, self-locating IDs in ascending logical key order.
    pub merged_memory_ids: Vec<MemoryId>,
    pub post_merge_lthash: LtHash,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuarantinedWrite {
    Committed {
        memory_id: MemoryId,
        token: DurabilityToken,
        provenance: Provenance,
    },
    Quarantined {
        branch_id: BranchId,
        memory_id: MemoryId,
        provenance: Provenance,
    },
}

fn missing() -> io::Error {
    io::Error::new(ErrorKind::NotFound, "unknown memory branch")
}
fn denied(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::PermissionDenied, message)
}

pub(crate) fn no_ids_left() -> io::Error {
    io::Error::other("branch IDs exhausted")
}

// Match AgentCognitiveIndex's case-insensitive fact chains. Tag keys so an
// arbitrary fact name can never alias the bytes of a non-versioned memory.
fn record_key(id: MemoryId, fact: Option<&str>) -> Vec<u8> {
    if let Some(fact) = fact.map(str::trim).filter(|s| !s.is_empty()) {
        return [b"f".as_slice(), fact.to_lowercase().as_bytes()].concat();
    }
    [b"m".as_slice(), &id.0.to_be_bytes()].concat()
}

/// The name of a branch. Short ones need no allocation, and those of a batch are not stored at all.
/// Anything else is kept verbatim, including arbitrary UTF-8.
pub(crate) enum BranchName {
    Inline { len: u8, bytes: [u8; 22] },
    Long(Box<str>),
    /// The name in the branch's [`Origin`] followed by its place in the batch.
    Numbered,
}

impl BranchName {
    #[inline]
    pub(crate) fn new(name: &str) -> Self {
        let mut bytes = [0; 22];
        match bytes.get_mut(..name.len()) {
            Some(b) => {
                b.copy_from_slice(name.as_bytes());
                Self::Inline { len: name.len() as u8, bytes }
            }
            None => Self::Long(name.into()),
        }
    }
}

/// Main as some branches found it when they were forked.
struct Origin {
    main: CowMemoryStore,
    /// Digest of the main snapshot, which is also that of every branch nobody has written to.
    digest: OnceLock<[u8; 32]>,
    /// Branches that started here. All of `Origin` is guarded by the agent's lock, so forks need
    /// no atomic reference count.
    live: u32,
    /// For a batch: the name its branches share, and the sequence number of the first.
    batch: Option<(Box<str>, u32)>,
}

/// What a branch needs once somebody writes to it. Quarantines have it from the start.
struct Overlay {
    clone: ShadowClone,
    /// The records in `clone`, for searches. Only made by the first of those.
    index: OnceLock<Box<AgentCognitiveIndex>>,
    tombstones: Option<HashSet<MemoryId>>,
    // An empty BTreeMap needs neither allocation nor a per-thread hash seed.
    local_keys: BTreeMap<MemoryId, Vec<u8>>,
    next_local_id: u64,
    /// Commitment of the newest record written here, which the next one refers to.
    last_commitment: [u8; 32],
    /// Source and trust tier of a quarantine.
    taint: Option<(String, TrustTier)>,
}

impl Overlay {
    fn new(origin: &Origin, id: BranchId, taint: Option<(String, TrustTier)>) -> Box<Self> {
        Box::new(Self {
            clone: origin.main.fork(id),
            index: OnceLock::new(),
            tombstones: None,
            local_keys: BTreeMap::new(),
            next_local_id: 1,
            last_commitment: [0; 32],
            taint,
        })
    }

    fn remove_local(&mut self, key: &[u8]) -> io::Result<()> {
        if let Some(bytes) = self.clone.delta().get(key).and_then(|e| e.value.as_deref()) {
            let id = BranchRecord::decode(bytes)?.memory_id;
            if let Some(index) = self.index.get_mut() {
                index.delete(id);
            }
            self.local_keys.remove(&id);
        }
        Ok(())
    }

    fn index(&self) -> io::Result<&AgentCognitiveIndex> {
        if let Some(index) = self.index.get() {
            return Ok(index);
        }
        let mut made = Box::<AgentCognitiveIndex>::default();
        // By ID, which is the order they were written in.
        for (&id, key) in &self.local_keys {
            let bytes = self.clone.delta().get(key).and_then(|e| e.value.as_deref());
            let mut record = BranchRecord::decode(bytes.ok_or_else(missing)?)?;
            let provenance = record.provenance.take();
            record.index(&mut made, id, provenance);
        }
        Ok(self.index.get_or_init(|| made))
    }
}

/// A live branch. Until somebody writes to it, this is all there is.
struct Slot {
    created_at_stamp: u64,
    name: BranchName,
    overlay: Option<Box<Overlay>>,
    origin: u32,
}
const _: () = assert!(size_of::<Option<Slot>>() == 48);

const PAGE: u32 = 256;

#[derive(Default)]
struct Page {
    slots: Vec<Option<Slot>>,
    live: u32,
}

/// The live branches of an agent. The lower half of a branch ID is a sequence number that is
/// never given out twice, and which says where the branch is: no hashing, and an old ID can only
/// find an empty slot or a page that is gone, never a newer branch.
///
/// A page stays until all of its branches are gone, so one branch can hold on to 12 KiB.
#[derive(Default)]
struct Forks {
    /// The newest sequence number. 0 belongs to main.
    last: u32,
    /// The page `last` is on.
    tail: Page,
    /// Earlier pages with live branches.
    full: BTreeMap<u32, Page>,
    /// The sequence numbers of quarantines, in order.
    tainted: BTreeSet<u32>,
    origins: Vec<Option<Origin>>,
    free_origins: Vec<u32>,
    /// The origin that matches main as it is now, if there is one.
    current: Option<u32>,
}

impl Forks {
    #[inline]
    fn get(&self, id: BranchId) -> io::Result<&Slot> {
        let seq = id as u32;
        let page = if seq / PAGE == self.last / PAGE {
            Some(&self.tail)
        } else {
            self.full.get(&(seq / PAGE))
        };
        page.and_then(|p| p.slots.get((seq % PAGE) as usize)?.as_ref()).ok_or_else(missing)
    }

    #[inline]
    fn get_mut(&mut self, id: BranchId) -> io::Result<&mut Slot> {
        let seq = id as u32;
        let page = if seq / PAGE == self.last / PAGE {
            Some(&mut self.tail)
        } else {
            self.full.get_mut(&(seq / PAGE))
        };
        page.and_then(|p| p.slots.get_mut((seq % PAGE) as usize)?.as_mut()).ok_or_else(missing)
    }

    /// The overlay to write to.
    fn overlay(&mut self, id: BranchId) -> io::Result<&mut Overlay> {
        let origin = self.get(id)?.origin as usize;
        // `get_mut` would keep all of `self` borrowed.
        if self.get(id)?.overlay.is_none() {
            let made = Overlay::new(self.origins[origin].as_ref().expect("live origin"), id, None);
            self.get_mut(id)?.overlay = Some(made);
        }
        Ok(self.get_mut(id)?.overlay.as_mut().expect("made above"))
    }

    fn origin(&self, slot: &Slot) -> &Origin {
        self.origins[slot.origin as usize].as_ref().expect("live origin")
    }

    fn add_origin(&mut self, origin: Origin) -> u32 {
        if let Some(at) = self.free_origins.pop() {
            self.origins[at as usize] = Some(origin);
            return at;
        }
        self.origins.push(Some(origin));
        (self.origins.len() - 1) as u32
    }

    /// Lets go of an origin that nobody can start from or refer to any more.
    #[inline]
    fn drop_origin_if_unused(&mut self, at: u32) -> Option<Origin> {
        let origin = &mut self.origins[at as usize];
        if origin.as_ref().is_some_and(|o| o.live > 0) || self.current == Some(at) {
            return None;
        }
        self.free_origins.push(at);
        origin.take()
    }

    /// The caller has checked that there are numbers left and counts the branch in its origin.
    #[inline]
    fn push(&mut self, slot: Slot) -> u32 {
        let seq = self.last + 1;
        if seq.is_multiple_of(PAGE) {
            self.turn_page();
        }
        self.last = seq;
        if seq == 1 {
            self.tail.slots.push(None);
        }
        debug_assert_eq!(self.tail.slots.len(), (seq % PAGE) as usize);
        self.tail.slots.push(Some(slot));
        self.tail.live += 1;
        seq
    }

    #[cold]
    fn turn_page(&mut self) {
        let new = Page { slots: Vec::with_capacity(PAGE as usize), live: 0 };
        let old = std::mem::replace(&mut self.tail, new);
        if old.live > 0 {
            self.full.insert(self.last / PAGE, old);
        }
    }

    fn remove(&mut self, id: BranchId) -> io::Result<Discarded> {
        let (seq, at) = (id as u32, (id as u32 % PAGE) as usize);
        let slot = if seq / PAGE == self.last / PAGE {
            let slot = self.tail.slots.get_mut(at).and_then(Option::take).ok_or_else(missing)?;
            self.tail.live -= 1;
            slot
        } else {
            let page = self.full.get_mut(&(seq / PAGE)).ok_or_else(missing)?;
            let slot = page.slots.get_mut(at).and_then(Option::take).ok_or_else(missing)?;
            page.live -= 1;
            if page.live == 0 {
                self.full.remove(&(seq / PAGE));
            }
            slot
        };
        if slot.overlay.as_ref().is_some_and(|o| o.taint.is_some()) {
            self.tainted.remove(&seq);
        }
        self.origins[slot.origin as usize].as_mut().expect("live origin").live -= 1;
        let origin = self.drop_origin_if_unused(slot.origin);
        Ok(Discarded { overlay: slot.overlay, _name: slot.name, origin })
    }

    /// Sequence numbers and slots, oldest first.
    fn iter(&self) -> impl Iterator<Item = (u32, &Slot)> {
        let pages = self.full.iter().map(|(&no, page)| (no, page));
        pages.chain([(self.last / PAGE, &self.tail)]).flat_map(|(no, page)| {
            let base = no * PAGE;
            page.slots
                .iter()
                .enumerate()
                .filter_map(move |(i, slot)| Some((base + i as u32, slot.as_ref()?)))
        })
    }
}

/// What is left of a branch. Dropping it can take a while, so do that without the agent's lock.
pub(crate) struct Discarded {
    overlay: Option<Box<Overlay>>,
    _name: BranchName,
    origin: Option<Origin>,
}

/// An agent and those whose hashes start with other bits. Agents are only ever added, so finding
/// one needs neither a lock nor a reference count.
struct AgentNode {
    agent: u32,
    state: RwLock<AgentBranches>,
    next: [OnceLock<Box<AgentNode>>; 4],
}

/// The write lock, for a few nanoseconds of work. Many threads that fork at once would spend most
/// of the time putting each other to sleep and waking up again, so this tries for a while first,
/// some 30 µs at most.
#[inline]
fn write_soon(state: &RwLock<AgentBranches>) -> RwLockWriteGuard<'_, AgentBranches> {
    match state.try_write() {
        Ok(branches) => branches,
        Err(_) => write_contended(state),
    }
}

#[cold]
fn write_contended(state: &RwLock<AgentBranches>) -> RwLockWriteGuard<'_, AgentBranches> {
    for round in 0..24 {
        for _ in 0..1 << round.min(6) {
            std::hint::spin_loop();
        }
        if let Ok(branches) = state.try_write() {
            return branches;
        }
    }
    state.write().unwrap()
}

/// A record in the log that belongs to the bookkeeping of a merge, and the lane it is in.
pub(crate) type Marker = (u16, Vec<u8>);

/// Each agent serializes mutations, including approval verification and publication, under one lock.
#[derive(Default)]
pub struct BranchManager {
    agents: OnceLock<Box<AgentNode>>,
    /// Markers of finished merges which nobody needs any more, in the order to erase them in.
    settled: Mutex<Vec<Marker>>,
}

impl BranchManager {
    /// Different agents differ somewhere in these bits.
    #[inline]
    fn path(agent: u32) -> u64 {
        let h = u64::from(agent).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^ (h >> 32)
    }

    #[inline]
    fn find(&self, agent: u32) -> Option<&RwLock<AgentBranches>> {
        let (mut place, mut path) = (&self.agents, Self::path(agent));
        loop {
            let node = place.get()?;
            if node.agent == agent {
                return Some(&node.state);
            }
            place = &node.next[(path & 3) as usize];
            path >>= 2;
        }
    }

    #[inline]
    pub(crate) fn agent(&self, agent: u32) -> &RwLock<AgentBranches> {
        self.find(agent).unwrap_or_else(|| self.add(agent))
    }

    #[cold]
    fn add(&self, agent: u32) -> &RwLock<AgentBranches> {
        let (mut place, mut path) = (&self.agents, Self::path(agent));
        loop {
            // Loses to another thread at times, and then looks further down.
            let node = place.get_or_init(|| {
                Box::new(AgentNode { agent, state: RwLock::default(), next: Default::default() })
            });
            if node.agent == agent {
                return &node.state;
            }
            place = &node.next[(path & 3) as usize];
            path >>= 2;
        }
    }

    pub(crate) fn locate(&self, id: BranchId) -> io::Result<&RwLock<AgentBranches>> {
        if id == MAIN_BRANCH_ID {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "operation requires a non-main branch",
            ));
        }
        self.find(agent_of(id)).ok_or_else(missing)
    }

    #[inline]
    pub(crate) fn fork(
        &self,
        agent: u32,
        name: &str,
        taint: Option<(String, TrustTier)>,
    ) -> Option<BranchId> {
        let name = BranchName::new(name);
        write_soon(self.agent(agent)).fork(agent, name, taint)
    }

    /// Adds markers for [`Self::take_settled`].
    pub(crate) fn settle(&self, markers: Vec<Marker>) {
        self.settled.lock().unwrap().extend(markers);
    }

    /// How many markers are waiting.
    pub(crate) fn settled(&self) -> usize {
        self.settled.lock().unwrap().len()
    }

    pub(crate) fn take_settled(&self) -> Vec<Marker> {
        std::mem::take(&mut self.settled.lock().unwrap())
    }
}

// Main's bitemporal index can reveal a previous version after a delete.
// Keep those versions outside the lattice, whose fact keys represent heads.
struct OlderVersion {
    id: MemoryId,
    time: Bitemporal,
    bytes: Vec<u8>,
}

fn version_order(a: Bitemporal, b: Bitemporal) -> std::cmp::Ordering {
    a.valid_from
        .total_cmp(&b.valid_from)
        .then_with(|| a.tx_time.total_cmp(&b.tx_time))
}

#[derive(Default)]
pub(crate) struct AgentBranches {
    main: CowMemoryStore,
    // The lattice holds logical IDs. The WAL can only allocate physical IDs
    // when the branch wins, so keep that translation outside the hashed value.
    physical: HashMap<Vec<u8>, MemoryId>,
    keys: HashMap<MemoryId, Vec<u8>>,
    history: HashMap<Vec<u8>, Vec<OlderVersion>>,
    forks: Forks,
    clock: u64,
}

impl AgentBranches {
    /// Main, to change it. The next fork needs a new origin, and without branches from the
    /// present one nothing has to be copied.
    fn main_mut(&mut self) -> &mut CowMemoryStore {
        if let Some(at) = self.forks.current.take() {
            self.forks.drop_origin_if_unused(at);
        }
        &mut self.main
    }

    pub(crate) fn mirror(&mut self, rec: &CognitiveRecord, text: &str, sidecar: &[u8]) {
        self.clock += 1;
        let key = record_key(rec.memory_id, rec.fact_key.as_deref());
        self.keys.insert(rec.memory_id, key.clone());
        let bytes = BranchRecord::pack(text, sidecar);
        if let Some(&id) = self.physical.get(&key) {
            let current = self.main.get(&key).expect("live main head");
            let time = BranchRecord::decode(current)
                .expect("validated main record")
                .bitemporal;
            let history = self.history.entry(key.clone()).or_default();
            if version_order(time, rec.bitemporal).is_gt() {
                let at = history.partition_point(|older| !version_order(older.time, rec.bitemporal).is_gt());
                history.insert(
                    at,
                    OlderVersion {
                        id: rec.memory_id,
                        time: rec.bitemporal,
                        bytes,
                    },
                );
                return;
            }
            history.push(OlderVersion {
                id,
                time,
                bytes: current.to_vec(),
            });
        }
        self.physical.insert(key.clone(), rec.memory_id);
        let stamp = self.clock;
        self.main_mut().put(key, bytes, stamp);
    }

    pub(crate) fn forget(&mut self, id: MemoryId) {
        let Some(key) = self.keys.remove(&id) else { return };
        if self.physical.get(&key) != Some(&id) {
            if let Some(history) = self.history.get_mut(&key) {
                history.retain(|v| v.id != id);
            }
            return;
        }
        self.clock += 1;
        let stamp = self.clock;
        if let Some(previous) = self.history.get_mut(&key).and_then(Vec::pop) {
            self.physical.insert(key.clone(), previous.id);
            self.main_mut().put(key, previous.bytes, stamp);
        } else {
            self.physical.remove(&key);
            self.main_mut().delete(key, stamp);
        }
    }

    pub(crate) fn set_embedding(&mut self, id: MemoryId, embedding: &[f32]) -> io::Result<()> {
        let Some(key) = self.keys.get(&id) else {
            return Ok(());
        };
        let update = |bytes: &[u8]| {
            let mut record = BranchRecord::decode(bytes)?;
            record.embedding = embedding.to_vec();
            record.encode()
        };
        if self.physical.get(key) == Some(&id) {
            if let Some(bytes) = self.main.get(key) {
                let (key, bytes) = (key.clone(), update(bytes)?);
                self.clock += 1;
                let stamp = self.clock;
                self.main_mut().put(key, bytes, stamp);
            }
        } else if let Some(version) = self
            .history
            .get_mut(key)
            .and_then(|vs| vs.iter_mut().find(|v| v.id == id))
        {
            version.bytes = update(&version.bytes)?;
        }
        Ok(())
    }

    /// The origin for forks of main as it is now.
    #[inline]
    fn current_origin(&mut self) -> u32 {
        if let Some(at) = self.forks.current {
            return at;
        }
        let at = self.forks.add_origin(Origin {
            main: self.main.clone(),
            digest: OnceLock::new(),
            live: 0,
            batch: None,
        });
        self.forks.current = Some(at);
        at
    }

    /// `None` once the agent has used up its branch IDs.
    #[inline]
    pub(crate) fn fork(
        &mut self,
        agent_id: u32,
        name: BranchName,
        taint: Option<(String, TrustTier)>,
    ) -> Option<BranchId> {
        let seq = self.forks.last.checked_add(1)?;
        let branch_id = (u64::from(agent_id) << 32) | u64::from(seq);
        let at = self.current_origin();
        let origin = self.forks.origins[at as usize].as_mut().expect("current origin");
        origin.live += 1;
        let overlay = taint.map(|taint| Overlay::new(origin, branch_id, Some(taint)));
        if overlay.is_some() {
            self.forks.tainted.insert(seq);
        }
        self.clock += 1;
        self.forks.push(Slot { created_at_stamp: self.clock, name, overlay, origin: at });
        Some(branch_id)
    }

    /// Forks `count` branches off the same snapshot of main, and returns the first ID. The others
    /// follow it. `None`, and no branch at all, if there are not enough IDs left.
    pub(crate) fn fork_many(&mut self, agent_id: u32, name: Box<str>, count: u32) -> Option<BranchId> {
        let first = self.forks.last.checked_add(1)?;
        self.forks.last.checked_add(count)?;
        let origin = self.forks.add_origin(Origin {
            main: self.main.clone(),
            digest: OnceLock::new(),
            live: count,
            batch: Some((name, first)),
        });
        for _ in 0..count {
            self.clock += 1;
            self.forks.push(Slot {
                created_at_stamp: self.clock,
                name: BranchName::Numbered,
                overlay: None,
                origin,
            });
        }
        Some((u64::from(agent_id) << 32) | u64::from(first))
    }

    /// The overlay of a branch, if somebody has written to it.
    fn overlay(&self, id: BranchId) -> io::Result<Option<&Overlay>> {
        Ok(self.forks.get(id)?.overlay.as_deref())
    }

    pub(crate) fn list(&self, agent_id: u32) -> Vec<BranchInfo> {
        let digest = |hash: &LtHash| {
            let mut bytes = [0; 2048];
            for (pair, lane) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(hash.lanes) {
                pair.copy_from_slice(&lane.to_le_bytes());
            }
            *blake3::hash(&bytes).as_bytes()
        };
        let info = |(seq, slot): (u32, &Slot)| {
            let origin = self.forks.origin(slot);
            let delta = slot.overlay.as_ref().map(|o| &o.clone).filter(|c| c.delta_len() > 0);
            BranchInfo {
                branch_id: (u64::from(agent_id) << 32) | u64::from(seq),
                agent_id,
                name: match (&slot.name, &origin.batch) {
                    (BranchName::Inline { len, bytes }, _) => {
                        std::str::from_utf8(&bytes[..usize::from(*len)]).expect("copied from a str").to_owned()
                    }
                    (BranchName::Long(name), _) => name.to_string(),
                    (BranchName::Numbered, Some((name, first))) => format!("{name}{}", seq - first),
                    (BranchName::Numbered, None) => unreachable!("only batches number their branches"),
                },
                parent_branch_id: MAIN_BRANCH_ID,
                kind: match slot.overlay.as_ref().and_then(|o| o.taint.clone()) {
                    Some((source, trust)) => BranchKind::Tainted { source, trust },
                    None => BranchKind::Speculative,
                },
                created_at_stamp: slot.created_at_stamp,
                delta_count: delta.map_or(0, ShadowClone::delta_len),
                lthash_bytes: match delta {
                    Some(clone) => digest(&origin.main.lthash().add(clone.delta_lthash())),
                    None => *origin.digest.get_or_init(|| digest(origin.main.lthash())),
                },
            }
        };
        self.forks.iter().map(info).collect()
    }

    pub(crate) fn discard(&mut self, id: BranchId) -> io::Result<Discarded> {
        self.forks.remove(id)
    }

    pub(crate) fn quarantine(&mut self, agent: u32, draft: &ProvenanceDraft) -> io::Result<BranchId> {
        if draft.branch_id != MAIN_BRANCH_ID {
            if agent_of(draft.branch_id) != agent {
                return Err(missing());
            }
            if self.overlay(draft.branch_id)?.is_none_or(|o| o.taint.is_none()) {
                return Err(denied("quarantine requires a tainted branch"));
            }
            return Ok(draft.branch_id);
        }
        for &seq in &self.forks.tainted {
            let id = (u64::from(agent) << 32) | u64::from(seq);
            let taint = self.overlay(id)?.and_then(|o| o.taint.as_ref());
            if taint.is_some_and(|(source, trust)| *source == draft.source && *trust == draft.trust) {
                return Ok(id);
            }
        }
        let taint = Some((draft.source.clone(), draft.trust));
        self.fork(agent, BranchName::new("quarantine"), taint).ok_or_else(no_ids_left)
    }

    pub(crate) fn put(
        &mut self,
        id: BranchId,
        mut record: BranchRecord,
        mut draft: ProvenanceDraft,
        signer: Option<&SigningKey>,
    ) -> io::Result<(MemoryId, Provenance)> {
        let taint = self.overlay(id)?.and_then(|o| o.taint.as_ref());
        match taint {
            Some((_, trust)) => draft.trust = draft.trust.min(*trust),
            None if draft.trust.is_tainted() => return Err(denied("tainted writes require a tainted branch")),
            None => {}
        }
        let branch = self.forks.overlay(id)?;
        draft.branch_id = id;
        if draft.parent_hash == [0; 32] {
            draft.parent_hash = branch.last_commitment;
        }
        // 0xff is outside MemoryId::encode_len_class's range. The other
        // 120 bits are the branch ID and a 56-bit monotone local sequence.
        let n = u128::from(branch.next_local_id);
        if n >= 1 << 56 {
            return Err(io::Error::other("branch local IDs exhausted"));
        }
        let local = MemoryId((u128::from(id) << 64) | ((n >> 32) << 40) | (255 << 32) | (n & 0xffff_ffff));
        record.memory_id = local;
        let prov = Provenance::seal(draft, record.agent_id, local, record.text.as_bytes(), signer);
        record.provenance = Some(prov.clone());
        let bytes = record.encode()?;
        let key = record_key(local, record.fact_key.as_deref());
        branch.remove_local(&key)?;
        branch.next_local_id += 1;
        self.clock += 1;
        branch.clone.put(key.clone(), bytes, self.clock);
        branch.local_keys.insert(local, key);
        branch.last_commitment = prov.commitment;
        if let Some(index) = branch.index.get_mut() {
            record.index(index, local, Some(prov.clone()));
        }
        Ok((local, prov))
    }

    pub(crate) fn delete(&mut self, id: BranchId, memory: MemoryId) -> io::Result<()> {
        let branch = self.overlay(id)?;
        let key = branch
            .and_then(|b| b.local_keys.get(&memory))
            .or_else(|| {
                self.keys.get(&memory).filter(|k| {
                    self.physical.get(*k) == Some(&memory)
                        && !branch.is_some_and(|b| b.clone.delta().contains_key(*k))
                })
            })
            .cloned()
            .ok_or_else(|| io::Error::new(ErrorKind::NotFound, "memory not visible on branch"))?;
        let branch = self.forks.overlay(id)?;
        branch.remove_local(&key)?;
        branch
            .tombstones
            .get_or_insert_with(HashSet::new)
            .insert(memory);
        self.clock += 1;
        branch.clone.delete(key, self.clock);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search(
        &self,
        id: BranchId,
        main: Option<&AgentCognitiveIndex>,
        text: &str,
        embedding: &[f32],
        now: f64,
        k: usize,
        weights: HybridWeights,
    ) -> io::Result<Vec<CognitiveHit>> {
        let b = self.overlay(id)?;
        let mut hits = match b {
            Some(b) if !b.local_keys.is_empty() => {
                b.index()?.search(text, embedding, now, k.min(b.local_keys.len()), weights)
            }
            _ => Vec::new(),
        };
        if let Some(index) = main {
            let delta_len = b.map_or(0, |b| b.clone.delta_len());
            let mut count = k.saturating_add(delta_len).min(self.keys.len());
            loop {
                let mut base = index.search(text, embedding, now, count, weights);
                let exhausted = base.len() < count || count == self.keys.len();
                base.retain(|hit| {
                    !hit.superseded
                        && !b
                            .and_then(|b| b.tombstones.as_ref())
                            .is_some_and(|ids| ids.contains(&hit.memory_id))
                        && self
                            .keys
                            .get(&hit.memory_id)
                            .is_some_and(|key| !b.is_some_and(|b| b.clone.delta().contains_key(key)))
                });
                if exhausted || base.len() >= k {
                    hits.extend(base);
                    break;
                }
                count = count.saturating_mul(2).min(self.keys.len());
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.memory_id.cmp(&b.memory_id)));
        hits.truncate(k);
        Ok(hits)
    }

    pub(crate) fn diff(&self, left: BranchId, right: BranchId) -> io::Result<BranchDiff> {
        self.diff_with(left, right, |_, _| Ok(()))
    }

    pub(crate) fn diff_detailed(&self, left: BranchId, right: BranchId) -> io::Result<DetailedBranchDiff> {
        let mut sides = Vec::new();
        let diff = self.diff_with(left, right, |before, after| {
            sides.push((before.map(BranchRecord::decode).transpose()?, after.map(BranchRecord::decode).transpose()?));
            Ok(())
        })?;
        let mut entries = Vec::with_capacity(sides.len());
        for (entry, (before, after)) in diff.entries.into_iter().zip(sides) {
            let side = |rec: BranchRecord| -> io::Result<BranchDiffSide> {
                Ok(BranchDiffSide {
                    memory_id: self.shown_id(left, right, &entry.key, rec.memory_id)?,
                    agent_id: rec.agent_id,
                    scope: strip_terminal_escapes(&rec.scope),
                    bitemporal: rec.bitemporal,
                    source: rec.provenance.as_ref().map(|p| strip_terminal_escapes(&p.source)),
                    text_preview: strip_terminal_escapes(&rec.text),
                    trust: rec.provenance.map(|p| p.trust),
                })
            };
            let (before, after) = (before.map(side).transpose()?, after.map(side).transpose()?);
            entries.push(DetailedBranchDiffEntry { entry, before, after });
        }
        Ok(DetailedBranchDiff {
            source_branch: diff.source_branch,
            target_branch: diff.target_branch,
            entries,
            diff_digest: diff.diff_digest,
            iblt_symbols_used: diff.iblt_symbols_used,
        })
    }

    /// The ID to show for the memory `id`. After a merge, main has the branch's record, and that
    /// has the ID the memory had there. The one it has in the log is what others can use.
    fn shown_id(&self, left: BranchId, right: BranchId, key: &[u8], id: MemoryId) -> io::Result<MemoryId> {
        let is_local = |branch| -> io::Result<bool> {
            Ok(branch != MAIN_BRANCH_ID
                && self.overlay(branch)?.is_some_and(|o| o.local_keys.contains_key(&id)))
        };
        if id.len_class() == 255 && !is_local(left)? && !is_local(right)? {
            return Ok(self.physical.get(key).copied().unwrap_or(id));
        }
        Ok(id)
    }

    /// `look` gets the encoded records of both sides of each entry, first the target's and then
    /// the source's.
    fn diff_with(
        &self,
        left: BranchId,
        right: BranchId,
        mut look: impl FnMut(Option<&[u8]>, Option<&[u8]>) -> io::Result<()>,
    ) -> io::Result<BranchDiff> {
        // An unwritten branch has the same differences as one with an empty overlay.
        let open = |id| -> io::Result<_> {
            let slot = self.forks.get(id)?;
            Ok(match &slot.overlay {
                Some(overlay) => Cow::Borrowed(&overlay.clone),
                None => Cow::Owned(self.forks.origin(slot).main.fork(id)),
            })
        };
        let a: Cow<ShadowClone> = open(left)?;
        let b = (right != MAIN_BRANCH_ID).then(|| open(right)).transpose()?;
        let (a, b) = (&*a, b.as_deref());
        let (keys, symbols) = if let Some(b) = b {
            // Different fork times can mean different snapshots. Compare only
            // the overlays, as both branches search against today's main.
            let empty = CowMemoryStore::new();
            let delta = |branch: &ShadowClone| {
                let mut clone = empty.fork(branch.branch_id());
                for (key, entry) in branch.delta() {
                    match &entry.value {
                        Some(value) => clone.put(key.clone(), value.clone(), entry.stamp),
                        None => clone.delete(key.clone(), entry.stamp),
                    }
                }
                clone
            };
            let result = if a.shares_base_with(b) {
                diff_clones_iblt(a, b)
            } else {
                diff_clones_iblt(&delta(a), &delta(b))
            };
            // Distinct branches tag every entry with different IDs. The
            // decoded sets must therefore account for every delta on each
            // side, even when both wrote the same key. Fall back to exact
            // keys on a fingerprint collision or a bounded peel failure.
            match result {
                Ok(diff)
                    if left == right
                        || (diff.only_in_a.len() + diff.conflicting_keys.len() == a.delta_len()
                            && diff.only_in_b.len() + diff.conflicting_keys.len() == b.delta_len()) =>
                {
                    (diff.all_differing_keys(), diff.symbols_used)
                }
                _ => {
                    let exact: BTreeSet<_> =
                        a.delta().keys().chain(b.delta().keys()).cloned().collect();
                    (exact.into_iter().collect(), 0)
                }
            }
        } else {
            (a.delta().keys().cloned().collect(), 0)
        };
        let mut hash = blake3::Hasher::new();
        hash.update(b"kiban:cognitive-diff:v1\0");
        hash.update(&left.to_le_bytes());
        hash.update(&right.to_le_bytes());
        let mut entries = Vec::new();
        for key in keys {
            let base = self.main.get_entry(&key);
            let source = a.delta().get(&key).or(base);
            let target = b.and_then(|b| b.delta().get(&key)).or(base);
            fn value(entry: Option<&BranchEntry>) -> Option<&[u8]> {
                entry.and_then(|e| e.value.as_deref())
            }
            let (kind, bytes) = match (value(source), value(target)) {
                (Some(x), Some(y)) if x != y => (DiffKind::Modified, x),
                (Some(x), None) => (DiffKind::Added, x),
                (None, Some(y)) => (DiffKind::Removed, y),
                _ => continue,
            };
            // Bind both full encodings, their order and LWW versions. A
            // preview alone omits embeddings, provenance and hidden controls.
            hash.update(&(key.len() as u64).to_le_bytes());
            hash.update(&key);
            for entry in [source, target] {
                hash.update(&entry.map_or(0, |e| e.stamp).to_le_bytes());
                hash.update(&entry.map_or(0, |e| e.branch_id).to_le_bytes());
                let data = value(entry).unwrap_or_default();
                hash.update(&(data.len() as u64).to_le_bytes());
                hash.update(data);
            }
            let rec = BranchRecord::decode(bytes)?;
            let memory_id = self.shown_id(left, right, &key, rec.memory_id)?;
            look(value(target), value(source))?;
            entries.push(BranchDiffEntry {
                key,
                memory_id,
                kind,
                text_preview: strip_terminal_escapes(&rec.text),
                fact_key: rec.fact_key,
                trust: rec.provenance.map(|p| p.trust),
            });
        }
        Ok(BranchDiff {
            source_branch: left,
            target_branch: right,
            entries,
            diff_digest: *hash.finalize().as_bytes(),
            iblt_symbols_used: symbols,
        })
    }

    /// Validate the whole branch before attempting any WAL changes, then `publish` its winning
    /// changes one by one and `commit` them. The caller holds the agent write lock all the while.
    ///
    /// Nothing here changes until `commit` has succeeded. After an error the branch is as it was,
    /// and the caller has to take back what it has published.
    pub(crate) fn merge(
        &mut self,
        id: BranchId,
        promotion: Option<([u8; 32], TrustTier, &str)>,
        signer: Option<&SigningKey>,
        validate: impl Fn(&BranchRecord, &ProvenanceDraft) -> io::Result<()>,
        mut publish: impl FnMut(
            Option<(&BranchRecord, ProvenanceDraft)>,
            Option<MemoryId>,
        ) -> io::Result<Option<MemoryId>>,
        commit: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<BranchMergeOutcome> {
        static UNWRITTEN: BTreeMap<Vec<u8>, BranchEntry> = BTreeMap::new();
        let overlay = self.overlay(id)?;
        let delta = overlay.map_or(&UNWRITTEN, |o| o.clone.delta());
        let taint = overlay.and_then(|o| o.taint.as_ref());
        match (taint, promotion) {
            (Some(_), None) => {
                return Err(denied(
                    "tainted branch cannot merge into main without explicit promotion",
                ));
            }
            (Some(_), Some((digest, trust, approver))) => {
                if trust.is_tainted() || approver.trim().is_empty() {
                    return Err(denied("promotion requires a trusted tier and named approver"));
                }
                if self.diff(id, MAIN_BRANCH_ID)?.diff_digest != digest {
                    return Err(denied("reviewed branch diff no longer matches"));
                }
            }
            (_, Some(_)) => return Err(denied("only tainted branches can be promoted")),
            (_, None) => {}
        }

        let mut changes = Vec::new();
        for (key, entry) in delta {
            if self.main.get_entry(key).is_some_and(|old| old >= entry) {
                continue;
            }
            let old = self.physical.get(key).copied();
            if promotion.is_some() && old.is_none() && entry.is_tombstone() {
                continue;
            }
            let write = if let Some(bytes) = &entry.value {
                let mut record = BranchRecord::decode(bytes)?;
                let p = record
                    .provenance
                    .as_ref()
                    .ok_or_else(|| denied("missing branch provenance"))?;
                if p.branch_id != id
                    || record.agent_id != agent_of(id)
                    || !p.verify(record.agent_id, record.memory_id, record.text.as_bytes(), signer)
                {
                    return Err(denied("invalid branch provenance"));
                }
                let draft = if let Some((_, trust, approver)) = promotion {
                    ProvenanceDraft {
                        trust,
                        branch_id: MAIN_BRANCH_ID,
                        parent_hash: p.commitment,
                        source: format!("promoted by {approver}: {}", p.source),
                        source_hash: p.source_hash,
                    }
                } else {
                    if p.trust.is_tainted() {
                        return Err(denied("tainted record requires promotion"));
                    }
                    ProvenanceDraft {
                        trust: p.trust,
                        branch_id: id,
                        source: p.source.clone(),
                        source_hash: p.source_hash,
                        parent_hash: p.parent_hash,
                    }
                };
                validate(&record, &draft)?;
                if promotion.is_some() {
                    record.provenance = Some(Provenance::seal(
                        draft.clone(),
                        record.agent_id,
                        record.memory_id,
                        record.text.as_bytes(),
                        signer,
                    ));
                }
                Some((record, draft))
            } else {
                None
            };
            changes.push((key, old, write));
        }

        struct Change {
            key: Vec<u8>,
            stamp: u64,
            /// What a promotion sealed anew. Otherwise main gets the branch's own bytes.
            resealed: Option<Vec<u8>>,
            /// The current head, if it stays as an older version.
            retain: Option<OlderVersion>,
            /// The current head, if it goes away.
            previous: Option<MemoryId>,
            new: Option<MemoryId>,
        }
        let mut published = Vec::with_capacity(changes.len());
        for (key, old, write) in changes {
            // Retain prior main versions for time travel. Parallel branch
            // contenders, in contrast, must leave only the lattice winner.
            let retain = if let (Some(old), Some((rec, _)), Some(head)) =
                (old, &write, self.main.get_entry(key))
                && head.branch_id == BASE_BRANCH_ID
                && let Some(bytes) = &head.value
            {
                let time = BranchRecord::decode(bytes)?.bitemporal;
                (!version_order(time, rec.bitemporal).is_gt()).then(|| OlderVersion {
                    id: old,
                    time,
                    bytes: bytes.clone(),
                })
            } else {
                None
            };
            let resealed = match &write {
                Some((rec, _)) if promotion.is_some() => Some(rec.encode()?),
                _ => None,
            };
            let previous = old.filter(|_| retain.is_none());
            let new = publish(write.as_ref().map(|(rec, draft)| (rec, draft.clone())), previous)?;
            let (key, stamp) = (key.clone(), delta[key].stamp);
            published.push(Change { key, stamp, resealed, retain, previous, new });
        }
        commit()?;

        // The changes are in the log. From here on nothing may fail.
        let count = delta.len();
        let gone = self.forks.remove(id)?;
        let mut winning = match gone.overlay {
            Some(overlay) if promotion.is_none() => overlay.clone,
            _ => self.main.fork(id),
        };
        let mut merged_memory_ids = Vec::with_capacity(published.len());
        let mut restored = Vec::new();
        for Change { key, stamp, resealed, retain, previous, new } in published {
            if promotion.is_some() {
                match resealed {
                    Some(bytes) => winning.put(key.clone(), bytes, stamp),
                    None => winning.delete(key.clone(), stamp),
                }
            }
            if let Some(version) = retain {
                self.history.entry(key.clone()).or_default().push(version);
            }
            if let Some(old) = previous {
                self.physical.remove(&key);
                self.keys.remove(&old);
            }
            if let Some(new) = new {
                self.physical.insert(key.clone(), new);
                self.keys.insert(new, key);
                merged_memory_ids.push(new);
            } else if let Some(older) = self.history.get_mut(&key).and_then(Vec::pop) {
                self.physical.insert(key.clone(), older.id);
                restored.push((key, older.bytes, stamp));
            }
        }
        // Without these, main is copied less.
        drop(gone.origin);
        let (keys_applied, tombstones_applied) = if winning.delta_len() == 0 {
            (0, 0)
        } else {
            let receipt = self.main_mut().merge_clone(winning);
            (receipt.keys_applied, receipt.tombstones_applied)
        };
        self.restore_heads(id, restored);
        Ok(BranchMergeOutcome {
            branch_id: id,
            keys_applied,
            keys_superseded: count - keys_applied,
            tombstones_applied,
            merged_memory_ids,
            post_merge_lthash: self.main.lthash().clone(),
        })
    }

    fn restore_heads(&mut self, id: BranchId, restored: Vec<(Vec<u8>, Vec<u8>, u64)>) {
        if !restored.is_empty() {
            // The tombstone removed the head, exposing the previous version.
            // Keep the same stamp so a concurrent newer branch still wins.
            let mut heads = self.main.fork(id);
            for (key, bytes, stamp) in restored {
                heads.put(key, bytes, stamp);
            }
            self.main_mut().merge_clone(heads);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fork(agent: &mut AgentBranches, name: &str) -> BranchId {
        agent.fork(7, BranchName::new(name), None).unwrap()
    }

    fn quarantine(agent: &mut AgentBranches, source: &str) -> BranchId {
        agent.quarantine(7, &ProvenanceDraft::new(TrustTier::UntrustedExternal, source)).unwrap()
    }

    fn record(text: &str, fact: &str) -> BranchRecord {
        BranchRecord {
            agent_id: 7,
            memory_id: MemoryId::default(),
            scope: String::new(),
            text: text.to_owned(),
            embedding: vec![1., 0.],
            entities: Vec::new(),
            lambda: 0.,
            s0: 1.,
            t0: 1.,
            fact_key: Some(fact.to_owned()),
            bitemporal: Bitemporal::point(1.),
            provenance: None,
        }
    }

    #[test]
    fn fork_names_round_trip_and_hash_stays_at_fork_time() {
        let mut agent = AgentBranches::default();
        let names = [
            "",
            "短い名前",
            "0123456789012345678901",
            "01234567890123456789012",
            "012345678901234567890123456789",
            "a longer name with a unicode suffix 🦀",
        ];
        for name in names {
            fork(&mut agent, name);
        }
        let first = agent.fork_many(7, "batch-".into(), 3).unwrap();
        let infos = agent.list(7);
        let all = names.into_iter().chain(["batch-0", "batch-1", "batch-2"]);
        assert!(infos.iter().map(|info| info.name.as_str()).eq(all));
        assert_eq!(infos[7].branch_id, first + 1);
        assert!(infos.is_sorted_by(|a, b| {
            a.branch_id < b.branch_id && a.created_at_stamp < b.created_at_stamp
        }));
        agent.main_mut().put(b"key".to_vec(), b"later".to_vec(), 1);
        assert_eq!(agent.list(7), infos);
        fork(&mut agent, "after");
        assert_ne!(agent.list(7)[9].lthash_bytes, infos[0].lthash_bytes);
    }

    #[test]
    fn forks_share_the_base_and_start_with_nothing_else() {
        let mut agent = AgentBranches::default();
        for i in 0..1024 {
            let rec = CognitiveRecord {
                agent_id: 7,
                memory_id: MemoryId(i),
                embedding: vec![1., 0.],
                entities: Vec::new(),
                fact_key: None,
                lambda: 0.,
                s0: 1.,
                t0: 1.,
                bitemporal: Bitemporal::point(1.),
            };
            agent.mirror(&rec, "baseline", &rec.encode());
        }
        assert_eq!(agent.main.base_strong_count(), 1);
        for _ in 0..8 {
            let id = fork(&mut agent, "experiment");
            assert!(agent.overlay(id).unwrap().is_none());
        }
        // Main and one origin, however many branches there are.
        assert_eq!(agent.main.base_strong_count(), 2);
        let id = agent.list(7)[0].branch_id;
        agent.delete(id, MemoryId(1)).unwrap();
        let overlay = agent.overlay(id).unwrap().unwrap();
        assert!(overlay.index.get().is_none());
        assert!(overlay.tombstones.as_ref().unwrap().contains(&MemoryId(1)));
        for info in agent.list(7) {
            drop(agent.discard(info.branch_id).unwrap());
        }
        agent.main_mut();
        assert_eq!(agent.main.base_strong_count(), 1);
        assert!(agent.forks.origins.iter().all(Option::is_none));
    }

    /// Compares the slab with a map, with branches that live for a long and a short time.
    #[test]
    fn an_old_id_never_finds_a_newer_branch() {
        let mut agent = AgentBranches::default();
        let mut live = BTreeMap::new();
        let mut gone = Vec::new();
        let mut random = 0x2545_F491_4F6C_DD1Du64;
        for step in 0..6000u32 {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            match random % 16 {
                0..6 => {
                    let name = format!("single {step}");
                    live.insert(fork(&mut agent, &name), name);
                }
                6 => {
                    let n = 1 + (random >> 32) as u32 % 90;
                    let name = format!("batch {step}/");
                    let first = agent.fork_many(7, name.as_str().into(), n).unwrap();
                    live.extend((0..n).map(|i| (first + u64::from(i), format!("{name}{i}"))));
                }
                7 => agent.main_mut().put(vec![step as u8], step.to_le_bytes().to_vec(), u64::from(step)),
                _ => {
                    // Mostly the newest ones, so that some of the others grow old.
                    let back = if random & 256 == 0 { live.len() } else { live.len().min(300) };
                    if back == 0 {
                        continue;
                    }
                    let id = *live.keys().rev().nth((random >> 32) as usize % back).unwrap();
                    live.remove(&id);
                    drop(agent.discard(id).unwrap());
                    gone.push(id);
                }
            }
        }
        assert!(live.len() > 100 && gone.len() > 1000);
        let infos = agent.list(7);
        assert!(infos.iter().map(|i| (i.branch_id, &i.name)).eq(live.iter().map(|(&id, name)| (id, name))));
        for id in gone {
            assert_eq!(agent.overlay(id).err().unwrap().kind(), ErrorKind::NotFound);
            assert_eq!(agent.discard(id).err().unwrap().kind(), ErrorKind::NotFound);
            assert!(agent.put(id, record("late", "late"), ProvenanceDraft::default(), None).is_err());
        }
        assert!(agent.overlay(agent.forks.last as u64 + 1).is_err());
        assert_eq!(agent.list(7), infos);
        for id in live.into_keys() {
            drop(agent.discard(id).unwrap());
        }
        agent.main_mut();
        assert!(agent.forks.full.is_empty() && agent.forks.tail.live == 0);
        assert!(agent.forks.origins.iter().all(Option::is_none));
    }

    #[test]
    fn running_out_of_ids_forks_nothing_and_starts_no_number_again() {
        let mut agent = AgentBranches::default();
        agent.forks.last = u32::MAX - 3;
        agent.forks.tail.slots.resize_with(((u32::MAX - 3) % PAGE + 1) as usize, || None);
        assert!(agent.fork_many(7, "too many".into(), 4).is_none());
        assert!(agent.list(7).is_empty());
        let first = agent.fork_many(7, "fits".into(), 2).unwrap();
        let last = fork(&mut agent, "last");
        assert_eq!((last, last as u32), (first + 2, u32::MAX));
        assert!(agent.fork(7, BranchName::new("one more"), None).is_none());
        assert!(agent.fork_many(7, "more".into(), 1).is_none());
        let ids: Vec<_> = agent.list(7).into_iter().map(|info| info.branch_id).collect();
        assert_eq!(ids, [first, first + 1, last]);
        drop(agent.discard(last).unwrap());
        assert!(agent.fork(7, BranchName::new("one more"), None).is_none());
        let ids: Vec<_> = agent.list(7).into_iter().map(|info| info.branch_id).collect();
        assert_eq!(ids, [first, first + 1]);
    }

    #[test]
    fn quarantines_are_found_among_many_branches() {
        let mut agent = AgentBranches::default();
        agent.fork_many(7, "clean".into(), 1000).unwrap();
        let web = quarantine(&mut agent, "web");
        let mail = quarantine(&mut agent, "mail");
        agent.fork_many(7, "clean".into(), 1000).unwrap();
        assert_ne!(web, mail);
        assert_eq!([quarantine(&mut agent, "web"), quarantine(&mut agent, "mail")], [web, mail]);
        let draft = ProvenanceDraft::new(TrustTier::UntrustedExternal, "web");
        let clean = agent.list(7)[0].branch_id;
        for branch in [clean, web + 10_000] {
            assert!(agent.quarantine(7, &draft.clone().with_branch(branch)).is_err());
        }
        drop(agent.discard(web).unwrap());
        assert_ne!(quarantine(&mut agent, "web"), web);
    }

    #[test]
    fn a_search_finds_the_same_whether_the_index_was_there_first() {
        let search = |agent: &AgentBranches, id| {
            let hits = agent.search(id, None, "discovery", &[1., 0.], 2., 10, HybridWeights::default());
            let texts = hits.unwrap().into_iter().map(|h| (h.memory_id.0 as u64, h.score.to_bits()));
            texts.collect::<Vec<_>>()
        };
        let mut agent = AgentBranches::default();
        let (early, late) = (fork(&mut agent, "early"), fork(&mut agent, "late"));
        for (step, text) in ["one discovery", "a discovery", "another discovery", "no"].iter().enumerate() {
            for id in [early, late] {
                let fact = ["a", "b", "a", "c"][step];
                agent.put(id, record(text, fact), ProvenanceDraft::default(), None).unwrap();
            }
            search(&agent, early);
        }
        assert!(agent.overlay(early).unwrap().unwrap().index.get().is_some());
        assert!(agent.overlay(late).unwrap().unwrap().index.get().is_none());
        let hits = search(&agent, early);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits, search(&agent, late));
    }

    #[test]
    fn many_agents_each_keep_their_own_state() {
        let manager = BranchManager::default();
        let agents: Vec<u32> = (0..2000).chain((0..32).map(|b| 1 << b)).chain([u32::MAX]).collect();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for &a in &agents {
                        manager.fork(a, "mine", None).unwrap();
                    }
                });
            }
        });
        for &a in &agents {
            let times = agents.iter().filter(|&&b| a == b).count();
            assert_eq!(manager.agent(a).read().unwrap().list(a).len(), 4 * times, "agent {a}");
        }
        assert!(manager.locate(u64::from(123_456u32) << 32 | 1).is_err());
    }
}

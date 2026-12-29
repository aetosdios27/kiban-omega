//! In-memory cognitive branches. Only winning records cross into the WAL.
//!
//! A branch reads the current main index plus its private delta. The shared
//! snapshot is used for CoW writes, not as a second copy of the search index.
//! Logical IDs stay in the lattice so WAL allocation order cannot affect LtHash.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{self, ErrorKind};
use std::sync::{Arc, RwLock};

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
        idx.insert_bitemporal(
            id,
            &self.text,
            &self.embedding,
            &entities,
            self.lambda,
            self.s0,
            self.t0,
            self.fact_key.as_deref(),
            self.bitemporal,
        );
        idx.set_scope(id, &self.scope);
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

// Match AgentCognitiveIndex's case-insensitive fact chains. Tag keys so an
// arbitrary fact name can never alias the bytes of a non-versioned memory.
fn record_key(id: MemoryId, fact: Option<&str>) -> Vec<u8> {
    if let Some(fact) = fact.map(str::trim).filter(|s| !s.is_empty()) {
        return [b"f".as_slice(), fact.to_lowercase().as_bytes()].concat();
    }
    [b"m".as_slice(), &id.0.to_be_bytes()].concat()
}

// Avoid calling the allocator under the agent write lock for short names.
// Longer names are kept verbatim, including arbitrary UTF-8.
enum BranchName {
    Inline { bytes: [u8; 30], len: u8 },
    Long(String),
}

impl BranchName {
    fn new(name: &str) -> Self {
        let mut bytes = [0; 30];
        if name.len() > bytes.len() {
            return Self::Long(name.to_owned());
        }
        bytes[..name.len()].copy_from_slice(name.as_bytes());
        Self::Inline {
            bytes,
            len: name.len() as u8,
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Inline { bytes, len } => std::str::from_utf8(&bytes[..*len as usize]).unwrap(),
            Self::Long(name) => name,
        }
    }
}

struct ActiveBranch {
    name: BranchName,
    kind: BranchKind,
    created_at_stamp: u64,
    clone: ShadowClone,
    overlay_index: Option<Box<AgentCognitiveIndex>>,
    tombstones: Option<HashSet<MemoryId>>,
    // An empty BTreeMap needs neither allocation nor a per-thread hash seed.
    local_keys: BTreeMap<MemoryId, Vec<u8>>,
    next_local_id: u64,
    fork_hash: Arc<LtHash>,
}

impl ActiveBranch {
    fn remove_local(&mut self, key: &[u8]) -> io::Result<()> {
        if let Some(bytes) = self.clone.delta().get(key).and_then(|e| e.value.as_deref()) {
            let id = BranchRecord::decode(bytes)?.memory_id;
            self.overlay_index
                .as_mut()
                .expect("indexed local record")
                .delete(id);
            self.local_keys.remove(&id);
        }
        Ok(())
    }

    fn info(&self) -> BranchInfo {
        let branch_id = self.clone.branch_id();
        let hash = self.fork_hash.add(self.clone.delta_lthash());
        let mut bytes = [0; 2048];
        for (pair, lane) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(hash.lanes) {
            pair.copy_from_slice(&lane.to_le_bytes());
        }
        BranchInfo {
            branch_id,
            agent_id: agent_of(branch_id),
            name: self.name.as_str().to_owned(),
            parent_branch_id: MAIN_BRANCH_ID,
            kind: self.kind.clone(),
            created_at_stamp: self.created_at_stamp,
            delta_count: self.clone.delta_len(),
            lthash_bytes: *blake3::hash(&bytes).as_bytes(),
        }
    }
}

/// The directory lock only protects agent lookup. Each agent serializes
/// mutations, including approval verification and publication, under one lock.
#[derive(Default)]
pub struct BranchManager {
    agents: RwLock<HashMap<u32, Arc<RwLock<AgentBranches>>>>,
}

impl BranchManager {
    #[inline]
    pub(crate) fn agent(&self, agent: u32) -> Arc<RwLock<AgentBranches>> {
        if let Some(state) = self.agents.read().unwrap().get(&agent) {
            return state.clone();
        }
        // Reserve space for a small burst of forks before taking either write
        // lock. The first fork then avoids allocation on a cold worker thread.
        let state = Arc::new(RwLock::new(AgentBranches {
            active: HashMap::with_capacity(8),
            ..AgentBranches::default()
        }));
        self.agents
            .write()
            .unwrap()
            .entry(agent)
            .or_insert(state)
            .clone()
    }

    pub(crate) fn locate(&self, id: BranchId) -> io::Result<Arc<RwLock<AgentBranches>>> {
        if id == MAIN_BRANCH_ID {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "operation requires a non-main branch",
            ));
        }
        self.agents
            .read()
            .unwrap()
            .get(&agent_of(id))
            .cloned()
            .ok_or_else(missing)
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
    active: HashMap<BranchId, ActiveBranch>,
    clock: u64,
    sequence: u32,
}

impl AgentBranches {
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
        self.main.put(key, bytes, self.clock);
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
        if let Some(previous) = self.history.get_mut(&key).and_then(Vec::pop) {
            self.physical.insert(key.clone(), previous.id);
            self.main.put(key, previous.bytes, self.clock);
        } else {
            self.physical.remove(&key);
            self.main.delete(key, self.clock);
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
                self.clock += 1;
                self.main.put(key.clone(), update(bytes)?, self.clock);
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

    #[inline]
    pub(crate) fn fork(&mut self, agent_id: u32, name: &str, kind: BranchKind) -> BranchId {
        self.sequence = self.sequence.checked_add(1).expect("branch IDs exhausted");
        let branch_id = (u64::from(agent_id) << 32) | u64::from(self.sequence);
        self.clock += 1;
        self.active.insert(
            branch_id,
            ActiveBranch {
                name: BranchName::new(name),
                kind,
                created_at_stamp: self.clock,
                clone: self.main.fork(branch_id),
                overlay_index: None,
                tombstones: None,
                local_keys: BTreeMap::new(),
                next_local_id: 1,
                fork_hash: self.main.shared_lthash(),
            },
        );
        branch_id
    }

    fn branch(&self, id: BranchId) -> io::Result<&ActiveBranch> {
        self.active.get(&id).ok_or_else(missing)
    }

    pub(crate) fn list(&self) -> Vec<BranchInfo> {
        let mut infos: Vec<_> = self.active.values().map(ActiveBranch::info).collect();
        infos.sort_by_key(|i| i.branch_id);
        infos
    }

    pub(crate) fn discard(&mut self, id: BranchId) -> io::Result<()> {
        self.active.remove(&id).ok_or_else(missing)?;
        Ok(())
    }

    pub(crate) fn quarantine(&mut self, agent: u32, draft: &ProvenanceDraft) -> io::Result<BranchId> {
        if draft.branch_id != MAIN_BRANCH_ID {
            let branch = self.branch(draft.branch_id)?;
            if !matches!(branch.kind, BranchKind::Tainted { .. }) {
                return Err(denied("quarantine requires a tainted branch"));
            }
            return Ok(draft.branch_id);
        }
        let kind = BranchKind::Tainted {
            source: draft.source.clone(),
            trust: draft.trust,
        };
        if let Some(id) = self
            .active
            .values()
            .filter(|b| b.kind == kind)
            .map(|b| b.clone.branch_id())
            .min()
        {
            return Ok(id);
        }
        Ok(self.fork(agent, "quarantine", kind))
    }

    pub(crate) fn put(
        &mut self,
        id: BranchId,
        mut record: BranchRecord,
        mut draft: ProvenanceDraft,
        signer: Option<&SigningKey>,
    ) -> io::Result<(MemoryId, Provenance)> {
        let branch = self.active.get_mut(&id).ok_or_else(missing)?;
        match branch.kind {
            BranchKind::Tainted { trust, .. } => draft.trust = draft.trust.min(trust),
            _ if draft.trust.is_tainted() => return Err(denied("tainted writes require a tainted branch")),
            _ => {}
        }
        draft.branch_id = id;
        if draft.parent_hash == [0; 32] {
            draft.parent_hash = branch
                .overlay_index
                .as_ref()
                .map_or([0; 32], |index| index.last_provenance_commitment(id));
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
        let index = branch.overlay_index.get_or_insert_with(Box::default);
        record.index(index, local, Some(prov.clone()));
        Ok((local, prov))
    }

    pub(crate) fn delete(&mut self, id: BranchId, memory: MemoryId) -> io::Result<()> {
        let branch = self.active.get_mut(&id).ok_or_else(missing)?;
        let key = branch
            .local_keys
            .get(&memory)
            .or_else(|| {
                self.keys.get(&memory).filter(|k| {
                    self.physical.get(*k) == Some(&memory) && !branch.clone.delta().contains_key(*k)
                })
            })
            .cloned()
            .ok_or_else(|| io::Error::new(ErrorKind::NotFound, "memory not visible on branch"))?;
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
        let b = self.branch(id)?;
        let mut hits = b.overlay_index.as_ref().map_or_else(Vec::new, |index| {
            index.search(text, embedding, now, k.min(b.local_keys.len()), weights)
        });
        if let Some(index) = main {
            let mut count = k.saturating_add(b.clone.delta_len()).min(self.keys.len());
            loop {
                let mut base = index.search(text, embedding, now, count, weights);
                let exhausted = base.len() < count || count == self.keys.len();
                base.retain(|hit| {
                    !hit.superseded
                        && !b
                            .tombstones
                            .as_ref()
                            .is_some_and(|ids| ids.contains(&hit.memory_id))
                        && self
                            .keys
                            .get(&hit.memory_id)
                            .is_some_and(|key| !b.clone.delta().contains_key(key))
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
        let a = self.branch(left)?;
        let b = (right != MAIN_BRANCH_ID)
            .then(|| self.branch(right))
            .transpose()?;
        let (keys, symbols) = if let Some(b) = b {
            // Different fork times can mean different snapshots. Compare only
            // the overlays, as both branches search against today's main.
            let empty = CowMemoryStore::new();
            let delta = |branch: &ActiveBranch| {
                let mut clone = empty.fork(branch.clone.branch_id());
                for (key, entry) in branch.clone.delta() {
                    match &entry.value {
                        Some(value) => clone.put(key.clone(), value.clone(), entry.stamp),
                        None => clone.delete(key.clone(), entry.stamp),
                    }
                }
                clone
            };
            let result = if a.clone.shares_base_with(&b.clone) {
                diff_clones_iblt(&a.clone, &b.clone)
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
                        || (diff.only_in_a.len() + diff.conflicting_keys.len() == a.clone.delta_len()
                            && diff.only_in_b.len() + diff.conflicting_keys.len() == b.clone.delta_len()) =>
                {
                    (diff.all_differing_keys(), diff.symbols_used)
                }
                _ => {
                    let exact: BTreeSet<_> = a
                        .clone
                        .delta()
                        .keys()
                        .chain(b.clone.delta().keys())
                        .cloned()
                        .collect();
                    (exact.into_iter().collect(), 0)
                }
            }
        } else {
            (a.clone.delta().keys().cloned().collect(), 0)
        };
        let mut hash = blake3::Hasher::new();
        hash.update(b"kiban:cognitive-diff:v1\0");
        hash.update(&left.to_le_bytes());
        hash.update(&right.to_le_bytes());
        let mut entries = Vec::new();
        for key in keys {
            let base = self.main.get_entry(&key);
            let source = a.clone.delta().get(&key).or(base);
            let target = b.and_then(|b| b.clone.delta().get(&key)).or(base);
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
            let memory_id = if rec.memory_id.len_class() == 255
                && !a.local_keys.contains_key(&rec.memory_id)
                && !b.is_some_and(|b| b.local_keys.contains_key(&rec.memory_id))
            {
                self.physical.get(&key).copied().unwrap_or(rec.memory_id)
            } else {
                rec.memory_id
            };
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

    /// Validate the whole batch before attempting any WAL changes. The caller
    /// holds the agent write lock through validation, publication and the join.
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
    ) -> io::Result<BranchMergeOutcome> {
        let branch = self.active.get(&id).ok_or_else(missing)?;
        match (&branch.kind, promotion) {
            (BranchKind::Tainted { .. }, None) => {
                return Err(denied(
                    "tainted branch cannot merge into main without explicit promotion",
                ));
            }
            (BranchKind::Tainted { .. }, Some((digest, trust, approver))) => {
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
        for (key, entry) in branch.clone.delta() {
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
            changes.push((key.clone(), old, write));
        }

        let mut merged_memory_ids = Vec::new();
        let mut applied = self.main.fork(id);
        let mut restored = Vec::new();
        for (key, old, write) in changes {
            let entry = &branch.clone.delta()[&key];
            let value = match &write {
                Some((rec, _)) if promotion.is_some() => Some(rec.encode()?),
                _ => entry.value.clone(),
            };
            // Retain prior main versions for time travel. Parallel branch
            // contenders, in contrast, must leave only the lattice winner.
            let retain = if let (Some(old), Some((rec, _)), Some(head)) =
                (old, &write, self.main.get_entry(&key))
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
            let previous = old.filter(|_| retain.is_none());
            let new = match publish(write.as_ref().map(|(rec, draft)| (rec, draft.clone())), previous) {
                Ok(new) => new,
                Err(err) => {
                    // No multi-record WAL transaction exists. Keep completed
                    // changes in the mirror so a retry skips them.
                    self.main.merge_clone(applied);
                    self.restore_heads(id, restored);
                    return Err(err);
                }
            };
            match value {
                Some(bytes) => applied.put(key.clone(), bytes, entry.stamp),
                None => applied.delete(key.clone(), entry.stamp),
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
                restored.push((key, older.bytes, entry.stamp));
            }
        }
        let branch = self.active.remove(&id).unwrap();
        let count = branch.clone.delta_len();
        let winning = if promotion.is_some() {
            drop(branch);
            applied
        } else {
            drop(applied);
            branch.clone
        };
        let receipt = self.main.merge_clone(winning);
        self.restore_heads(id, restored);
        Ok(BranchMergeOutcome {
            branch_id: id,
            keys_applied: receipt.keys_applied,
            keys_superseded: count - receipt.keys_applied,
            tombstones_applied: receipt.tombstones_applied,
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
            self.main.merge_clone(heads);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_names_round_trip_and_hash_stays_at_fork_time() {
        let mut agent = AgentBranches::default();
        let names = [
            "",
            "短い名前",
            "012345678901234567890123456789",
            "a longer name with a unicode suffix 🦀",
        ];
        for name in names {
            agent.fork(7, name, BranchKind::Speculative);
        }
        let infos = agent.list();
        assert!(infos.iter().map(|info| info.name.as_str()).eq(names));
        agent.main.put(b"key".to_vec(), b"later".to_vec(), 1);
        assert_eq!(agent.list(), infos);
    }

    #[test]
    fn forks_share_the_base_and_start_with_empty_indexes() {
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
        for _ in 0..8 {
            let id = agent.fork(7, "experiment", BranchKind::Speculative);
            let branch = agent.branch(id).unwrap();
            assert_eq!(branch.clone.delta_len(), 0);
            assert!(branch.overlay_index.is_none());
            assert!(branch.tombstones.is_none());
        }
        assert_eq!(agent.main.base_strong_count(), 9);
        let id = agent.list()[0].branch_id;
        agent.delete(id, MemoryId(1)).unwrap();
        let branch = agent.branch(id).unwrap();
        assert!(branch.overlay_index.is_none());
        assert!(branch.tombstones.as_ref().unwrap().contains(&MemoryId(1)));
        agent.active.clear();
        assert_eq!(agent.main.base_strong_count(), 1);
    }
}

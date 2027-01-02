//! What the engine is asked to do, and what it owes us afterwards.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use kiban_omega::cognitive::{Bitemporal, HybridWeights};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions, PocketL0Config};
use kiban_omega::manifold::MemoryId;
use kiban_omega::security::{ProvenanceDraft, TrustTier};
use kiban_omega::wal::{DurabilityToken, FileBackend, FRAME_SIZE};

use crate::{Rng, shim};

type Db = KibanOmega<FileBackend>;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub lanes: usize,
    pub parity: bool,
    pub hot: bool,
    pub cold_on_disk: bool,
    pub low_memory: bool,
    pub checkpoint_on_close: bool,
    /// The file system has `O_DIRECT`.
    pub direct: bool,
}

impl Config {
    pub fn new(rng: &mut Rng) -> Self {
        let hot = rng.below(3) == 0;
        Self {
            lanes: 1 + rng.below(3) as usize,
            parity: rng.below(2) == 0,
            hot,
            cold_on_disk: hot && rng.below(2) == 0,
            low_memory: rng.below(6) == 0,
            checkpoint_on_close: rng.below(2) == 0,
            direct: rng.below(2) == 0,
        }
    }

    fn open(&self, dir: &Path) -> io::Result<Db> {
        KibanOmega::open(dir, KibanOmegaOptions {
            num_lanes: self.lanes,
            enable_parity: self.parity,
            arena_capacity: 256 * 1024,
            low_memory: self.low_memory,
            checkpoint_on_close: self.checkpoint_on_close,
            pocket_l0: self.hot.then(|| PocketL0Config {
                memory_budget: 4 << 20,
                commit_interval: Duration::from_millis(1),
                drain_at: 0.01,
                drain_to: 0.0,
                journal_checkpoint_bytes: 64 << 10,
                huge_pages: false,
                cold_on_disk: self.cold_on_disk,
            }),
            ..Default::default()
        })
    }
}

/// What one operation wrote. Anything else that is read back is damage.
fn body(op: u64) -> String {
    let mut rng = Rng::new(op ^ 0xb0d7);
    let n = match rng.below(8) {
        0 => 0,
        1..5 => rng.below(200),
        5 | 6 => rng.below(5000),
        _ => rng.below(30000),
    };
    let mut text = format!("word{op}");
    while (text.len() as u64) < n {
        text.push_str(&format!(" {:x}", rng.next()));
    }
    text
}

fn agent(op: u64) -> u32 {
    (op % 3) as u32
}

#[derive(Clone, Debug, PartialEq)]
enum What {
    Put(String),
    Delete(String),
    Remember,
    Forget(u64),
}

#[derive(Clone, Debug)]
struct Op {
    what: What,
    confirmed: bool,
    id: Option<u128>,
}

/// Everything that was asked for so far, as far as the log tells.
#[derive(Clone, Default)]
pub struct History {
    ops: BTreeMap<u64, Op>,
}

impl History {
    pub fn apply(&mut self, mark: &str) {
        let mut words = mark.split(' ');
        let (kind, op) = (words.next().unwrap(), words.next().and_then(|n| n.parse().ok()));
        match kind {
            "start" => {
                let arg = |w: Option<&str>| w.unwrap().to_string();
                let what = match words.next().unwrap() {
                    "put" => What::Put(arg(words.next())),
                    "delete" => What::Delete(arg(words.next())),
                    "remember" => What::Remember,
                    _ => What::Forget(words.next().unwrap().parse().unwrap()),
                };
                self.ops.insert(op.unwrap(), Op { what, confirmed: false, id: None });
            }
            "id" => self.ops.get_mut(&op.unwrap()).unwrap().id = Some(words.next().unwrap().parse().unwrap()),
            "confirmed" => self.ops.get_mut(&op.unwrap()).unwrap().confirmed = true,
            _ => {}
        }
    }

    pub fn confirmed(&self) -> u64 {
        self.ops.values().filter(|op| op.confirmed).count() as u64
    }

    fn next_op(&self) -> u64 {
        self.ops.keys().next_back().map_or(1, |op| op + 1)
    }

    /// For each key, the operations that may have had the last word. `None` is no value.
    fn keys(&self) -> BTreeMap<&str, Vec<Option<u64>>> {
        let mut keys: BTreeMap<&str, Vec<Option<u64>>> = BTreeMap::new();
        for (&n, op) in &self.ops {
            let (key, value) = match &op.what {
                What::Put(key) => (key, Some(n)),
                What::Delete(key) => (key, None),
                _ => continue,
            };
            let may = keys.entry(key).or_insert_with(|| vec![None]);
            if op.confirmed {
                may.clear();
            }
            may.push(value);
        }
        keys
    }

    /// Each memory with an ID, and whether it has to be there.
    fn memories(&self) -> impl Iterator<Item = (u64, u128, Option<bool>)> {
        self.ops.iter().filter(|(_, op)| op.what == What::Remember).filter_map(|(&n, op)| {
            let forgets: Vec<_> = self.ops.values().filter(|op| op.what == What::Forget(n)).collect();
            let must = if forgets.iter().any(|f| f.confirmed) {
                Some(false)
            } else if forgets.is_empty() && op.confirmed {
                Some(true)
            } else {
                None
            };
            Some((n, op.id?, must))
        })
    }

    /// Adds something that never happened, so that the store cannot have it. Whether it could.
    pub fn lie(&mut self, kind: crate::prove::Lie, rng: &mut Rng) -> bool {
        use crate::prove::Lie;
        let next = self.next_op();
        let live: Vec<u64> = self.memories().filter(|m| m.2 == Some(true)).map(|m| m.0).collect();
        // Keys that have a value for sure, and not an empty chance to have none.
        let keys: Vec<String> = self.keys().iter().filter(|(_, may)| may.iter().all(Option::is_some)).map(|(k, _)| k.to_string()).collect();
        let mut some = |n: usize| (n > 0).then(|| rng.below(n as u64) as usize);
        let (what, id) = match kind {
            Lie::Put => (What::Put("key0".into()), None),
            Lie::Delete => match some(keys.len()) {
                Some(i) => (What::Delete(keys[i].clone()), None),
                None => return false,
            },
            Lie::Remember => (What::Remember, Some(u128::MAX - 7)),
            Lie::Forget => match some(live.len()) {
                Some(i) => (What::Forget(live[i]), None),
                None => return false,
            },
        };
        self.ops.insert(next, Op { what, confirmed: true, id });
        true
    }

    /// Whether an empty store would not do.
    pub fn owes(&self) -> bool {
        self.keys().values().any(|may| may.iter().all(Option::is_some)) || self.memories().any(|m| m.2 == Some(true))
    }

    /// Saves that nobody confirmed, and that `db` has all the same.
    fn seen(&self, db: &Db) -> Vec<u64> {
        let mut seen = Vec::new();
        for (key, may) in self.keys() {
            let got = db.get(key.as_bytes());
            seen.extend(may.into_iter().flatten().find(|&op| got.as_deref() == Some(body(op).as_bytes())));
        }
        seen.extend(self.memories().filter(|m| m.2.is_none() && !self.ops.values().any(|op| op.what == What::Forget(m.0))).map(|m| (m.0, m.1))
            .filter(|&(_, id)| db.get_id(MemoryId(id)).is_ok_and(|got| got.is_some())).map(|m| m.0));
        seen.retain(|op| !self.ops[op].confirmed);
        seen
    }

    /// Opens the store in `dir` and asks for everything that is owed.
    pub fn check(&self, dir: &Path, config: Config, twice: bool, parity: bool) -> Result<(), String> {
        let open = || config.open(dir).map_err(|e| format!("CANNOT OPEN: {e}"));
        let db = open()?;
        if parity {
            self.check_parity_files(dir, config)?;
        }
        self.owed(&db)?;
        if twice {
            let token = db.put(b"afterwards", b"saved").and_then(|t| db.wait_durable(t));
            token.map_err(|e| format!("CANNOT SAVE after recovery: {e}"))?;
            drop(db);
            let db = open()?;
            self.owed(&db).map_err(|e| format!("{e}, at the second open"))?;
            if db.get(b"afterwards").as_deref() != Some(b"saved") {
                return Err("LOST: what was saved after recovery".into());
            }
        }
        Ok(())
    }

    /// A sealed hot segment with parity enabled must have its parity file beside it. A rename
    /// order that can leave `.seal.log` without `.seal.par` loses parity for the whole segment.
    fn check_parity_files(&self, dir: &Path, config: Config) -> Result<(), String> {
        if !config.parity {
            return Ok(());
        }
        let entries = std::fs::read_dir(dir).map_err(|e| format!("CANNOT READ: {e}"))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("CANNOT READ: {e}"))?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(lane) = name.strip_prefix("wal_lane_").and_then(|rest| rest.strip_suffix(".seal.log"))
            else {
                continue;
            };
            let frames = entry.metadata().map_err(|e| format!("CANNOT READ: {e}"))?.len() / FRAME_SIZE as u64;
            if frames == 0 {
                continue;
            }
            let par = dir.join(format!("wal_lane_{lane}.seal.par"));
            if !par.exists() {
                return Err(format!(
                    "LOST PARITY: {name} has {frames} frames, and there is no wal_lane_{lane}.seal.par"
                ));
            }
        }
        Ok(())
    }

    fn owed(&self, db: &Db) -> Result<(), String> {
        for (key, may) in self.keys() {
            let got = db.get(key.as_bytes());
            if may.iter().any(|op| op.map(|op| body(op).into_bytes()) == got) {
                continue;
            }
            let say = |op: &Option<u64>| op.map_or("nothing".into(), |op| format!("save {op}"));
            let may: Vec<_> = may.iter().map(say).collect();
            let found = self.ops.keys().find(|&&op| Some(body(op).as_bytes()) == got.as_deref());
            return Err(match (&got, found) {
                (None, _) => format!("LOST: {key} is gone, and had to have {}", may.join(" or ")),
                (_, Some(op)) => format!("OLD VALUE: {key} has save {op}, and had to have {}", may.join(" or ")),
                (Some(got), _) => format!("DAMAGED: {key} has {} bytes that nobody saved", got.len()),
            });
        }
        for (op, id, must) in self.memories() {
            // An ID beyond the end of the log is an error, not `None`.
            let got = db.get_id(MemoryId(id)).ok().flatten();
            if got.as_ref().is_some_and(|got| *got != body(op).as_bytes()) {
                return Err(format!("DAMAGED: memory {op} is not what was saved"));
            }
            let (word, there) = (format!("word{op}"), got.is_some());
            let only_words = HybridWeights { semantic: 0.0, lexical: 1.0, graph: 0.0, temporal: 0.0, ..Default::default() };
            let found = db.search_cognitive(agent(op), &word, &[1.0, 0.0], 1000.0, 50, only_words).iter().any(|hit| hit.memory_id.0 == id);
            if there != found {
                return Err(format!("HALF SAVED: memory {op} is there by its ID: {there}, in a search: {found}"));
            }
            match must {
                Some(true) if !there => return Err(format!("LOST: memory {op}")),
                Some(false) if there => return Err(format!("CAME BACK: memory {op}, which was deleted")),
                _ => {}
            }
        }
        Ok(())
    }
}

pub struct Session {
    pub seed: u64,
    pub ops: u64,
    /// Some faults last until the process ends. Then whoever waits for the disk waits for ever.
    pub lasting: bool,
    pub clean_end: bool,
    /// Begin with records, a delete and a purge, so rotation and the staged cold commit run.
    pub cold: bool,
}

/// One life of a process that uses the store. Never returns to the caller's work: the caller ends
/// the process, which is the kill.
pub fn live(dir: &Path, config: Config, history: &History, session: &Session) {
    let db = match config.open(dir) {
        Ok(db) => db,
        Err(e) => return shim::mark(&format!("cannot-open {}", e.to_string().replace('\n', " "))),
    };
    shim::mark("opened");
    let mut rng = Rng::new(session.seed);
    // What the store has after a restart, confirmed or not, somebody may have read and acted on.
    // So once a sync worked, it has to stay as well.
    let mut waiting = history.seen(&db);
    if rng.below(3) == 0 && db.sync_all().is_ok() {
        // Before anything new is written, which would take the old along.
        waiting.drain(..).for_each(|op| shim::mark(&format!("confirmed {op}")));
    }
    let mut memories: Vec<(u64, u128)> = history.memories().filter(|m| m.2 == Some(true)).map(|m| (m.0, m.1)).collect();
    let end = history.next_op() + session.ops;
    let mut n = history.next_op();
    if session.cold {
        // A delete and a purge rotate the lane, stage its segments and commit the manifest.
        let mut doomed = None;
        for _ in 0..2 {
            if n >= end {
                break;
            }
            shim::mark(&format!("start {n} remember"));
            if let Ok((id, token)) =
                db.put_memory_cognitive(agent(n), &body(n), &[1.0, 0.0], &[], 1e-6, 1.0, 100.0, None)
            {
                shim::mark(&format!("id {n} {}", id.0));
                memories.push((n, id.0));
                if !session.lasting && db.wait_durable(token).is_ok() {
                    shim::mark(&format!("confirmed {n}"));
                } else {
                    waiting.push(n);
                }
                doomed = Some((n, id.0));
            }
            n += 1;
        }
        if n < end
            && let Some((op, id)) = doomed
        {
            shim::mark(&format!("start {n} forget {op}"));
            match db.delete_memory(agent(op), MemoryId(id)) {
                Ok(Some(token)) => {
                    if !session.lasting && db.wait_durable(token).is_ok() {
                        shim::mark(&format!("confirmed {n}"));
                    } else {
                        waiting.push(n);
                    }
                }
                _ => {}
            }
            if let Some(at) = memories.iter().position(|&(o, _)| o == op) {
                memories.swap_remove(at);
            }
            shim::mark("purge");
            let _ = db.purge_deleted();
            n += 1;
        }
    }
    while n < end {
        // Each operation ends as: a token to wait for, done for good, or refused.
        let mut token: Option<io::Result<DurabilityToken>> = None;
        let time = Bitemporal::point(100.0);
        match rng.below(if session.lasting { 86 } else { 100 }) {
            0..34 => {
                let key = format!("key{}", rng.below(6));
                shim::mark(&format!("start {n} put {key}"));
                token = Some(db.put(key.as_bytes(), body(n).as_bytes()));
            }
            34..42 => {
                let key = format!("key{}", rng.below(6));
                shim::mark(&format!("start {n} delete {key}"));
                token = Some(db.delete(key.as_bytes()));
            }
            42..60 => {
                shim::mark(&format!("start {n} remember"));
                let put = db.put_memory_cognitive(agent(n), &body(n), &[1.0, 0.0], &[], 1e-6, 1.0, 100.0, None);
                if let Ok((id, _)) = &put {
                    shim::mark(&format!("id {n} {}", id.0));
                    memories.push((n, id.0));
                }
                token = Some(put.map(|(_, token)| token));
            }
            60..66 if !memories.is_empty() => {
                let (op, id) = memories.swap_remove(rng.below(memories.len() as u64) as usize);
                shim::mark(&format!("start {n} forget {op}"));
                token = db.delete_memory(agent(op), MemoryId(id)).transpose();
                let _ = db.purge_deleted();
            }
            66..76 => {
                shim::mark("sync");
                if db.sync_all().is_ok() {
                    waiting.drain(..).for_each(|op| shim::mark(&format!("confirmed {op}")));
                }
            }
            76..82 => {
                shim::mark("compact");
                let _ = db.try_compact();
            }
            82 | 83 => {
                shim::mark("purge");
                let _ = db.purge_deleted();
            }
            84 | 85 => {
                shim::mark("checkpoint");
                let _ = db.flush_checkpoint();
            }
            86..92 => {
                shim::mark(&format!("start {n} remember"));
                let branch = db.fork_memory_branch(agent(n), "b");
                let draft = ProvenanceDraft::new(TrustTier::VerifiedAgent, "rig");
                let put = db.put_memory_on_branch(branch, "s", &body(n), &[1.0, 0.0], &[], 1e-6, 1.0, 100.0, None, time, draft);
                if let Ok(merged) = put.and_then(|_| db.merge_memory_branch(branch)) {
                    let id = merged.merged_memory_ids[0].0;
                    shim::mark(&format!("id {n} {id}"));
                    shim::mark(&format!("confirmed {n}"));
                    memories.push((n, id));
                }
            }
            _ => {}
        }
        if let Some(Ok(token)) = token {
            if !session.lasting && rng.below(2) == 0 {
                if db.wait_durable(token).is_ok() {
                    shim::mark(&format!("confirmed {n}"));
                }
            } else {
                waiting.push(n);
            }
        }
        shim::PROGRESS.fetch_add(1, SeqCst);
        n += 1;
    }
    shim::mark("end");
    if session.clean_end {
        // Only this promises that there is parity for everything.
        let whole = db.sync_all().is_ok();
        if whole {
            waiting.drain(..).for_each(|op| shim::mark(&format!("confirmed {op}")));
        }
        drop(db);
        shim::mark(if whole { "whole" } else { "closed" });
    } else {
        std::mem::forget(db);
    }
}

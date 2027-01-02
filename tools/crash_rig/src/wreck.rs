//! Damage to the files of a store that was closed in order. Nothing in it is a crash: every save
//! was confirmed, and then the drive, a backup or a person spoiled a file.
//!
//! The store may open with everything in it, or refuse with an error and leave its files as they
//! are. Anything else is a finding: saves that are gone without a word, wrong values, a crash.

use std::collections::BTreeMap;
use std::path::Path;

use crate::model::list;
use crate::{Rng, in_child};
use crate::work::{Config, History};

const BLOCK: usize = 4096;

fn class(name: &str) -> String {
    crate::shim::class(name, "")
}

pub const WAYS: [&str; 7] = ["one bit", "one block", "two blocks", "zeroed block", "end cut off", "junk at the end", "file deleted"];

pub type Files = BTreeMap<String, Vec<u8>>;

pub fn read(dir: &Path) -> Files {
    let mut all = Vec::new();
    list(dir, dir, &mut all);
    all.into_iter().filter(|(_, is_dir)| !is_dir).map(|(p, _)| {
        let bytes = std::fs::read(dir.join(&p)).unwrap();
        (p, bytes)
    }).collect()
}

pub fn write(dir: &Path, files: &Files) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    for (name, bytes) in files {
        let at = dir.join(name);
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(at, bytes).unwrap();
    }
}

/// Spoils one file. Returns its kind, and where.
pub fn spoil(files: &mut Files, way: usize, rng: &mut Rng) -> Option<(String, String)> {
    // Each kind of file is as likely as any other, however many there are of it.
    let mut kinds: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, bytes) in files.iter() {
        if !bytes.is_empty() && !name.ends_with("kiban.lock") {
            kinds.entry(class(name)).or_default().push(name.clone());
        }
    }
    let kind = kinds.keys().nth(rng.below(kinds.len() as u64) as usize)?.clone();
    let names = &kinds[&kind];
    let name = names[rng.below(names.len() as u64) as usize].clone();
    let data = files.get_mut(&name).unwrap();
    let blocks = data.len().div_ceil(BLOCK);
    let n = if way == 2 { 2 } else { 1 };
    let first = rng.below((blocks - (n - 1).min(blocks - 1)) as u64) as usize;
    let range = first * BLOCK..((first + n) * BLOCK).min(data.len());
    let place = match way {
        0 => {
            let at = rng.below(data.len() as u64) as usize;
            data[at] ^= 1 << rng.below(8);
            format!("byte {at}")
        }
        1 | 2 => {
            let text = format!("bytes {range:?}");
            data[range].iter_mut().for_each(|b| *b = rng.next() as u8);
            text
        }
        3 => {
            let text = format!("bytes {range:?}");
            data[range].fill(0);
            text
        }
        4 => {
            let to = rng.below(data.len() as u64) as usize;
            data.truncate(to);
            format!("to {to} bytes")
        }
        5 => {
            let more = 1 + rng.below(2 * BLOCK as u64);
            data.extend((0..more).map(|_| rng.next() as u8));
            format!("{more} bytes")
        }
        _ => {
            files.remove(&name);
            String::new()
        }
    };
    Some((kind, format!("{name} {place}")))
}

pub enum Outcome {
    Whole,
    Refused,
    Bad(String),
}

pub fn judge(dir: &Path, says: &Path, err: &Path, history: &History, config: Config, before: &Files) -> Outcome {
    let _ = std::fs::remove_file(says);
    let end = in_child(err, 30, || {
        let result = history.check(dir, config, false, false);
        std::fs::write(says, result.err().unwrap_or("fine".into())).unwrap();
    });
    let said = std::fs::read_to_string(says).unwrap_or_default();
    match (end, said.as_str()) {
        (0, "fine") => Outcome::Whole,
        (0, said) if said.starts_with("CANNOT OPEN") => {
            let now = read(dir);
            match before.iter().find(|(name, bytes)| now.get(*name) != Some(bytes)) {
                // The checkpoint is a copy of the log. Dropping one that is no good loses nothing.
                Some((name, _)) if !name.contains(".ckpt") => Outcome::Bad(format!("REFUSED BUT CHANGED: {}", class(name))),
                _ => Outcome::Refused,
            }
        }
        (0, said) => Outcome::Bad(said.into()),
        (-14, _) => Outcome::Bad("HANG: while opening".into()),
        _ => {
            let err = std::fs::read_to_string(err).unwrap_or_default();
            let err: Vec<_> = err.lines().filter(|l| !l.trim().is_empty()).take(3).collect();
            Outcome::Bad(format!("CRASH: {}", err.join(" ").chars().take(200).collect::<String>()))
        }
    }
}

//! What the files look like to a process, and what the disk may have of them after a power cut.
//!
//! The disk promises what POSIX does and no more: the data of a file is safe once a sync of that
//! file returned, and its name once a sync of its directory did. Until then each 4 KiB page may be
//! there or not, or only some of its 512 byte sectors. Names change in the order of a journal.

use std::collections::BTreeMap;
use std::path::Path;

use crate::Rng;

const PAGE: u64 = 4096;

#[derive(Clone, Debug)]
pub enum Event {
    Create { path: String, ino: u64, dir: bool },
    Write { ino: u64, at: u64, data: Vec<u8> },
    Length { ino: u64, len: u64 },
    Grow { ino: u64, len: u64 },
    Hole { ino: u64, at: u64, len: u64 },
    Sync { ino: u64 },
    /// `direct` writes went past the memory of Linux. The drive may still have them, and the next
    /// sync can make them safe. Without it, Linux takes them for written and never tries again.
    SyncFailed { ino: u64, direct: bool },
    Forget { ino: u64, at: u64, len: u64 },
    SyncDir { path: String },
    Rename { from: String, to: String },
    Remove { path: String },
    /// A file that is there, and on the disk, when the log begins.
    Given { path: String, ino: u64, dir: bool, data: Vec<u8> },
    Mark(String),
    Seen(String),
}

impl Event {
    pub fn encode(&self) -> Vec<u8> {
        use Event::*;
        let none: &[u8] = &[];
        let (kind, a, b, c, one, two): (u8, u64, u64, u64, &[u8], &[u8]) = match self {
            Create { path, ino, dir } => (0, *ino, u64::from(*dir), 0, path.as_bytes(), none),
            Write { ino, at, data } => (1, *ino, *at, 0, data, none),
            Length { ino, len } => (2, *ino, *len, 0, none, none),
            Grow { ino, len } => (3, *ino, *len, 0, none, none),
            Hole { ino, at, len } => (4, *ino, *at, *len, none, none),
            Sync { ino } => (5, *ino, 0, 0, none, none),
            SyncFailed { ino, direct } => (6, *ino, u64::from(*direct), 0, none, none),
            Forget { ino, at, len } => (7, *ino, *at, *len, none, none),
            SyncDir { path } => (8, 0, 0, 0, path.as_bytes(), none),
            Rename { from, to } => (9, 0, 0, 0, from.as_bytes(), to.as_bytes()),
            Remove { path } => (10, 0, 0, 0, path.as_bytes(), none),
            Given { path, ino, dir, data } => (11, *ino, u64::from(*dir), 0, path.as_bytes(), data),
            Mark(text) => (12, 0, 0, 0, text.as_bytes(), none),
            Seen(text) => (13, 0, 0, 0, text.as_bytes(), none),
        };
        let mut out = vec![kind];
        for n in [a, b, c, one.len() as u64, two.len() as u64] {
            out.extend(n.to_le_bytes());
        }
        out.extend(one);
        out.extend(two);
        out
    }

    /// One line, without the data.
    pub fn brief(&self) -> String {
        match self {
            Self::Write { ino, at, data } => format!("Write {ino} at {at}, {} bytes, {}", data.len(), name_of(data)),
            Self::Given { path, ino, data, .. } => format!("Given {ino} {path}, {} bytes", data.len()),
            other => format!("{other:?}"),
        }
    }

    pub fn decode_all(bytes: &[u8], mut each: impl FnMut(usize, Event)) {
        use Event::*;
        let (mut at, mut i) = (0, 0);
        while at + 41 <= bytes.len() {
            let n = |k: usize| u64::from_le_bytes(bytes[at + 1 + 8 * k..][..8].try_into().unwrap());
            let (a, b, c, one, two) = (n(0), n(1), n(2), n(3) as usize, n(4) as usize);
            let kind = bytes[at];
            at += 41;
            let (one, two) = (&bytes[at..at + one], &bytes[at + one..at + one + two]);
            at += one.len() + two.len();
            let text = |b: &[u8]| String::from_utf8(b.to_vec()).unwrap();
            each(i, match kind {
                0 => Create { path: text(one), ino: a, dir: b == 1 },
                1 => Write { ino: a, at: b, data: one.to_vec() },
                2 => Length { ino: a, len: b },
                3 => Grow { ino: a, len: b },
                4 => Hole { ino: a, at: b, len: c },
                5 => Sync { ino: a },
                6 => SyncFailed { ino: a, direct: b == 1 },
                7 => Forget { ino: a, at: b, len: c },
                8 => SyncDir { path: text(one) },
                9 => Rename { from: text(one), to: text(two) },
                10 => Remove { path: text(one) },
                11 => Given { path: text(one), ino: a, dir: b == 1, data: two.to_vec() },
                12 => Mark(text(one)),
                13 => Seen(text(one)),
                _ => panic!("the log is damaged"),
            });
            i += 1;
        }
        assert_eq!(at, bytes.len(), "the log ends in the middle of an event");
    }
}

/// A short name for some bytes.
fn name_of(data: &[u8]) -> String {
    let sum = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    format!("{:08x}", sum >> 32)
}

#[derive(Clone)]
enum Change {
    /// Within one page.
    Write(u64, Vec<u8>),
    Length(u64),
    Grow(u64),
    Hole(u64, u64),
}

impl Change {
    fn apply(&self, file: &mut Vec<u8>) {
        match self {
            Self::Write(at, data) => {
                let (at, end) = (*at as usize, *at as usize + data.len());
                if file.len() < end {
                    file.resize(end, 0);
                }
                file[at..end].copy_from_slice(data);
            }
            Self::Length(len) => file.resize(*len as usize, 0),
            Self::Grow(len) => file.resize(file.len().max(*len as usize), 0),
            Self::Hole(at, len) => {
                let end = ((at + len) as usize).min(file.len());
                if let Some(hole) = file.get_mut(*at as usize..end) {
                    hole.fill(0);
                }
            }
        }
    }
}

#[derive(Clone, Default)]
pub struct Inode {
    pub dir: bool,
    /// What a process reads.
    pub cache: Vec<u8>,
    /// What is safe.
    disk: Vec<u8>,
    /// What the disk may or may not have as well.
    pending: Vec<Change>,
    pub failed: bool,
}

#[derive(Clone)]
enum Naming {
    Add(String, u64),
    Rename(String, String),
    Remove(String),
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(dir, _)| dir)
}

impl Naming {
    fn apply(&self, names: &mut BTreeMap<String, u64>) {
        match self {
            Self::Add(path, ino) => drop(names.insert(path.clone(), *ino)),
            Self::Remove(path) => drop(names.remove(path)),
            Self::Rename(from, to) => {
                let inside = format!("{from}/");
                let moved: Vec<_> = names.keys().filter(|p| *p == from || p.starts_with(&inside)).cloned().collect();
                for path in moved {
                    let ino = names.remove(&path).unwrap();
                    names.insert(format!("{to}{}", &path[from.len()..]), ino);
                }
            }
        }
    }

    fn concerns(&self, dir: &str) -> bool {
        match self {
            Self::Add(path, _) | Self::Remove(path) => parent(path) == dir,
            Self::Rename(from, to) => parent(from) == dir || parent(to) == dir,
        }
    }
}

/// How much of what is not safe a power cut leaves.
#[derive(Clone, Copy, Debug)]
pub enum Luck {
    Nothing,
    Everything,
    /// Each page for itself, and some of them torn.
    Dice,
    /// The data, but no new names.
    OnlyData,
    /// The names, but no new data.
    OnlyNames,
}

#[derive(Clone, Default)]
pub struct Model {
    pub inodes: BTreeMap<u64, Inode>,
    names: BTreeMap<String, u64>,
    safe_names: BTreeMap<String, u64>,
    namings: Vec<Naming>,
    events: u64,
}

impl Model {
    pub fn apply(&mut self, event: &Event) {
        self.events += 1;
        match event {
            Event::Given { path, ino, dir, data } => {
                self.inodes.insert(*ino, Inode { dir: *dir, cache: data.clone(), disk: data.clone(), ..Default::default() });
                self.names.insert(path.clone(), *ino);
                self.safe_names.insert(path.clone(), *ino);
            }
            Event::Create { path, ino, dir } => {
                self.inodes.insert(*ino, Inode { dir: *dir, ..Default::default() });
                self.naming(Naming::Add(path.clone(), *ino));
            }
            Event::Rename { from, to } => self.naming(Naming::Rename(from.clone(), to.clone())),
            Event::Remove { path } => self.naming(Naming::Remove(path.clone())),
            Event::SyncDir { path } => {
                let upto = self.namings.iter().rposition(|n| n.concerns(path)).map_or(0, |i| i + 1);
                for naming in self.namings.drain(..upto) {
                    naming.apply(&mut self.safe_names);
                }
            }
            Event::Write { ino, at, data } => {
                let (mut at, mut data) = (*at, &data[..]);
                while !data.is_empty() {
                    let n = ((PAGE - at % PAGE) as usize).min(data.len());
                    self.change(*ino, Change::Write(at, data[..n].to_vec()));
                    (at, data) = (at + n as u64, &data[n..]);
                }
            }
            Event::Length { ino, len } => self.change(*ino, Change::Length(*len)),
            Event::Grow { ino, len } => self.change(*ino, Change::Grow(*len)),
            Event::Hole { ino, at, len } => self.change(*ino, Change::Hole(*at, *len)),
            Event::Sync { ino } => {
                let file = self.inodes.get_mut(ino).unwrap();
                for change in file.pending.drain(..) {
                    change.apply(&mut file.disk);
                }
            }
            Event::SyncFailed { direct: true, .. } => {}
            Event::SyncFailed { ino, direct: false } => {
                // Some pages made it, the others never will. Who replays this log gets the same.
                let mut rng = Rng::new(self.events);
                let file = self.inodes.get_mut(ino).unwrap();
                file.failed = true;
                let few = rng.below(4);
                for change in file.pending.drain(..) {
                    if !matches!(change, Change::Write(..)) || rng.below(4) < few {
                        change.apply(&mut file.disk);
                    }
                }
            }
            Event::Forget { ino, at, len } => {
                let file = self.inodes.get_mut(ino).unwrap();
                let mut now = file.disk.clone();
                for change in &file.pending {
                    change.apply(&mut now);
                }
                // Length 0 means to the end. Only whole pages go.
                let from = at.next_multiple_of(PAGE) as usize;
                let to = if *len == 0 { usize::MAX } else { ((at + len) / PAGE * PAGE) as usize };
                now.resize(file.cache.len(), 0);
                let to = to.min(file.cache.len());
                if from < to {
                    file.cache[from..to].copy_from_slice(&now[from..to]);
                }
                if from == 0 && *len == 0 {
                    file.failed = false;
                }
            }
            Event::Mark(_) | Event::Seen(_) => {}
        }
    }

    fn change(&mut self, ino: u64, change: Change) {
        let file = self.inodes.get_mut(&ino).unwrap();
        change.apply(&mut file.cache);
        file.pending.push(change);
    }

    fn naming(&mut self, naming: Naming) {
        naming.apply(&mut self.names);
        self.namings.push(naming);
    }

    /// Files of which a process reads something that the disk does not have and never will.
    pub fn unsettled(&self) -> usize {
        self.names.values().filter(|ino| self.inodes[ino].failed).count()
    }

    /// What is not safe at this moment: changes to data, and to names.
    pub fn at_risk(&self) -> (usize, usize) {
        (self.inodes.values().map(|f| f.pending.len()).sum(), self.namings.len())
    }

    /// Makes `dir` what the next start after a power cut finds.
    pub fn cut(&self, dir: &Path, luck: Luck, rng: &mut Rng) {
        let mut names = self.safe_names.clone();
        let n = self.namings.len() as u64;
        let kept = match luck {
            Luck::Nothing | Luck::OnlyData => 0,
            Luck::Everything | Luck::OnlyNames => n,
            Luck::Dice => rng.below(n + 1),
        };
        for naming in &self.namings[..kept as usize] {
            naming.apply(&mut names);
        }
        self.build(dir, &names, |file| {
            let mut data = file.disk.clone();
            let share = rng.below(5);
            for change in &file.pending {
                match luck {
                    Luck::Nothing | Luck::OnlyNames => {}
                    Luck::Everything | Luck::OnlyData => change.apply(&mut data),
                    Luck::Dice => match change {
                        Change::Write(at, page) if rng.below(8) == 0 => {
                            // A torn page: some sectors are new.
                            let sectors = rng.next();
                            let mut from = 0;
                            while from < page.len() {
                                let n = (512 - (*at as usize + from) % 512).min(page.len() - from);
                                if sectors >> (((*at as usize + from) % 4096) / 512) & 1 == 1 {
                                    Change::Write(at + from as u64, page[from..from + n].to_vec()).apply(&mut data);
                                }
                                from += n;
                            }
                        }
                        _ if rng.below(4) < share => change.apply(&mut data),
                        _ => {}
                    },
                }
            }
            data
        });
    }

    fn build(&self, dir: &Path, names: &BTreeMap<String, u64>, mut data: impl FnMut(&Inode) -> Vec<u8>) {
        use std::os::unix::fs::FileExt;
        std::fs::create_dir_all(dir).unwrap();
        for (path, ino) in names {
            let (file, path) = (&self.inodes[ino], dir.join(path));
            // Its directory may not have made it.
            if !path.parent().unwrap().is_dir() {
                continue;
            }
            if file.dir {
                std::fs::create_dir(&path).unwrap();
                continue;
            }
            let data = data(file);
            let out = std::fs::File::create(&path).unwrap();
            out.set_len(data.len() as u64).unwrap();
            for (i, page) in data.chunks(PAGE as usize).enumerate() {
                if page.iter().any(|&b| b != 0) {
                    out.write_all_at(page, i as u64 * PAGE).unwrap();
                }
            }
        }
    }

    /// Whether any current name still points at `ino`.
    pub fn holds_inode(&self, ino: u64) -> bool {
        self.names.values().any(|&i| i == ino)
    }

    /// Whether `dir` is what the log says it is. If not, the engine changed a file in a way that the
    /// rig did not see, and nothing that the rig says can be trusted.
    pub fn explains(&self, dir: &Path) -> Result<(), String> {        let mut real = Vec::new();
        list(dir, dir, &mut real);
        let here: Vec<_> = self.names.keys().cloned().collect();
        let mut there: Vec<_> = real.iter().map(|(path, _)| path.clone()).collect();
        there.sort();
        if here != there {
            return Err(format!("the log has {here:?}, the directory {there:?}"));
        }
        for (path, is_dir) in real {
            let file = &self.inodes[&self.names[&path]];
            if !is_dir && std::fs::read(dir.join(&path)).unwrap() != file.cache {
                return Err(format!("{path} is not what the log says"));
            }
        }
        Ok(())
    }
}

pub fn list(root: &Path, dir: &Path, out: &mut Vec<(String, bool)>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        out.push((path.strip_prefix(root).unwrap().to_str().unwrap().into(), path.is_dir()));
        if path.is_dir() {
            list(root, &path, out);
        }
    }
}

/// A log that begins with the files of `dir`, all of them safe.
pub fn given(dir: &Path) -> Vec<u8> {
    use std::os::unix::fs::MetadataExt;
    let mut files = Vec::new();
    list(dir, dir, &mut files);
    let mut log = Vec::new();
    for (path, is_dir) in files {
        let full = dir.join(&path);
        let ino = std::fs::metadata(&full).unwrap().ino();
        let data = if is_dir { Vec::new() } else { std::fs::read(&full).unwrap() };
        log.extend(Event::Given { path, ino, dir: is_dir, data }.encode());
    }
    log
}

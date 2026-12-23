//! Stands in for `hot` where `kiban-pocket` does not exist: it can never be opened.

use super::tiered::PocketL0Config;
use crate::wal::DurabilityToken;
use std::convert::Infallible;
use std::io;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Found {
    Live,
    Buried,
    Absent,
}
pub(super) type Entry = (Vec<u8>, Option<Vec<u8>>);
#[derive(Default)]
pub(super) struct Entries;
#[allow(unused_variables)]
impl Entries {
    pub fn push(&mut self, key: &[u8], value: Option<&[u8]>) {}
    pub fn len(&self) -> usize {
        0
    }
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], Option<&[u8]>)> {
        std::iter::empty()
    }
}
#[derive(Clone, Debug, Default)]
pub(super) struct Batch;
impl Batch {
    pub fn len(&self) -> usize {
        0
    }
    pub fn found(&self, _: usize) -> Found {
        Found::Absent
    }
    pub fn get(&self, _: usize) -> Option<&[u8]> {
        None
    }
}
pub(super) struct Hot(Infallible);
#[allow(unused_variables)]
impl Hot {
    pub fn open(dir: &Path, cfg: &PocketL0Config) -> io::Result<Self> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "the pocket L0 tier needs x86-64 Linux"))
    }
    pub fn usage(&self) -> f64 {
        match self.0 {}
    }
    pub fn memory(&self) -> u64 {
        match self.0 {}
    }
    pub fn put(&self, key: &[u8], value: &[u8]) -> io::Result<DurabilityToken> {
        match self.0 {}
    }
    pub fn bury(&self, key: &[u8]) -> io::Result<DurabilityToken> {
        match self.0 {}
    }
    pub fn put_batch(&self, pairs: &[(&[u8], &[u8])]) -> io::Result<DurabilityToken> {
        match self.0 {}
    }
    pub fn find(&self, key: &[u8], out: &mut Vec<u8>) -> Found {
        match self.0 {}
    }
    pub fn find_batch(&self, keys: &[&[u8]], out: &mut Batch) {
        match self.0 {}
    }
    pub fn keys_from(&self, start: &[u8], end: Option<&[u8]>, max: usize, out: &mut Vec<Vec<u8>>) -> bool {
        match self.0 {}
    }
    pub fn collect_if(&self, keep: impl FnMut(&[u8]) -> bool) -> Vec<Entry> {
        match self.0 {}
    }
    pub fn wait_durable(&self, epoch: u64) -> io::Result<()> {
        match self.0 {}
    }
    pub fn sync(&self) -> io::Result<()> {
        match self.0 {}
    }
    pub fn durable(&self) -> u64 {
        match self.0 {}
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DiskStats {
    pub runs: usize,
    pub entries: u64,
    pub bytes: u64,
    pub memory_bytes: u64,
}
pub(super) struct Disk(Infallible);
#[allow(unused_variables)]
impl Disk {
    pub fn add(&self, entries: &Entries, oldest: bool, written: impl FnOnce()) -> io::Result<()> {
        match self.0 {}
    }
    pub fn find(&self, key: &[u8], out: &mut Vec<u8>) -> Found {
        match self.0 {}
    }
    pub fn get_batch(&self, keys: &[&[u8]]) -> Vec<Option<Vec<u8>>> {
        match self.0 {}
    }
    pub fn range(&self, start: &[u8], end: Option<&[u8]>, most: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        match self.0 {}
    }
    pub fn each(&self, f: impl FnMut(&[u8], &[u8])) {
        match self.0 {}
    }
}

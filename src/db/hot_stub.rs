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
#[derive(Clone, Debug, Default)]
pub(super) struct Batch;
impl Batch {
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

//! Data that would otherwise be in RAM, in a file without a name. All of it is also in the log, so
//! nothing here is ever synced, and the file is gone with the process, however that ends.
//!
//! The kernel keeps what is used often in its page cache, and can take that back at any time.
//! Whatever can't be written stays in RAM: a full disk costs memory, not data.

use std::borrow::Cow;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use crate::simd::vector::batch_dot_f16_f32_indexed;
use crate::wal::backend::clear_range;

/// A multiple of the page size everywhere.
const ALIGN: usize = 64 * 1024;

#[derive(Debug)]
pub(crate) struct Scratch {
    file: File,
    /// Where the next region goes. Freed ones are holes in the file and not used again, so a new
    /// region is all zeros.
    end: Mutex<u64>,
    /// How often something was read through a mapping.
    reads: AtomicUsize,
    /// The free part of the region that texts go to.
    texts: Mutex<std::ops::Range<u64>>,
}

impl Scratch {
    /// A read maps the pages around it as well, 64 KiB on Linux, so this many take 4 MiB.
    const READS: usize = 64;

    /// Counts a read. Whether it is time to let go of what was read.
    pub(crate) fn has_read_much(&self) -> bool {
        self.reads.fetch_add(1, Relaxed) % Self::READS == Self::READS - 1
    }

    pub(crate) fn create(dir: &Path) -> io::Result<Arc<Self>> {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let name = format!(".kiban-scratch-{}-{}", std::process::id(), COUNT.fetch_add(1, Relaxed));
        let path = dir.join(name);
        // One left by a crash right here is empty.
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path)?;
        std::fs::remove_file(&path)?;
        Ok(Arc::new(Self { file, end: Mutex::new(0), reads: AtomicUsize::new(0), texts: Mutex::default() }))
    }

    fn reserve(&self, len: usize) -> io::Result<u64> {
        let mut end = self.end.lock().unwrap();
        let at = *end;
        let next = at + len.next_multiple_of(ALIGN) as u64;
        self.file.set_len(next)?;
        *end = next;
        Ok(at)
    }

    fn add_text(&self, text: &str) -> io::Result<u64> {
        let mut free = self.texts.lock().unwrap();
        let len = text.len() as u64;
        if free.end - free.start < len {
            let room = text.len().max(1 << 20);
            let at = self.reserve(room)?;
            *free = at..at + room as u64;
        }
        self.file.write_all_at(text.as_bytes(), free.start)?;
        free.start += len;
        Ok(free.start - len)
    }

    fn free(&self, at: u64, len: usize) {
        let _ = clear_range(&self.file, at, at + len.next_multiple_of(ALIGN) as u64);
    }
}

/// A part of the file to read through memory. Writes go through the file: running out of space is
/// an error there, and would kill the process if it happened in a mapping.
#[derive(Debug)]
struct Region {
    scratch: Arc<Scratch>,
    at: u64,
    cap: usize,
    map: *const u8,
    /// Whether some of it may be in RAM through the mapping.
    read: AtomicBool,
}

// SAFETY: the mapping is only read, and only its owner can write to the file below it.
unsafe impl Send for Region {}
unsafe impl Sync for Region {}

impl Region {
    fn new(scratch: &Arc<Scratch>, cap: usize) -> io::Result<Self> {
        let cap = cap.next_multiple_of(ALIGN);
        let at = scratch.reserve(cap)?;
        let fd = scratch.file.as_raw_fd();
        // SAFETY: maps a part of an open file at an address the kernel picks.
        let map = unsafe {
            libc::mmap(std::ptr::null_mut(), cap, libc::PROT_READ, libc::MAP_SHARED, fd, at as libc::off_t)
        };
        if map == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { scratch: Arc::clone(scratch), at, cap, map: map.cast(), read: AtomicBool::new(false) })
    }

    /// Takes the pages out of this process. They stay in the page cache.
    fn let_go(&self) {
        if !self.read.swap(false, Relaxed) {
            return;
        }
        // SAFETY: it is our own mapping. As it is of a file, reading it again brings the pages back.
        unsafe { libc::madvise(self.map.cast_mut().cast(), self.cap, libc::MADV_DONTNEED) };
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: nothing borrows from the mapping any more.
        unsafe { libc::munmap(self.map.cast_mut().cast(), self.cap) };
        self.scratch.free(self.at, self.cap);
    }
}

/// The bytes of an arena, in RAM or in a [`Scratch`] file.
#[derive(Debug)]
pub(crate) enum Bytes {
    Ram(Vec<u8>),
    #[allow(private_interfaces)]
    Disk(Region, usize),
}

impl Default for Bytes {
    fn default() -> Self {
        Self::Ram(Vec::new())
    }
}

/// The copy is in RAM.
impl Clone for Bytes {
    fn clone(&self) -> Self {
        Self::Ram(self.to_vec())
    }
}

impl std::ops::Deref for Bytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Ram(data) => data,
            // SAFETY: `len` never goes past the end of the mapping, and nothing writes to the file
            // below it while `self` is borrowed.
            Self::Disk(region, len) => {
                if !region.read.load(Relaxed) {
                    region.read.store(true, Relaxed);
                }
                unsafe { std::slice::from_raw_parts(region.map, *len) }
            }
        }
    }
}

impl Bytes {
    pub(crate) fn with_capacity(cap: usize, scratch: Option<&Arc<Scratch>>) -> Self {
        match scratch.and_then(|s| Region::new(s, cap).ok()) {
            Some(region) => Self::Disk(region, 0),
            None => Self::Ram(Vec::with_capacity(cap)),
        }
    }

    /// Adds zeros up to `len`, if it is not that long yet.
    pub(crate) fn grow(&mut self, len: usize) {
        match self {
            _ if len <= self.len() => {}
            Self::Ram(data) => data.resize(len, 0),
            Self::Disk(region, n) if len <= region.cap => *n = len,
            Self::Disk(region, _) => {
                let bigger = Region::new(&region.scratch, len.max(region.cap * 2));
                let moved = bigger.and_then(|r| r.scratch.file.write_all_at(self, r.at).map(|()| r));
                match moved {
                    Ok(region) => *self = Self::Disk(region, len),
                    Err(_) => self.in_ram().resize(len, 0),
                }
            }
        }
    }

    /// Writes over what is at `at`.
    pub(crate) fn put(&mut self, at: usize, new: &[u8]) {
        let end = at + new.len();
        assert!(end <= self.len(), "write past the end of an arena");
        if let Self::Disk(region, _) = self
            && region.scratch.file.write_all_at(new, region.at + at as u64).is_ok()
        {
            return;
        }
        self.in_ram()[at..end].copy_from_slice(new);
    }

    /// Adds a record with `pad` zeros after it.
    #[inline]
    pub(crate) fn append(&mut self, header: &[u8], value: &[u8], pad: usize) {
        if let Self::Ram(data) = self {
            data.reserve(header.len() + value.len() + pad);
            data.extend_from_slice(header);
            data.extend_from_slice(value);
            data.resize(data.len() + pad, 0);
            return;
        }
        let at = self.len();
        self.grow(at + header.len() + value.len() + pad);
        self.put_record(at, header, value);
    }

    /// Writes a record over what is at `at`.
    pub(crate) fn put_record(&mut self, at: usize, header: &[u8], value: &[u8]) {
        if let Self::Disk(..) = self {
            return self.put(at, &[header, value].concat());
        }
        self.put(at, header);
        self.put(at + header.len(), value);
    }

    fn in_ram(&mut self) -> &mut Vec<u8> {
        if let Self::Disk(..) = self {
            *self = Self::Ram(self.to_vec());
        }
        match self {
            Self::Ram(data) => data,
            Self::Disk(..) => unreachable!(),
        }
    }

    pub(crate) fn let_go(&self) {
        if let Self::Disk(region, _) = self {
            region.let_go();
        }
    }
}

/// A text that is hardly ever read, in RAM or in a [`Scratch`] file.
#[derive(Clone, Debug)]
pub(crate) enum Text {
    Ram(Box<str>),
    #[allow(private_interfaces)]
    Disk(Arc<Scratch>, u64, u32),
}

impl Text {
    pub(crate) fn new(text: &str, scratch: Option<&Arc<Scratch>>) -> Self {
        if let Some(scratch) = scratch
            && let Ok(len) = u32::try_from(text.len())
            && len > 0
            && let Ok(at) = scratch.add_text(text)
        {
            return Self::Disk(Arc::clone(scratch), at, len);
        }
        Self::Ram(text.into())
    }

    /// Empty if it can't be read.
    pub(crate) fn get(&self) -> Cow<'_, str> {
        match self {
            Self::Ram(text) => Cow::Borrowed(text),
            Self::Disk(scratch, at, len) => {
                let mut text = vec![0; *len as usize];
                let read = scratch.file.read_exact_at(&mut text, *at).ok();
                Cow::Owned(read.and_then(|()| String::from_utf8(text).ok()).unwrap_or_default())
            }
        }
    }

    /// Overwrites it as well.
    pub(crate) fn erase(&mut self) {
        if let Self::Disk(scratch, at, len) = self {
            let _ = scratch.file.write_all_at(&vec![0; *len as usize], *at);
        }
        *self = Self::Ram(Box::default());
    }
}

/// Rows of `dim` f16 numbers. All in RAM, or only the newest and those that could not be written.
#[derive(Debug, Default)]
pub(crate) struct Rows {
    dim: usize,
    scratch: Option<Arc<Scratch>>,
    /// Full chunks of `per_chunk` rows each, empty without a scratch file.
    chunks: Vec<Chunk>,
    per_chunk: usize,
    /// The rows after those.
    ram: Vec<u16>,
}

#[derive(Debug)]
enum Chunk {
    Ram(Box<[u16]>),
    Disk(u64),
}

const CHUNK_BYTES: usize = 1 << 20;

fn as_bytes(row: &[u16]) -> &[u8] {
    // SAFETY: any `u16` is two valid bytes.
    unsafe { std::slice::from_raw_parts(row.as_ptr().cast(), size_of_val(row)) }
}

fn as_bytes_mut(row: &mut [u16]) -> &mut [u8] {
    // SAFETY: any two bytes are a valid `u16`.
    unsafe { std::slice::from_raw_parts_mut(row.as_mut_ptr().cast(), size_of_val(row)) }
}

impl Rows {
    pub(crate) fn new(dim: usize, scratch: Option<Arc<Scratch>>) -> Self {
        let per_chunk = (CHUNK_BYTES / (2 * dim.max(1))).max(1);
        Self { dim, scratch, chunks: Vec::new(), per_chunk, ram: Vec::new() }
    }

    pub(crate) fn scratch(&self) -> Option<&Arc<Scratch>> {
        self.scratch.as_ref()
    }

    pub(crate) fn len(&self) -> usize {
        self.chunks.len() * self.per_chunk + self.ram.len().checked_div(self.dim).unwrap_or(0)
    }

    pub(crate) fn ram_bytes(&self) -> usize {
        let in_ram = self.chunks.iter().filter(|c| matches!(c, Chunk::Ram(_))).count();
        2 * (self.ram.len() + in_ram * self.per_chunk * self.dim)
    }

    /// Adds a row of zeros and lets `fill` write it.
    pub(crate) fn push(&mut self, fill: impl FnOnce(&mut [u16])) {
        let start = self.ram.len();
        self.ram.resize(start + self.dim, 0);
        fill(&mut self.ram[start..]);
        if let Some(scratch) = &self.scratch
            && self.ram.len() == self.per_chunk * self.dim
        {
            let written = scratch.reserve(2 * self.ram.len()).and_then(|at| {
                scratch.file.write_all_at(as_bytes(&self.ram), at).map(|()| Chunk::Disk(at))
            });
            self.chunks.push(written.unwrap_or_else(|_| Chunk::Ram(self.ram.as_slice().into())));
            self.ram.clear();
        }
    }

    /// The row in RAM, or where it is in the file.
    fn find(&self, row: usize) -> Result<&[u16], u64> {
        let (chunk, row) = (row / self.per_chunk, row % self.per_chunk);
        match self.chunks.get(chunk) {
            Some(Chunk::Disk(at)) => Err(at + (2 * row * self.dim) as u64),
            Some(Chunk::Ram(rows)) => Ok(&rows[row * self.dim..][..self.dim]),
            None => {
                let row = (chunk - self.chunks.len()) * self.per_chunk + row;
                Ok(&self.ram[row * self.dim..][..self.dim])
            }
        }
    }

    /// `buf` is only for a row that is not in RAM. One that can't be read is all zeros.
    pub(crate) fn row<'a>(&'a self, row: usize, buf: &'a mut Vec<u16>) -> &'a [u16] {
        self.find(row).unwrap_or_else(|at| {
            buf.resize(self.dim, 0);
            self.read(at, buf);
            buf
        })
    }

    fn read(&self, at: u64, into: &mut [u16]) {
        let file = &self.scratch.as_ref().expect("a chunk in a file").file;
        if file.read_exact_at(as_bytes_mut(into), at).is_err() {
            into.fill(0);
        }
    }

    pub(crate) fn zero(&mut self, row: usize) {
        let (chunk, start) = (row / self.per_chunk, row % self.per_chunk * self.dim);
        let of_ram = (chunk.saturating_sub(self.chunks.len())) * self.per_chunk * self.dim + start;
        match self.chunks.get_mut(chunk) {
            Some(Chunk::Disk(at)) => {
                let file = &self.scratch.as_ref().expect("a chunk in a file").file;
                let _ = file.write_all_at(&vec![0; 2 * self.dim], *at + 2 * start as u64);
            }
            Some(Chunk::Ram(rows)) => rows[start..start + self.dim].fill(0),
            None => self.ram[of_ram..of_ram + self.dim].fill(0),
        }
    }

    /// All rows from the first one on, if they are in RAM.
    pub(crate) fn flat(&self) -> Option<&[u16]> {
        self.chunks.is_empty().then_some(&self.ram)
    }

    /// The dot products of some rows with `q`.
    pub(crate) fn dots(&self, rows: &[u32], q: &[f32], out: &mut [f32]) {
        if let Some(flat) = self.flat() {
            return batch_dot_f16_f32_indexed(flat, self.dim, rows, q, out);
        }
        const AT_ONCE: usize = 64;
        let mut buf = vec![0u16; AT_ONCE.min(rows.len()) * self.dim];
        let mine: [u32; AT_ONCE] = std::array::from_fn(|i| i as u32);
        for (rows, out) in rows.chunks(AT_ONCE).zip(out.chunks_mut(AT_ONCE)) {
            for (&row, to) in rows.iter().zip(buf.chunks_exact_mut(self.dim)) {
                match self.find(row as usize) {
                    Ok(from) => to.copy_from_slice(from),
                    Err(at) => self.read(at, to),
                }
            }
            batch_dot_f16_f32_indexed(&buf, self.dim, &mine[..rows.len()], q, out);
        }
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        let Some(scratch) = &self.scratch else { return };
        for chunk in &self.chunks {
            if let Chunk::Disk(at) = chunk {
                scratch.free(*at, 2 * self.per_chunk * self.dim);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch() -> Arc<Scratch> {
        Scratch::create(&std::env::temp_dir()).unwrap()
    }

    /// A file that takes no more writes, like one on a full disk.
    fn full() -> Arc<Scratch> {
        Arc::new(Scratch { file: File::open("/dev/null").unwrap(), end: Mutex::new(0), reads: AtomicUsize::new(0), texts: Mutex::default() })
    }

    #[test]
    fn bytes_on_disk_are_like_bytes_in_ram() {
        let scratch = scratch();
        let mut ram = Bytes::with_capacity(ALIGN, None);
        let mut disk = Bytes::with_capacity(ALIGN, Some(&scratch));
        assert!(matches!(disk, Bytes::Disk(..)));
        for i in 0..2000usize {
            let value = vec![i as u8; i % 301];
            for b in [&mut ram, &mut disk] {
                b.append(&[7; 28], &value, i % 16);
                b.put(i * 3, &[i as u8; 5]);
            }
            if i % 500 == 0 {
                disk.let_go();
            }
        }
        for b in [&mut ram, &mut disk] {
            b.grow(b.len() + 3 * ALIGN);
        }
        assert!(matches!(disk, Bytes::Disk(..)));
        assert!(*ram == *disk);
        let copy = disk.clone();
        // The disk is full from here on.
        if let Bytes::Disk(region, _) = &mut disk {
            region.scratch = full();
        }
        disk.append(b"head", b"value", 3);
        assert!(matches!(disk, Bytes::Ram(..)));
        assert!(disk[..copy.len()] == *copy && disk[copy.len()..] == *b"headvalue\0\0\0");
    }

    #[test]
    fn rows_on_disk_are_like_rows_in_ram() {
        const DIM: usize = 5000;
        let mut ram = Rows::new(DIM, None);
        let mut disk = Rows::new(DIM, Some(scratch()));
        for i in 0..500usize {
            for rows in [&mut ram, &mut disk] {
                rows.push(|row| row.iter_mut().enumerate().for_each(|(j, x)| *x = (i * j % 15000) as u16));
            }
        }
        assert_eq!((ram.len(), disk.len()), (500, 500));
        assert!(disk.ram_bytes() < 2 * CHUNK_BYTES && disk.flat().is_none());
        for row in [3, 104, 499] {
            ram.zero(row);
            disk.zero(row);
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for i in 0..500 {
            assert!(ram.row(i, &mut a) == disk.row(i, &mut b), "row {i}");
        }
        let q: Vec<f32> = (0..DIM).map(|i| i as f32 / 100.0).collect();
        let rows: Vec<u32> = (0..500).rev().step_by(3).collect();
        let (mut a, mut b) = (vec![0.0; rows.len()], vec![0.0; rows.len()]);
        ram.dots(&rows, &q, &mut a);
        disk.dots(&rows, &q, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn texts_on_disk_are_like_texts_in_ram() {
        let scratch = scratch();
        let texts: Vec<String> = (0..300).map(|i| "äb".repeat(i * i / 9)).collect();
        let mut kept: Vec<Text> = texts.iter().map(|t| Text::new(t, Some(&scratch))).collect();
        assert!(matches!(kept[299], Text::Disk(..)));
        kept[299].erase();
        kept.push(Text::new("no room", Some(&full())));
        assert!(matches!(kept[300], Text::Ram(..)));
        assert!(kept[..299].iter().zip(&texts).all(|(a, b)| a.get() == *b));
        assert_eq!((&*kept[299].get(), &*kept[300].get()), ("", "no room"));
    }

    #[test]
    fn rows_that_cannot_be_written_stay_in_ram() {
        let mut rows = Rows::new(5000, Some(full()));
        (0..250u16).for_each(|i| rows.push(|row| row.fill(i)));
        assert_eq!(rows.chunks.len(), 2);
        rows.zero(7);
        let mut buf = Vec::new();
        for i in 0..250u16 {
            let want = if i == 7 { 0 } else { i };
            assert!(rows.row(i.into(), &mut buf).iter().all(|&x| x == want));
        }
    }
}

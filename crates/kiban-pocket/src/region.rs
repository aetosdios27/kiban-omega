//! Anonymous memory mappings: zeroed, lazily backed, optionally huge-paged.
use std::io;
use std::sync::Mutex;

pub struct Region {
    ptr: *mut u8,
    len: usize,
}
// SAFETY: a plain memory range; all synchronisation is the users' business.
unsafe impl Send for Region {}
unsafe impl Sync for Region {}

impl Region {
    pub fn new(len: usize, huge: bool) -> io::Result<Self> {
        const HUGE: usize = 2 << 20;
        let len = len.next_multiple_of(HUGE);
        // SAFETY: fresh anonymous mapping; over-allocate then trim to 2 MiB alignment.
        unsafe {
            let raw = libc::mmap(
                std::ptr::null_mut(),
                len + HUGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            if raw == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let base = raw as usize;
            let start = base.next_multiple_of(HUGE);
            if start > base {
                libc::munmap(raw, start - base);
            }
            let tail = base + HUGE - start;
            if tail > 0 {
                libc::munmap((start + len) as *mut _, tail);
            }
            let advice = if huge { libc::MADV_HUGEPAGE } else { libc::MADV_NOHUGEPAGE };
            libc::madvise(start as *mut _, len, advice);
            Ok(Self { ptr: start as *mut u8, len })
        }
    }
    #[inline(always)]
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
}
impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: exactly the range kept by `new`.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

/// Table memory. A retired range gives its pages back to the kernel but stays
/// *mapped* until the engine goes away: a `get` that never announced itself may
/// still be reading it, and will notice afterwards that the table has changed.
#[derive(Default)]
pub struct Pool(Mutex<(Vec<Region>, Vec<usize>)>);

impl Pool {
    /// Zeroed memory of at least `len` bytes.
    pub fn take(&self, len: usize, huge: bool) -> io::Result<*mut u8> {
        let mut g = self.0.lock().unwrap();
        let (all, free) = &mut *g;
        if let Some(i) = free.iter().position(|&i| all[i].len() == len.next_multiple_of(2 << 20)) {
            return Ok(all[free.swap_remove(i)].ptr());
        }
        all.push(Region::new(len, huge)?);
        Ok(all.last().unwrap().ptr())
    }
    pub fn give(&self, ptr: *mut u8) {
        let mut g = self.0.lock().unwrap();
        let (all, free) = &mut *g;
        let i = all.iter().position(|r| r.ptr() == ptr).expect("a pool region");
        // SAFETY: our own private mapping; DONTNEED makes it read as zeros again.
        let r = unsafe { libc::madvise(ptr.cast(), all[i].len(), libc::MADV_DONTNEED) };
        assert_eq!(r, 0, "madvise");
        free.push(i);
    }
}

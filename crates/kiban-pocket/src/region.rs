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

/// Types of which any bytes are a value, zeros included.
///
/// # Safety
/// Just that, and no padding.
pub unsafe trait Plain: Copy + 'static {}
// SAFETY: integers.
unsafe impl Plain for u8 {}
unsafe impl Plain for u64 {}

/// A `Vec` in a mapping of its own, for what is large and does not live long: freeing it
/// gives the memory back at once, where a heap would keep the hole. Growing copies nothing,
/// and room not used yet costs nothing.
pub struct Big<T: Plain = u8> {
    ptr: *mut T,
    len: usize,
    room: usize,
}
// SAFETY: it owns its memory like a `Vec`.
unsafe impl<T: Plain + Send> Send for Big<T> {}
unsafe impl<T: Plain + Sync> Sync for Big<T> {}
impl<T: Plain> Default for Big<T> {
    fn default() -> Self {
        Self { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0, room: 0 }
    }
}
impl<T: Plain> Big<T> {
    pub fn zeroed(len: usize) -> Self {
        let mut b = Self::default();
        b.reserve(len);
        b.len = len;
        b
    }
    #[inline(always)]
    pub fn reserve(&mut self, more: usize) {
        if more > self.room - self.len {
            self.grow(more);
        }
    }
    #[cold]
    #[inline(never)]
    fn grow(&mut self, more: usize) {
        const { assert!(align_of::<T>() <= 4096 && size_of::<T>() > 0) };
        let need = self.len.checked_add(more).and_then(|n| n.checked_mul(size_of::<T>())).expect("too large");
        let old = self.room * size_of::<T>();
        // Whole pages, and whole elements.
        let unit = 4096 * size_of::<T>();
        let new = need.max(2 * old).max(64 << 10).next_multiple_of(unit);
        // SAFETY: a new private mapping, or our own moved.
        let p = unsafe {
            if old == 0 {
                let (prot, flags) = (libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS);
                libc::mmap(std::ptr::null_mut(), new, prot, flags, -1, 0)
            } else {
                libc::mremap(self.ptr.cast(), old, new, libc::MREMAP_MAYMOVE)
            }
        };
        if p == libc::MAP_FAILED {
            std::alloc::handle_alloc_error(std::alloc::Layout::array::<u8>(new).unwrap());
        }
        (self.ptr, self.room) = (p.cast(), new / size_of::<T>());
    }
    #[inline]
    pub fn push(&mut self, x: T) {
        self.reserve(1);
        // SAFETY: there is room.
        unsafe { self.ptr.add(self.len).write(x) };
        self.len += 1;
    }
    #[inline]
    pub fn extend_from_slice(&mut self, b: &[T]) {
        self.reserve(b.len());
        // SAFETY: there is room, and `b` cannot be inside of it.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), self.ptr.add(self.len), b.len()) };
        self.len += b.len();
    }
    /// What is new has unspecified content: zeros, or what was there before.
    #[inline]
    pub fn set_len(&mut self, len: usize) {
        self.reserve(len.saturating_sub(self.len));
        self.len = len;
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn capacity(&self) -> usize {
        self.room
    }
}
impl<T: Plain> std::ops::Deref for Big<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: that much is initialised, if only with zeros.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl<T: Plain> std::ops::DerefMut for Big<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl<T: Plain> Drop for Big<T> {
    fn drop(&mut self) {
        if self.room > 0 {
            // SAFETY: our own mapping.
            unsafe { libc::munmap(self.ptr.cast(), self.room * size_of::<T>()) };
        }
    }
}

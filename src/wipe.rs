//! Overwrites memory that held parts of secrets before the allocator gets it back.
//!
//! A plain `fill(0)` right before a `drop` is a dead store, which the compiler may leave out. A
//! fence does not change that for memory whose address never left the function. Volatile writes
//! always happen.

use std::sync::atomic::{Ordering, compiler_fence};

/// A type that may be wiped.
///
/// # Safety
/// A value with all bytes zero has to be valid.
pub(crate) unsafe trait Wipe: Copy {}

// SAFETY: 0 is a value of every integer type.
unsafe impl Wipe for u8 {}
// SAFETY: as above.
unsafe impl Wipe for u32 {}
// SAFETY: as above.
unsafe impl Wipe for u64 {}

/// Zeroes all of the memory `values` owns, also what is not in use, where removed elements can be.
pub(crate) fn wipe_vec<T: Wipe>(values: &mut Vec<T>) {
    let bytes = values.capacity() * size_of::<T>();
    // SAFETY: the vector owns this memory, and zeros are valid for the elements in it.
    unsafe { zero(values.as_mut_ptr().cast(), bytes) }
}

/// Zeroes the text and drops it.
pub(crate) fn wipe_string(text: String) {
    wipe_vec(&mut text.into_bytes());
}

/// # Safety
/// `start` has to be valid for writes of `len` bytes, and they may all become zero.
unsafe fn zero(start: *mut u8, len: usize) {
    let words = start.align_offset(align_of::<u64>()).min(len);
    let tail = words + (len - words) / size_of::<u64>() * size_of::<u64>();
    // SAFETY: every write lies within `len`, and those of words start at a multiple of eight.
    unsafe {
        for at in (0..words).chain(tail..len) {
            start.add(at).write_volatile(0);
        }
        for at in (words..tail).step_by(size_of::<u64>()) {
            start.add(at).cast::<u64>().write_volatile(0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exactly_the_given_bytes_are_zeroed() {
        for start in 0..9 {
            for len in 0..40 {
                let mut bytes = [0xA5_u8; 64];
                // SAFETY: at most 9 + 40 of the 64 bytes.
                unsafe { zero(bytes.as_mut_ptr().add(start), len) };
                for (at, &byte) in bytes.iter().enumerate() {
                    let wiped = (start..start + len).contains(&at);
                    assert_eq!(byte == 0, wiped, "{start} {len} {at}");
                }
            }
        }
    }

    #[test]
    fn removed_elements_are_wiped_too() {
        let mut values = vec![7_u32; 100];
        values.truncate(3);
        wipe_vec(&mut values);
        assert_eq!(values, [0; 3]);
        // SAFETY: `vec!` initialized all 100, and `truncate` keeps the memory.
        unsafe { values.set_len(100) };
        assert_eq!(values, [0; 100]);
    }
}

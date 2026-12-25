//! Finds the few high scores among many.

/// Adds the places of everything in `at` that is at least `min` to `found`, but only those that
/// are true in `seen` if there is one.
///
/// Many are, in no order a CPU could guess. So nothing here depends on the answer but how far the
/// end of `found` moves: what does not count is written down too, and the next goes over it.
pub(crate) fn find_at_least(at: &[f32], min: f32, seen: Option<&[bool]>, found: &mut Vec<u32>) {
    assert!(seen.is_none_or(|s| s.len() >= at.len()) && at.len() <= u32::MAX as usize);
    found.reserve(at.len() + 8);
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is there, `seen` is long enough and `found` has room.
        done = unsafe { find_at_least_avx2(at, min, seen, found) };
    }
    let mut end = found.len();
    for (i, &x) in at.iter().enumerate().skip(done) {
        // SAFETY: at most one per place so far, and there was room for all.
        unsafe { found.as_mut_ptr().add(end).write(i as u32) };
        end += usize::from((x >= min) & seen.is_none_or(|s| s[i]));
    }
    // SAFETY: everything before `end` was written.
    unsafe { found.set_len(end) };
}

/// Does all of `find_at_least` but the last few places, and returns how many it did.
///
/// # Safety
/// `seen` is as long as `at`, and `found` has room for as many as `at` has and 8 more.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn find_at_least_avx2(
    at: &[f32],
    min: f32,
    seen: Option<&[bool]>,
    found: &mut Vec<u32>,
) -> usize {
    use std::arch::x86_64::*;
    /// For every set of 8 places, those in it, one per byte.
    static PLACES: [u64; 256] = {
        let mut all = [0; 256];
        let mut set = 0;
        while set < 256 {
            let (mut place, mut n) = (0, 0);
            while place < 8 {
                if set >> place & 1 == 1 {
                    all[set] |= place << (n * 8);
                    n += 1;
                }
                place += 1;
            }
            set += 1;
        }
        all
    };
    let least = _mm256_set1_ps(min);
    let mut end = found.len();
    let (eights, _) = at.as_chunks::<8>();
    for (c, eight) in eights.iter().enumerate() {
        // SAFETY: the caller's promise.
        unsafe {
            let over = _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_loadu_ps(eight.as_ptr()), least);
            let mut set = _mm256_movemask_ps(over);
            if let Some(seen) = seen {
                let seen = _mm_loadl_epi64(seen.as_ptr().add(c * 8).cast());
                set &= _mm_movemask_epi8(_mm_cmpgt_epi8(seen, _mm_setzero_si128()));
            }
            let places = _mm_cvtsi64_si128(PLACES[set as usize & 255] as i64);
            let places = _mm256_add_epi32(
                _mm256_cvtepu8_epi32(places),
                _mm256_set1_epi32((c * 8) as i32),
            );
            _mm256_storeu_si256(found.as_mut_ptr().add(end).cast(), places);
            end += set.count_ones() as usize;
        }
    }
    // SAFETY: everything before `end` was written.
    unsafe { found.set_len(end) };
    eights.len() * 8
}

/// A score that a bit more than `k` of all scores reach, going by a sample of them. It can be too
/// high, so whoever uses it has to count.
pub(crate) fn guess_least(at: &[f32], k: usize) -> f32 {
    /// Turns the bits of a float into a number that is larger if the float is, and back.
    fn ordered(bits: i32) -> i32 {
        bits ^ ((bits >> 31) as u32 >> 1) as i32
    }
    let (eights, _) = at.as_chunks::<8>();
    // One in 16 of them, and of very many no more than 4096 scores.
    let step = (eights.len() / 512).max(16);
    let mut sample: Vec<i32> = Vec::with_capacity(4096 + 8);
    sample.extend(eights.iter().step_by(step).flatten().map(|x| ordered(x.to_bits() as i32)));
    let expected = k as f32 * sample.len() as f32 / at.len() as f32;
    let nth = (expected * 1.5) as usize + 4;
    if nth >= sample.len() {
        return f32::NEG_INFINITY;
    }
    let least = *sample.select_nth_unstable_by(nth, |a, b| b.cmp(a)).1;
    f32::from_bits(ordered(least) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_are_a_bit_low_for_scores_of_both_signs() {
        let scores: Vec<f32> = (0..20_000).map(|i| ((i * 7919) % 20_000) as f32 - 15_000.0).collect();
        for k in [1, 10, 100, 1000, 6000, 14_000] {
            let least = guess_least(&scores, k);
            let mut found = Vec::new();
            find_at_least(&scores, least, None, &mut found);
            assert!(found.iter().all(|&i| scores[i as usize] >= least));
            assert_eq!(found.len(), scores.iter().filter(|&&x| x >= least).count());
            assert!((k..k * 2 + 200).contains(&found.len()), "{} for {k}", found.len());
        }
        assert_eq!(guess_least(&scores, 20_000), f32::NEG_INFINITY);
        assert_eq!(guess_least(&scores[..7], 1), f32::NEG_INFINITY);
    }
}

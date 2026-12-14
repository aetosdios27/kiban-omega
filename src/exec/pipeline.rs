//! B8 — Sort-then-Sweep Batch Gets + 16-Way Stackless Software Prefetch Pipeline.
//!
//! 1. `batch_transport_pipelined`: 16-way zero-allocation stackless prefetch pipeline
//!    over `TransportIndex` (`Stage 0: eval F̂ + prefetch 64B pocket` -> `Stage 1: SIMD
//!    probe + key verify`), hiding the ~60–100 ns DRAM miss wall!
//! 2. `radix_sort_pairs_u64` + `batch_galloping_sweep_u64`: LSB radix-sorts the
//!    incoming query batch `(key, orig_idx)`, then executes a single monotonic
//!    galloping pass across a sorted run with software prefetch.

use crate::simd::pocket::prefetch_read;
use crate::transport::TransportIndex;

/// Default stackless coroutine pipeline concurrency width (16 in-flight DRAM misses/core).
pub const PIPELINE_WIDTH: usize = 16;

/// 16-way stackless prefetch pipeline over `TransportIndex`:
/// - Issues `prefetch_key` `PIPELINE_WIDTH` steps ahead so each 64-byte `TransportPocket`
///   arrives in L1 before `probe_prefetched` runs.
/// - Writes exact matching locators (or `None`) into `out[0..keys.len()]`.
pub fn batch_transport_pipelined<K, F>(
    index: &TransportIndex,
    keys: &[K],
    out: &mut [Option<u32>],
    mut verify_key: F,
) where
    K: AsRef<[u8]>,
    F: FnMut(usize, u32) -> bool,
{
    assert_eq!(keys.len(), out.len());
    let n = keys.len();
    if n == 0 {
        return;
    }

    // Ring buffer of 16 in-flight Stage-0 -> Stage-1 tokens (zero heap allocations!).
    let mut ring: [Option<(usize, u64, u8)>; PIPELINE_WIDTH] = [None; PIPELINE_WIDTH];
    let prime = n.min(PIPELINE_WIDTH);

    // Prime the pipeline with the first `PIPELINE_WIDTH` prefetches.
    for i in 0..prime {
        ring[i] = index.prefetch_key(keys[i].as_ref());
    }

    // Steady-state pipelined execution: complete `i`, launch `i + PIPELINE_WIDTH`.
    for (i, dst) in out.iter_mut().enumerate().take(n) {
        let slot = i & (PIPELINE_WIDTH - 1);
        if let Some((pred, coord, fp)) = ring[slot] {
            *dst = index.probe_prefetched(pred, coord, fp, |loc| verify_key(i, loc));
        } else {
            *dst = None;
        }
        let next = i + PIPELINE_WIDTH;
        if next < n {
            ring[slot] = index.prefetch_key(keys[next].as_ref());
        }
    }
}

/// LSB 8-pass radix sort for `(key: u64, orig_idx: u32)` query batches.
/// Uses insertion sort for tiny batches (`<= 32`) and skips constant bytes in O(1).
pub fn radix_sort_pairs_u64(pairs: &mut [(u64, u32)], scratch: &mut Vec<(u64, u32)>) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    if n <= 32 {
        for i in 1..n {
            let x = pairs[i];
            let mut j = i;
            while j > 0 && pairs[j - 1].0 > x.0 {
                pairs[j] = pairs[j - 1];
                j -= 1;
            }
            pairs[j] = x;
        }
        return;
    }

    scratch.resize(n, (0, 0));
    let mut src_is_pairs = true;

    for pass in 0..8u32 {
        let shift = pass * 8;
        let mut counts = [0usize; 256];
        {
            let src: &[(u64, u32)] = if src_is_pairs { pairs } else { scratch.as_slice() };
            for &(k, _) in src {
                counts[((k >> shift) & 0xFF) as usize] += 1;
            }
        }
        // Skip pass if all keys share the exact same byte at this position (e.g. shared prefixes!).
        if counts.contains(&n) {
            continue;
        }
        let mut sum = 0usize;
        for c in &mut counts {
            let tmp = *c;
            *c = sum;
            sum += tmp;
        }
        if src_is_pairs {
            for &item in pairs.iter() {
                let b = ((item.0 >> shift) & 0xFF) as usize;
                scratch[counts[b]] = item;
                counts[b] += 1;
            }
        } else {
            for &item in scratch.iter() {
                let b = ((item.0 >> shift) & 0xFF) as usize;
                pairs[counts[b]] = item;
                counts[b] += 1;
            }
        }
        src_is_pairs = !src_is_pairs;
    }

    if !src_is_pairs {
        pairs.copy_from_slice(&scratch[..n]);
    }
}

/// B8 — Sort-then-Sweep Batch Gets over a sorted `u64` run:
/// 1. Radix-sorts `(query_key, orig_idx)` into `sorted_buf` / `scratch`.
/// 2. Executes a single monotonic galloping sweep (`exponential + binary search`)
///    across `sorted_run`, scattering results back to `out[orig_idx]`.
pub fn batch_galloping_sweep_u64(
    sorted_run: &[u64],
    queries: &[u64],
    out: &mut [Option<usize>],
    sorted_buf: &mut Vec<(u64, u32)>,
    scratch: &mut Vec<(u64, u32)>,
) {
    assert_eq!(queries.len(), out.len());
    let m = queries.len();
    let n = sorted_run.len();
    if m == 0 || n == 0 {
        out.fill(None);
        return;
    }

    sorted_buf.clear();
    sorted_buf.extend(queries.iter().enumerate().map(|(i, &k)| (k, i as u32)));
    radix_sort_pairs_u64(sorted_buf, scratch);

    let mut pos = 0usize;
    let run_ptr = sorted_run.as_ptr();

    for &(q, orig_idx) in sorted_buf.iter() {
        if pos >= n {
            out[orig_idx as usize] = None;
            continue;
        }
        // Fast check at current cursor.
        let cur = unsafe { *run_ptr.add(pos) };
        if cur >= q {
            out[orig_idx as usize] = if cur == q { Some(pos) } else { None };
            continue;
        }

        // Gallop forward exponentially: 1, 2, 4, 8, ...
        let mut step = 1usize;
        let mut lo = pos;
        let mut hi = (pos + step).min(n - 1);
        while hi < n - 1 && unsafe { *run_ptr.add(hi) } < q {
            lo = hi;
            step <<= 1;
            hi = (pos + step).min(n - 1);
            // Prefetch next gallop probe.
            let pf = (pos + (step << 1)).min(n - 1);
            prefetch_read(unsafe { run_ptr.add(pf) });
        }

        // Binary search in `[lo, hi]`.
        let mut l = lo;
        let mut r = hi + 1;
        while l < r {
            let mid = l + ((r - l) >> 1);
            if unsafe { *run_ptr.add(mid) } < q {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        pos = l;
        if pos < n && unsafe { *run_ptr.add(pos) } == q {
            out[orig_idx as usize] = Some(pos);
        } else {
            out[orig_idx as usize] = None;
        }
    }
}

//! Alternating, same-input frame checksum microbenchmark. No storage I/O.
use kiban_omega::{
    manifold::fast_crc32,
    wal::{FRAME_SIZE, frame::compute_frame_crc},
};
use std::{hint::black_box, time::Instant};
fn reference(frame: &[u8; FRAME_SIZE]) -> u32 {
    let mut copy = *frame;
    copy[44..48].fill(0);
    fast_crc32(&copy)
}
fn main() {
    let mut frames = vec![[0u8; FRAME_SIZE]; 256];
    for (i, f) in frames.iter_mut().enumerate() {
        for (j, x) in f.iter_mut().enumerate() {
            *x = (i + j * 73) as u8;
        }
        assert_eq!(reference(f), compute_frame_crc(f));
    }
    let mut samples = [vec![], vec![]];
    for round in 0..10 {
        for idx in [round % 2, 1 - round % 2] {
            let op = if idx == 0 {
                reference
            } else {
                compute_frame_crc
            };
            let start = Instant::now();
            for _ in 0..256 {
                for f in &frames {
                    black_box(op(black_box(f)));
                }
            }
            samples[idx].push(start.elapsed().as_nanos() as f64 / 65536.);
        }
    }
    for (name, mut values) in ["reference", "candidate"].into_iter().zip(samples) {
        values.sort_by(f64::total_cmp);
        println!(
            "{name} ns/frame median={:.2} samples={values:?}",
            (values[4] + values[5]) / 2.
        );
    }
}

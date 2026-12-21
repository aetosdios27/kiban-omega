fn next(x: &mut u64) -> usize {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x as usize
}
fn main() {
    let mut sets = vec![vec![false; 2000000]; 25];
    let mut writes = 0;
    for e in 0..24 {
        for lane in 0..8 {
            let mut s = (e as u64 + 1) * 7919 + lane as u64;
            for i in 0..262144 {
                let id = next(&mut s) % 250000 * 8 + lane;
                if next(&mut s) % 100 < 10 {
                    sets[e + usize::from(i >= 65536)][id] = true;
                    writes += 1;
                }
            }
        }
    }
    println!("writes={writes}");
    for b in [1, 4, 8, 16, 32, 64, 128] {
        let dirty: usize = sets[1..24]
            .iter()
            .map(|v| v.chunks(b).filter(|x| x.contains(&true)).count())
            .sum();
        println!(
            "{b} {} {}",
            dirty as f64 / 23.,
            100. * (dirty * b) as f64 / 46000000.
        );
    }
}

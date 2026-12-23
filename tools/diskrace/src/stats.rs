use std::fs::{self, File};
use std::os::fd::AsRawFd;
use std::path::Path;

/// Log-linear latency histogram: 256 sub-buckets per power of two up to ~68 s.
/// Fixed ~74 KiB footprint so 40M+ samples never steal container memory.
const SUB_BITS: u32 = 8;
const SUB_COUNT: usize = 1 << SUB_BITS;
const EXP_COUNT: usize = 36;
const BUCKETS: usize = (EXP_COUNT + 1) * SUB_COUNT + 1;

pub struct Hist {
    buckets: Box<[u64; BUCKETS]>,
    pub count: u64,
    pub max_ns: u64,
    pub stall_100us_ns: u64,
    pub stall_1ms_ns: u64,
}

impl Hist {
    pub fn new() -> Self {
        Self {
            buckets: vec![0u64; BUCKETS].into_boxed_slice().try_into().unwrap(),
            count: 0,
            max_ns: 0,
            stall_100us_ns: 0,
            stall_1ms_ns: 0,
        }
    }

    #[inline]
    fn idx(ns: u64) -> usize {
        if ns < SUB_COUNT as u64 {
            return ns as usize;
        }
        let msb = 63 - ns.leading_zeros();
        let exp = (msb - SUB_BITS) as usize;
        if exp >= EXP_COUNT {
            return BUCKETS - 1;
        }
        let sub = ((ns >> exp) as usize) & (SUB_COUNT - 1);
        (exp + 1) * SUB_COUNT + sub
    }

    fn bucket_upper_ns(idx: usize) -> u64 {
        if idx < SUB_COUNT {
            return idx as u64;
        }
        if idx >= BUCKETS - 1 {
            return 1u64 << (EXP_COUNT + SUB_BITS as usize);
        }
        let exp = idx / SUB_COUNT - 1;
        let sub = idx % SUB_COUNT;
        let base = ((SUB_COUNT + sub) as u64) << exp;
        // Midpoint of the bucket for <0.2% average error.
        base + (1u64 << exp) / 2
    }

    #[inline]
    pub fn record(&mut self, ns: u64) {
        self.buckets[Self::idx(ns)] += 1;
        self.count += 1;
        if ns > self.max_ns {
            self.max_ns = ns;
        }
        if ns > 100_000 {
            self.stall_100us_ns += ns;
        }
        if ns > 1_000_000 {
            self.stall_1ms_ns += ns;
        }
    }

    pub fn merge(&mut self, other: &Hist) {
        for (a, b) in self.buckets.iter_mut().zip(other.buckets.iter()) {
            *a += *b;
        }
        self.count += other.count;
        if other.max_ns > self.max_ns {
            self.max_ns = other.max_ns;
        }
        self.stall_100us_ns += other.stall_100us_ns;
        self.stall_1ms_ns += other.stall_1ms_ns;
    }

    pub fn pct_us(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let target = ((self.count as f64) * q).ceil().max(1.0) as u64;
        let mut seen = 0u64;
        for (i, &c) in self.buckets.iter().enumerate() {
            seen += c;
            if seen >= target {
                let ns = Self::bucket_upper_ns(i).min(self.max_ns);
                return ns as f64 / 1e3;
            }
        }
        self.max_ns as f64 / 1e3
    }

    pub fn max_us(&self) -> f64 {
        self.max_ns as f64 / 1e3
    }

    pub fn json(&self) -> String {
        if self.count == 0 {
            return "null".to_string();
        }
        format!(
            "{{\"p50\":{:.2},\"p99\":{:.2},\"p999\":{:.2},\"p9999\":{:.2},\"max\":{:.2}}}",
            self.pct_us(0.50),
            self.pct_us(0.99),
            self.pct_us(0.999),
            self.pct_us(0.9999),
            self.max_us(),
        )
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProcIo {
    pub read_bytes: u64,
    pub write_bytes: u64,
}

impl ProcIo {
    pub fn read() -> Self {
        let Ok(s) = fs::read_to_string("/proc/self/io") else {
            return Self::default();
        };
        let get = |k: &str| {
            s.lines()
                .find(|l| l.starts_with(k))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0)
        };
        Self {
            read_bytes: get("read_bytes:"),
            write_bytes: get("write_bytes:"),
        }
    }

    pub fn delta(self, earlier: Self) -> Self {
        Self {
            read_bytes: self.read_bytes.saturating_sub(earlier.read_bytes),
            write_bytes: self.write_bytes.saturating_sub(earlier.write_bytes),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProcMem {
    pub anon_mb: f64,
    pub file_mb: f64,
    pub total_mb: f64,
    pub peak_mb: f64,
}

impl ProcMem {
    pub fn read() -> Self {
        let Ok(s) = fs::read_to_string("/proc/self/status") else {
            return Self::default();
        };
        let get_mb = |k: &str| {
            s.lines()
                .find(|l| l.starts_with(k))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0) as f64
                / 1024.0
        };
        Self {
            anon_mb: get_mb("RssAnon:"),
            file_mb: get_mb("RssFile:"),
            total_mb: get_mb("VmRSS:"),
            peak_mb: get_mb("VmHWM:"),
        }
    }
}

pub fn dir_bytes(path: &Path) -> u64 {
    let mut sum = 0u64;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for e in entries.flatten() {
        let p = e.path();
        if let Ok(m) = e.metadata() {
            if m.is_dir() {
                sum += dir_bytes(&p);
            } else if m.is_file() {
                sum += m.len();
            }
        }
    }
    sum
}

/// Sync and evict clean page-cache pages for every file under `path`.
/// Works without root inside an unprivileged container.
pub fn drop_dir_caches(path: &Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let Ok(entries) = fs::read_dir(path) else {
        return (0, 0);
    };
    for e in entries.flatten() {
        let p = e.path();
        if let Ok(m) = e.metadata() {
            if m.is_dir() {
                let (f, b) = drop_dir_caches(&p);
                files += f;
                bytes += b;
            } else if m.is_file() {
                if let Ok(f) = File::open(&p) {
                    let _ = f.sync_data();
                    // SAFETY: plain fd, no pointers.
                    unsafe {
                        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                    }
                    files += 1;
                    bytes += m.len();
                }
            }
        }
    }
    (files, bytes)
}

pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hist_percentiles_accurate() {
        let mut h = Hist::new();
        for i in 1..=10_000u64 {
            h.record(i * 1_000); // 1 us .. 10_000 us
        }
        assert!((h.pct_us(0.50) - 5000.0).abs() < 30.0);
        assert!((h.pct_us(0.99) - 9900.0).abs() < 50.0);
        assert!((h.pct_us(0.999) - 9990.0).abs() < 50.0);
        assert!((h.max_us() - 10_000.0).abs() < 0.01);
    }
}

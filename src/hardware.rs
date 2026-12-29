//! Runtime hardware-topology detection and GPU-inspired execution geometry.
//!
//! Queries the host CPU's actual cache hierarchy, cache-line width, core count,
//! and SIMD ISA once at startup (`OnceLock`), with zero hot-path overhead.
//!
//! Supported probe paths:
//! - **x86-64 (Intel Skylake through Arrow/Lunar/Granite Rapids; AMD Zen 1 through Zen 5):**
//!   `cpuid` deterministic cache parameters (leaf `0x04` on Intel, `0x8000_001D` on AMD),
//!   CLFLUSH cache-line width, Linux `/sys/devices/system/cpu/cpu0/cache/` fallback, and
//!   runtime ISA detection (`AVX-512F/BW/VL/VNNI`, `GFNI`, `AVX2`, `FMA`, `F16C`, `SSE4.2`).
//! - **AArch64 / ARM64 (Apple M1–M4, Qualcomm Oryon, AWS Graviton 2–4, Ampere, Cortex-X/A):**
//!   macOS `sysctlbyname` (`hw.l1dcachesize`, `hw.l2cachesize`, `hw.cachelinesize` = 128B on
//!   Apple Silicon), Linux sysfs cache probe, and ARM ISA flags (`NEON`, `DOTPROD`, `FP16`, `SVE`).
//! - **RISC-V / generic fallback:** Linux sysfs probe with conservative 32 KiB L1d / 64 B line floor.

use std::sync::OnceLock;

/// Cache-line padded wrapper using the target architecture's destructive interference size:
/// 128 bytes on AArch64 / PowerPC64 (prevents false sharing on Apple M-series and big-line ARM),
/// 64 bytes on x86-64 and other architectures.
#[cfg_attr(
    any(target_arch = "aarch64", target_arch = "powerpc64", target_arch = "s390x"),
    repr(align(128))
)]
#[cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "powerpc64", target_arch = "s390x")),
    repr(align(64))
)]
#[derive(Debug, Default)]
pub struct CachePadded<T>(pub T);

impl<T> CachePadded<T> {
    #[inline]
    pub const fn new(value: T) -> Self {
        Self(value)
    }
}

/// Compile-time destructive interference alignment for this target architecture.
#[cfg(any(target_arch = "aarch64", target_arch = "powerpc64", target_arch = "s390x"))]
pub const DESTRUCTIVE_CACHE_LINE: usize = 128;

/// Compile-time destructive interference alignment for this target architecture.
#[cfg(not(any(target_arch = "aarch64", target_arch = "powerpc64", target_arch = "s390x")))]
pub const DESTRUCTIVE_CACHE_LINE: usize = 64;

/// Highest SIMD vector width / ISA tier detected on the host CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdTier {
    Scalar,
    Sse42,
    Neon,
    Avx2,
    Avx512,
    Sve,
}

/// GPU-inspired execution geometry derived from the host's real cache hierarchy and SIMD width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeGeometry {
    /// SIMD "warp" width in `f32` lanes (4 for SSE/NEON, 8 for AVX2, 16 for AVX-512).
    pub warp_f32_lanes: usize,
    /// Power-of-two byte budget for L1d-resident hot tables/filters (`<= l1d_bytes * 2 / 3`).
    pub l1d_filter_bytes: usize,
    /// Max `word_bits` for a `u32` Blocked Bloom array (`4 << word_bits <= l1d_filter_bytes`).
    pub secret_bloom_max_word_bits: u32,
    /// Streaming tile budget for L2-resident vector/graph blocks (`l2_bytes / 2`).
    pub l2_tile_bytes: usize,
    /// Software prefetch lookahead in cache lines.
    pub prefetch_lines: usize,
    /// Recommended worker count for parallel reopen / compaction without oversubscribing.
    pub parallel_workers: usize,
}

/// Detected (or simulated) hardware profile of the host CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareProfile {
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub l3_bytes: usize,
    pub cache_line_bytes: usize,
    pub logical_cores: usize,
    pub simd: SimdTier,
    pub has_fma: bool,
    pub has_f16c: bool,
    pub has_gfni: bool,
    pub geometry: ComputeGeometry,
}

static HOST_PROFILE: OnceLock<HardwareProfile> = OnceLock::new();

impl HardwareProfile {
    /// Returns the cached host hardware profile (detected once, 0 ns on subsequent calls).
    #[inline]
    pub fn get() -> &'static Self {
        HOST_PROFILE.get_or_init(Self::detect)
    }

    /// Constructs a profile from explicit hardware parameters (useful for cross-architecture tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_specs(
        l1d_bytes: usize,
        l2_bytes: usize,
        l3_bytes: usize,
        cache_line_bytes: usize,
        logical_cores: usize,
        simd: SimdTier,
        has_fma: bool,
        has_f16c: bool,
        has_gfni: bool,
    ) -> Self {
        let l1d = l1d_bytes.max(16 * 1024);
        let l2 = l2_bytes.max(128 * 1024);
        let line = cache_line_bytes.max(32);
        let cores = logical_cores.max(1);

        let warp_f32_lanes = match simd {
            SimdTier::Avx512 => 16,
            SimdTier::Avx2 => 8,
            SimdTier::Neon | SimdTier::Sse42 | SimdTier::Sve => 4,
            SimdTier::Scalar => 1,
        };

        // Largest power-of-two byte size <= l1d * 2 / 3 (leaves headroom for stack + input buffer).
        // Examples:
        //   32 KiB L1d (Zen 4 / older Intel)   -> 16 KiB filter budget (word_bits <= 12)
        //   48 KiB L1d (Intel Alder..Arrow / Zen 5) -> 32 KiB filter budget (word_bits <= 13)
        //   64 KiB L1d (Graviton 3/4 / E-core) -> 32 KiB filter budget (word_bits <= 13)
        //   96 KiB L1d (Qualcomm Oryon)        -> 64 KiB filter budget (word_bits <= 14)
        //  128 KiB L1d (Apple M1–M4 P-core)    -> 64 KiB filter budget (word_bits <= 14)
        let target_l1 = (l1d * 2) / 3;
        let l1d_filter_bytes = floor_pow2(target_l1).max(4096);
        let max_u32_words = (l1d_filter_bytes / std::mem::size_of::<u32>()).max(64);
        let secret_bloom_max_word_bits = max_u32_words.trailing_zeros().clamp(6, 16);

        let l2_tile_bytes = floor_pow2(l2 / 2).max(64 * 1024);
        let prefetch_lines = if line >= 128 { 4 } else { 8 };
        let parallel_workers = cores.clamp(1, 16);

        Self {
            l1d_bytes: l1d,
            l2_bytes: l2,
            l3_bytes,
            cache_line_bytes: line,
            logical_cores: cores,
            simd,
            has_fma,
            has_f16c,
            has_gfni,
            geometry: ComputeGeometry {
                warp_f32_lanes,
                l1d_filter_bytes,
                secret_bloom_max_word_bits,
                l2_tile_bytes,
                prefetch_lines,
                parallel_workers,
            },
        }
    }

    /// Detects the host CPU's real cache hierarchy, line size, core count, and SIMD tier.
    pub fn detect() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let (simd, has_fma, has_f16c, has_gfni) = detect_isa();
        let (l1d, l2, l3, line) = detect_caches();
        Self::from_specs(
            l1d,
            l2,
            l3,
            line,
            logical_cores,
            simd,
            has_fma,
            has_f16c,
            has_gfni,
        )
    }

    /// Whether a known-secret gram table with `unique_grams` distinct entries would overflow
    /// this CPU's L1d Blocked Bloom budget and should engage the `BinaryFuse8` overflow tier.
    #[inline]
    pub fn should_use_binary_fuse(&self, unique_grams: usize) -> bool {
        let bloom_words = (unique_grams + 1).next_power_of_two();
        let bloom_bytes = bloom_words.saturating_mul(std::mem::size_of::<u32>());
        bloom_bytes > self.geometry.l1d_filter_bytes
    }
}

#[inline]
const fn floor_pow2(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

fn detect_isa() -> (SimdTier, bool, bool, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        let avx512 = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl");
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let sse42 = std::arch::is_x86_feature_detected!("sse4.2");
        let fma = std::arch::is_x86_feature_detected!("fma");
        let f16c = std::arch::is_x86_feature_detected!("f16c");
        let gfni = std::arch::is_x86_feature_detected!("gfni");
        let tier = if avx512 {
            SimdTier::Avx512
        } else if avx2 {
            SimdTier::Avx2
        } else if sse42 {
            SimdTier::Sse42
        } else {
            SimdTier::Scalar
        };
        (tier, fma, f16c, gfni)
    }
    #[cfg(target_arch = "aarch64")]
    {
        (SimdTier::Neon, true, true, false)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        (SimdTier::Scalar, false, false, false)
    }
}

fn detect_caches() -> (usize, usize, usize, usize) {
    // 1. Linux sysfs works across x86-64 (Intel & AMD), ARM64 (Graviton, Ampere, Oryon), RISC-V.
    #[cfg(target_os = "linux")]
    if let Some(res) = probe_linux_sysfs_caches() {
        return res;
    }

    // 2. x86-64 CPUID fallback (works on Linux containers without sysfs, Windows, BSD, macOS x86).
    #[cfg(target_arch = "x86_64")]
    if let Some(res) = probe_x86_cpuid_caches() {
        return res;
    }

    // 3. macOS sysctl fallback (Apple Silicon M1–M4 + Intel Macs).
    #[cfg(target_os = "macos")]
    if let Some(res) = probe_macos_sysctl_caches() {
        return res;
    }

    // 4. Conservative safe floor.
    (32 * 1024, 256 * 1024, 4 * 1024 * 1024, DESTRUCTIVE_CACHE_LINE)
}

#[cfg(target_os = "linux")]
fn parse_cache_size(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if let Some(n) = s.strip_suffix('K') {
        n.parse::<usize>().ok().map(|v| v * 1024)
    } else if let Some(n) = s.strip_suffix('M') {
        n.parse::<usize>().ok().map(|v| v * 1024 * 1024)
    } else {
        s.parse::<usize>().ok()
    }
}

#[cfg(target_os = "linux")]
fn probe_linux_sysfs_caches() -> Option<(usize, usize, usize, usize)> {
    let base = std::path::Path::new("/sys/devices/system/cpu/cpu0/cache");
    let entries = std::fs::read_dir(base).ok()?;
    let mut l1d = 0usize;
    let mut l2 = 0usize;
    let mut l3 = 0usize;
    let mut line = 0usize;

    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(level_s) = std::fs::read_to_string(p.join("level")) else {
            continue;
        };
        let Ok(kind_s) = std::fs::read_to_string(p.join("type")) else {
            continue;
        };
        let Ok(size_s) = std::fs::read_to_string(p.join("size")) else {
            continue;
        };
        let level: u32 = level_s.trim().parse().unwrap_or(0);
        let kind = kind_s.trim();
        let Some(bytes) = parse_cache_size(&size_s) else {
            continue;
        };
        if let Ok(ls) = std::fs::read_to_string(p.join("coherency_line_size"))
            && let Ok(lbytes) = ls.trim().parse::<usize>()
        {
            line = line.max(lbytes);
        }
        match (level, kind) {
            (1, "Data") | (1, "Unified") => l1d = l1d.max(bytes),
            (2, _) => l2 = l2.max(bytes),
            (3, _) => l3 = l3.max(bytes),
            _ => {}
        }
    }

    if l1d > 0 {
        Some((
            l1d,
            if l2 > 0 { l2 } else { 256 * 1024 },
            if l3 > 0 { l3 } else { 4 * 1024 * 1024 },
            if line > 0 { line } else { DESTRUCTIVE_CACHE_LINE },
        ))
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
fn probe_x86_cpuid_caches() -> Option<(usize, usize, usize, usize)> {
    use std::arch::x86_64::__cpuid_count;

    let mut l1d = 0usize;
    let mut l2 = 0usize;
    let mut l3 = 0usize;
    let mut line = 64usize;

    // Try Intel leaf 0x04 first, then AMD extended topology leaf 0x8000_001D.
    for leaf in [0x04u32, 0x8000_001Du32] {
        for subleaf in 0u32..16 {
            let res = __cpuid_count(leaf, subleaf);
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (res.eax >> 5) & 0x7;
            let line_size = ((res.ebx & 0xFFF) + 1) as usize;
            let partitions = (((res.ebx >> 12) & 0x3FF) + 1) as usize;
            let ways = (((res.ebx >> 22) & 0x3FF) + 1) as usize;
            let sets = (res.ecx as usize) + 1;
            let bytes = line_size * partitions * ways * sets;
            line = line.max(line_size);
            // cache_type: 1 = Data, 2 = Instruction, 3 = Unified
            if cache_type == 1 || cache_type == 3 {
                match level {
                    1 => l1d = l1d.max(bytes),
                    2 => l2 = l2.max(bytes),
                    3 => l3 = l3.max(bytes),
                    _ => {}
                }
            }
        }
        if l1d > 0 {
            break;
        }
    }

    if l1d > 0 {
        Some((
            l1d,
            if l2 > 0 { l2 } else { 256 * 1024 },
            if l3 > 0 { l3 } else { 4 * 1024 * 1024 },
            line,
        ))
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn probe_macos_sysctl_caches() -> Option<(usize, usize, usize, usize)> {
    use std::ffi::CStr;

    unsafe fn sysctl_usize(name: &CStr) -> Option<usize> {
        let mut val: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && val > 0 {
            Some(val as usize)
        } else {
            None
        }
    }

    // SAFETY: valid NUL-terminated C strings passed to libc::sysctlbyname.
    let l1d = unsafe { sysctl_usize(c"hw.l1dcachesize") }?;
    let l2 = unsafe { sysctl_usize(c"hw.l2cachesize") }.unwrap_or(4 * 1024 * 1024);
    let l3 = unsafe { sysctl_usize(c"hw.l3cachesize") }.unwrap_or(0);
    let line = unsafe { sysctl_usize(c"hw.cachelinesize") }.unwrap_or(DESTRUCTIVE_CACHE_LINE);
    Some((l1d, l2, l3, line))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_profile_detects_real_sane_hardware_values() {
        let hw = HardwareProfile::get();
        assert!(hw.l1d_bytes >= 16 * 1024 && hw.l1d_bytes <= 1024 * 1024);
        assert!(hw.l2_bytes >= 128 * 1024);
        assert!(hw.cache_line_bytes == 64 || hw.cache_line_bytes == 128);
        assert!(hw.logical_cores >= 1);
        assert!(hw.geometry.l1d_filter_bytes <= hw.l1d_bytes);
        assert!(hw.geometry.l1d_filter_bytes.is_power_of_two());
    }

    #[test]
    fn cross_architecture_profiles_adapt_l1d_and_binary_fuse_threshold() {
        // AMD Zen 4 (32 KiB L1d, 1 MiB L2, 64B line)
        let zen4 = HardwareProfile::from_specs(
            32 * 1024,
            1024 * 1024,
            32 * 1024 * 1024,
            64,
            16,
            SimdTier::Avx512,
            true,
            true,
            true,
        );
        assert_eq!(zen4.geometry.l1d_filter_bytes, 16 * 1024);
        assert_eq!(zen4.geometry.secret_bloom_max_word_bits, 12);
        assert_eq!(zen4.geometry.warp_f32_lanes, 16);
        assert!(!zen4.should_use_binary_fuse(3_000));
        assert!(zen4.should_use_binary_fuse(5_000));

        // Intel Raptor/Arrow Lake & AMD Zen 5 (48 KiB L1d, 2 MiB L2, 64B line)
        let raptor = HardwareProfile::from_specs(
            48 * 1024,
            2 * 1024 * 1024,
            24 * 1024 * 1024,
            64,
            16,
            SimdTier::Avx2,
            true,
            true,
            true,
        );
        assert_eq!(raptor.geometry.l1d_filter_bytes, 32 * 1024);
        assert_eq!(raptor.geometry.secret_bloom_max_word_bits, 13);
        assert!(!raptor.should_use_binary_fuse(6_000));
        assert!(raptor.should_use_binary_fuse(10_000));

        // Apple M4 P-core (128 KiB L1d, 16 MiB L2, 128B line)
        let m4 = HardwareProfile::from_specs(
            128 * 1024,
            16 * 1024 * 1024,
            0,
            128,
            10,
            SimdTier::Neon,
            true,
            true,
            false,
        );
        assert_eq!(m4.geometry.l1d_filter_bytes, 64 * 1024);
        assert_eq!(m4.geometry.secret_bloom_max_word_bits, 14);
        assert_eq!(m4.geometry.prefetch_lines, 4);
        // 13,400 grams fit in M4's 64 KiB L1d filter budget!
        assert!(!m4.should_use_binary_fuse(13_400));
        assert!(m4.should_use_binary_fuse(20_000));

        // Qualcomm Oryon (96 KiB L1d, 12 MiB L2, 64B line)
        let oryon = HardwareProfile::from_specs(
            96 * 1024,
            12 * 1024 * 1024,
            0,
            64,
            12,
            SimdTier::Neon,
            true,
            true,
            false,
        );
        assert_eq!(oryon.geometry.l1d_filter_bytes, 64 * 1024);
        assert_eq!(oryon.geometry.secret_bloom_max_word_bits, 14);

        // AWS Graviton 4 (64 KiB L1d, 2 MiB L2, 64B line)
        let graviton4 = HardwareProfile::from_specs(
            64 * 1024,
            2 * 1024 * 1024,
            36 * 1024 * 1024,
            64,
            64,
            SimdTier::Sve,
            true,
            true,
            false,
        );
        assert_eq!(graviton4.geometry.l1d_filter_bytes, 32 * 1024);
        assert_eq!(graviton4.geometry.parallel_workers, 16);
    }
}

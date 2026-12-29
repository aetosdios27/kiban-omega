//! What the CPUs this process may run on have, and the sizes derived from it.
//!
//! [`HardwareProfile::get`] looks once and keeps the answer. The sources are:
//! - **Linux:** `/sys/devices/system/cpu/cpu*/cache` of every CPU the process may run on. Hybrid
//!   CPUs have cores with different caches, and a thread can move between them, so the smallest
//!   L1d and L2 count. The CPU quota and the memory limit come from the cgroup.
//! - **macOS:** `sysctlbyname`, the smallest cache of all performance levels. There is no way to
//!   keep a thread off the efficiency cores.
//! - **Other x86-64:** `cpuid`, which only describes the core it runs on.
//!
//! Sizes that end up in files are no property of the machine. They are [`FormatBlock`]s, which
//! cannot be made from a profile.

use std::{fmt, num::NonZeroUsize, sync::OnceLock};

/// Keeps a value on cache lines of its own: 128 bytes where CPUs with such lines exist (Apple
/// Silicon, POWER) or where lines are even larger (s390x has 256), otherwise 64.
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

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// How far apart [`CachePadded`] keeps values.
pub const DESTRUCTIVE_CACHE_LINE: usize = align_of::<CachePadded<u8>>();

/// Instruction sets that Kiban has kernels for, the widest last. A CPU can have others, see
/// [`IsaFeatures`]. On AArch64 there is only a checksum, so ARM CPUs are `ArmCrc` or `Scalar`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdTier {
    Scalar,
    /// The CRC32 instructions of ARMv8. They are no vectors.
    ArmCrc,
    Sse42,
    Avx2,
    Avx2Gfni,
    Avx512,
    Avx512Gfni,
}

impl SimdTier {
    /// The widest tier this CPU can run.
    #[inline]
    pub fn detect() -> Self {
        IsaFeatures::detect().tier()
    }

    /// Label for reports and benchmark logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::ArmCrc => "armv8-crc",
            Self::Sse42 => "sse4.2",
            Self::Avx2 => "avx2",
            Self::Avx2Gfni => "avx2+gfni",
            Self::Avx512 => "avx512",
            Self::Avx512Gfni => "avx512+gfni",
        }
    }
}

/// Instruction set extensions the CPU reports, whether or not Kiban has a kernel for them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IsaFeatures {
    pub sse42: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub gfni: bool,
    pub bmi2: bool,
    /// BMI2 with `pdep` and `pext` in hardware, see [`has_fast_bmi2`].
    pub fast_bmi2: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub neon: bool,
    pub dotprod: bool,
    pub fp16: bool,
    pub crc: bool,
    pub pmull: bool,
    pub sve: bool,
    pub sve2: bool,
}

impl IsaFeatures {
    /// Asks the CPU, or on AArch64 the operating system.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            Self {
                sse42: has!("sse4.2"),
                avx2: has!("avx2"),
                fma: has!("fma"),
                f16c: has!("f16c"),
                gfni: has!("gfni"),
                bmi2: has!("bmi2"),
                fast_bmi2: has_fast_bmi2(),
                avx512f: has!("avx512f"),
                avx512bw: has!("avx512bw"),
                ..Self::default()
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::is_aarch64_feature_detected as has;
            Self {
                neon: has!("neon"),
                dotprod: has!("dotprod"),
                fp16: has!("fp16"),
                crc: has!("crc"),
                pmull: has!("pmull"),
                sve: has!("sve"),
                sve2: has!("sve2"),
                ..Self::default()
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::default()
        }
    }

    /// The widest tier these features are enough for.
    pub const fn tier(&self) -> SimdTier {
        match self {
            Self { avx512f: true, avx512bw: true, gfni: true, .. } => SimdTier::Avx512Gfni,
            Self { avx512f: true, avx512bw: true, .. } => SimdTier::Avx512,
            Self { avx2: true, gfni: true, .. } => SimdTier::Avx2Gfni,
            Self { avx2: true, .. } => SimdTier::Avx2,
            Self { sse42: true, .. } => SimdTier::Sse42,
            Self { crc: true, .. } => SimdTier::ArmCrc,
            _ => SimdTier::Scalar,
        }
    }

    /// The names of those that are there.
    pub fn names(&self) -> Vec<&'static str> {
        [
            ("sse4.2", self.sse42),
            ("avx2", self.avx2),
            ("fma", self.fma),
            ("f16c", self.f16c),
            ("gfni", self.gfni),
            ("bmi2", self.bmi2),
            ("fast-bmi2", self.fast_bmi2),
            ("avx512f", self.avx512f),
            ("avx512bw", self.avx512bw),
            ("neon", self.neon),
            ("dotprod", self.dotprod),
            ("fp16", self.fp16),
            ("crc", self.crc),
            ("pmull", self.pmull),
            ("sve", self.sve),
            ("sve2", self.sve2),
        ]
        .into_iter()
        .filter_map(|(name, there)| there.then_some(name))
        .collect()
    }
}

/// Whether the CPU has BMI2 and runs `pdep` and `pext` in hardware. AMD CPUs before Zen 3 have
/// them in microcode, which takes longer than the portable code.
#[inline]
pub fn has_fast_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        // One load, for callers that ask for every word.
        static STATE: AtomicU8 = AtomicU8::new(0);
        match STATE.load(Ordering::Relaxed) {
            0 => {
                let fast = std::arch::is_x86_feature_detected!("bmi2") && {
                    let (vendor, family) = x86::vendor_and_family();
                    !has_microcoded_pdep(&vendor, family)
                };
                STATE.store(1 + u8::from(fast), Ordering::Relaxed);
                fast
            }
            state => state == 2,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Zen 1 and 2 are family 0x17, Hygon's copy of Zen 1 is 0x18, and Zen 3 is 0x19.
#[cfg(any(target_arch = "x86_64", test))]
fn has_microcoded_pdep(vendor: &[u8; 12], family: u32) -> bool {
    matches!(vendor, b"AuthenticAMD" | b"HygonGenuine") && family < 0x19
}

/// What a [`HardwareProfile`] is made from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareSpecs {
    /// The smallest L1 data cache of all CPUs the process may run on.
    pub l1d_bytes: usize,
    /// The smallest L2 cache of those.
    pub l2_bytes: usize,
    /// The largest L3 cache any of them can use, 0 without one. Nothing is derived from it.
    pub l3_bytes: usize,
    pub cache_line_bytes: usize,
    /// The unit in which the operating system maps memory.
    pub page_bytes: usize,
    /// How many threads can run at once, by the affinity mask and the CPU quota.
    pub logical_cores: usize,
    /// The tightest memory limit of the cgroups the process is in.
    pub cgroup_mem_limit_bytes: Option<u64>,
    pub isa: IsaFeatures,
}

/// A value no CPU has, such as a size in KiB where bytes belong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecError {
    pub field: &'static str,
    pub value: usize,
    pub expected: &'static str,
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is {}, expected {}", self.field, self.value, self.expected)
    }
}

impl std::error::Error for SpecError {}

impl HardwareSpecs {
    fn validate(&self) -> Result<(), SpecError> {
        let check = |ok: bool, field, value, expected| {
            if ok { Ok(()) } else { Err(SpecError { field, value, expected }) }
        };
        let line = self.cache_line_bytes;
        check(
            line.is_power_of_two() && (16..=512).contains(&line),
            "cache_line_bytes",
            line,
            "a power of two from 16 to 512",
        )?;
        let l1d = self.l1d_bytes;
        check(
            (8 << 10..=4 << 20).contains(&l1d) && l1d.is_multiple_of(line),
            "l1d_bytes",
            l1d,
            "whole cache lines, 8 KiB to 4 MiB",
        )?;
        check(
            (l1d..=1 << 30).contains(&self.l2_bytes),
            "l2_bytes",
            self.l2_bytes,
            "at least the size of the L1d, at most 1 GiB",
        )?;
        let page = self.page_bytes;
        check(
            page.is_power_of_two() && (4 << 10..=1 << 20).contains(&page),
            "page_bytes",
            page,
            "a power of two from 4 KiB to 1 MiB",
        )?;
        check(
            (1..=1 << 16).contains(&self.logical_cores),
            "logical_cores",
            self.logical_cores,
            "1 to 65536",
        )
    }
}

/// Sizes for tables, blocks and thread pools that follow from the hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeGeometry {
    /// How many `f32` a register of the detected tier has.
    pub warp_f32_lanes: usize,
    /// The largest power of two that leaves a third of the L1d to the stack and the input.
    pub l1d_filter_bytes: usize,
    /// The largest power of two that is at most half of the L2.
    pub l2_tile_bytes: usize,
    /// What all tables of one scan may take together: three quarters of the L2.
    pub l2_hot_bytes: usize,
    /// How many cache lines 512 bytes are.
    pub prefetch_lines: usize,
    /// One worker for each thread that can run at once.
    pub parallel_workers: usize,
}

/// Where the cache sizes are from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSource {
    /// Passed to [`HardwareProfile::from_specs`].
    Given,
    /// Linux, all allowed CPUs.
    Sysfs,
    /// macOS, all performance levels.
    Sysctl,
    /// x86-64, only the core that was asked.
    Cpuid,
    /// Nothing usable was found, so these are the sizes of a small CPU.
    Assumed,
}

impl CacheSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Given => "given",
            Self::Sysfs => "sysfs",
            Self::Sysctl => "sysctl",
            Self::Cpuid => "cpuid",
            Self::Assumed => "assumed",
        }
    }
}

/// The hardware this process runs on, or one described by [`HardwareSpecs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareProfile {
    pub specs: HardwareSpecs,
    pub simd: SimdTier,
    pub cache_source: CacheSource,
    pub geometry: ComputeGeometry,
}

impl std::ops::Deref for HardwareProfile {
    type Target = HardwareSpecs;
    #[inline]
    fn deref(&self) -> &HardwareSpecs {
        &self.specs
    }
}

impl HardwareProfile {
    /// The profile of this machine. Only the first call looks, so later changes to the affinity
    /// mask or the cgroup go unnoticed.
    #[inline]
    pub fn get() -> &'static Self {
        static HOST: OnceLock<HardwareProfile> = OnceLock::new();
        HOST.get_or_init(Self::detect)
    }

    /// The profile of a machine with these properties, or which of them cannot be right.
    pub fn from_specs(specs: HardwareSpecs) -> Result<Self, SpecError> {
        specs.validate()?;
        let simd = specs.isa.tier();
        let warp_f32_lanes = match simd {
            SimdTier::Avx512 | SimdTier::Avx512Gfni => 16,
            SimdTier::Avx2 | SimdTier::Avx2Gfni => 8,
            SimdTier::Sse42 => 4,
            SimdTier::ArmCrc | SimdTier::Scalar => 1,
        };
        Ok(Self {
            specs,
            simd,
            cache_source: CacheSource::Given,
            geometry: ComputeGeometry {
                warp_f32_lanes,
                l1d_filter_bytes: floor_pow2(specs.l1d_bytes * 2 / 3),
                l2_tile_bytes: floor_pow2(specs.l2_bytes / 2),
                l2_hot_bytes: specs.l2_bytes / 4 * 3,
                prefetch_lines: (512 / specs.cache_line_bytes).max(1),
                parallel_workers: specs.logical_cores,
            },
        })
    }

    /// Looks at the machine again. [`Self::get`] is the one that remembers.
    pub fn detect() -> Self {
        let (caches, cache_source) = detect_caches();
        let (logical_cores, cgroup_mem_limit_bytes) = detect_limits();
        let specs = |caches: Caches| HardwareSpecs {
            l1d_bytes: caches.l1d,
            // Some virtual machines do not say.
            l2_bytes: if caches.l2 == 0 { Caches::ASSUMED.l2.max(caches.l1d) } else { caches.l2 },
            l3_bytes: caches.l3,
            cache_line_bytes: if caches.line == 0 { DESTRUCTIVE_CACHE_LINE } else { caches.line },
            page_bytes: page_bytes(),
            logical_cores,
            cgroup_mem_limit_bytes,
            isa: IsaFeatures::detect(),
        };
        match Self::from_specs(specs(caches)) {
            Ok(profile) => Self { cache_source, ..profile },
            Err(_) => Self {
                cache_source: CacheSource::Assumed,
                ..Self::from_specs(specs(Caches::ASSUMED)).expect("the assumed caches are valid")
            },
        }
    }
}

/// `n` has to be more than 0.
#[inline]
const fn floor_pow2(n: usize) -> usize {
    1 << n.ilog2()
}

// Sizes with a meaning. Each says where it is from, so that one cannot stand in for another.

/// The size of a block in a file. It is part of the format and the same on every machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatBlock(usize);

impl FormatBlock {
    /// A frame of the write-ahead log.
    pub const WAL_FRAME: Self = Self::persisted(4096);

    /// A block size that a file format fixes.
    pub const fn persisted(bytes: usize) -> Self {
        assert!(bytes.is_power_of_two(), "the size of a block is a power of two");
        Self(bytes)
    }

    #[inline]
    pub const fn bytes(self) -> usize {
        self.0
    }
}

/// The unit in which the operating system maps memory: 4 KiB on x86-64, 16 KiB on Apple Silicon,
/// up to 64 KiB on other ARM systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageSize(usize);

impl From<&HardwareProfile> for PageSize {
    fn from(hw: &HardwareProfile) -> Self {
        Self(hw.page_bytes)
    }
}

impl PageSize {
    #[inline]
    pub const fn bytes(self) -> usize {
        self.0
    }
}

/// The block size of the file system a file is on. It belongs to the file, not to the machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsBlock(usize);

impl FsBlock {
    #[cfg(unix)]
    pub fn of(file: &std::fs::File) -> std::io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let size = file.metadata()?.blksize();
        match usize::try_from(size) {
            Ok(bytes) if bytes.is_power_of_two() => Ok(Self(bytes)),
            _ => Err(std::io::Error::other(format!("the file system has blocks of {size} bytes"))),
        }
    }

    #[inline]
    pub const fn bytes(self) -> usize {
        self.0
    }
}

/// An alignment for buffers, offsets and lengths that direct I/O on one file accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectIoAlign(usize);

impl DirectIoAlign {
    pub fn new(hw: &HardwareProfile, block: FsBlock) -> Self {
        Self(hw.page_bytes.max(block.0))
    }

    #[inline]
    pub const fn bytes(self) -> usize {
        self.0
    }
}

/// A number of threads, at least one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerCount(NonZeroUsize);

impl From<&HardwareProfile> for WorkerCount {
    /// One for each thread that can run at once.
    fn from(hw: &HardwareProfile) -> Self {
        Self(NonZeroUsize::new(hw.geometry.parallel_workers).unwrap_or(NonZeroUsize::MIN))
    }
}

impl WorkerCount {
    /// Half as many, to leave the rest to foreground work.
    pub fn half(self) -> Self {
        Self(NonZeroUsize::new(self.get() / 2).unwrap_or(NonZeroUsize::MIN))
    }

    #[inline]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Waits a little longer each time, and then lets other threads run. With a single CPU it does so
/// right away, because whoever it waits for cannot run in the meantime.
#[derive(Debug)]
pub struct SpinBackoff {
    step: u32,
    spins: u32,
}

impl From<&HardwareProfile> for SpinBackoff {
    fn from(hw: &HardwareProfile) -> Self {
        Self { step: 0, spins: if hw.logical_cores == 1 { 0 } else { 7 } }
    }
}

impl SpinBackoff {
    /// Whether the next [`Self::snooze`] gives up the CPU.
    #[inline]
    pub const fn will_yield(&self) -> bool {
        self.step == self.spins
    }

    #[inline]
    pub fn snooze(&mut self) {
        if self.will_yield() {
            std::thread::yield_now();
        } else {
            (0..1u32 << self.step).for_each(|_| std::hint::spin_loop());
            self.step += 1;
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.step = 0;
    }
}

// Detection.

/// Sizes in bytes, 0 for unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Caches {
    l1d: usize,
    l2: usize,
    l3: usize,
    line: usize,
}

impl Caches {
    const ASSUMED: Self =
        Self { l1d: 32 << 10, l2: 256 << 10, l3: 0, line: DESTRUCTIVE_CACHE_LINE };

    /// Sizes that suit a thread that may run on either CPU.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn either(self, other: Self) -> Self {
        let smaller = |a: usize, b: usize| if a == 0 || b == 0 { a.max(b) } else { a.min(b) };
        Self {
            l1d: smaller(self.l1d, other.l1d),
            l2: smaller(self.l2, other.l2),
            l3: self.l3.max(other.l3),
            line: self.line.max(other.line),
        }
    }
}

fn detect_caches() -> (Caches, CacheSource) {
    #[cfg(target_os = "linux")]
    if let Some(caches) =
        linux::sysfs_caches(std::path::Path::new("/sys/devices/system/cpu"), &linux::allowed_cpus())
    {
        return (caches, CacheSource::Sysfs);
    }
    #[cfg(target_os = "macos")]
    if let Some(caches) = macos::caches() {
        return (caches, CacheSource::Sysctl);
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(caches) = x86::caches() {
        return (caches, CacheSource::Cpuid);
    }
    (Caches::ASSUMED, CacheSource::Assumed)
}

/// How many threads can run at once, and the memory limit.
fn detect_limits() -> (usize, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let limits = std::fs::read_to_string("/proc/self/cgroup")
            .map(|groups| linux::cgroup_limits(&groups, std::path::Path::new("/sys/fs/cgroup")))
            .unwrap_or_default();
        let cpus = linux::allowed_cpus().len();
        if cpus > 0 {
            return (limits.cpus.map_or(cpus, |quota| quota.min(cpus)), limits.memory);
        }
    }
    (std::thread::available_parallelism().map_or(1, usize::from), None)
}

fn page_bytes() -> usize {
    #[cfg(unix)]
    {
        // SAFETY: takes no pointers.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(size).expect("every Unix has a page size")
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::Caches;
    use std::{fs, path::Path};

    /// The CPUs that the calling thread or the main thread may run on. A thread that was pinned
    /// to one of them does not speak for the others.
    pub(super) fn allowed_cpus() -> Vec<usize> {
        // SAFETY: takes no arguments.
        let main = unsafe { libc::getpid() };
        let mut all = vec![0u64; 16];
        for thread in [0, main] {
            let mut mask = vec![0u64; 16];
            // The kernel refuses masks that are too short for all CPUs it could have.
            while mask.len() <= 1024 {
                // SAFETY: the mask is as long as the call says, and any bits are valid.
                let failed = unsafe {
                    libc::sched_getaffinity(thread, size_of_val(&mask[..]), mask.as_mut_ptr().cast())
                };
                if failed == 0 {
                    all.resize(all.len().max(mask.len()), 0);
                    all.iter_mut().zip(&mask).for_each(|(all, mask)| *all |= mask);
                    break;
                }
                mask = vec![0; mask.len() * 2];
            }
        }
        (0..all.len() * 64).filter(|cpu| all[cpu / 64] >> (cpu % 64) & 1 == 1).collect()
    }

    /// The caches that all of `cpus` have at least. CPUs that say nothing are left out.
    pub(super) fn sysfs_caches(root: &Path, cpus: &[usize]) -> Option<Caches> {
        cpus.iter()
            .filter_map(|cpu| cpu_caches(&root.join(format!("cpu{cpu}/cache"))))
            .reduce(Caches::either)
    }

    fn cpu_caches(dir: &Path) -> Option<Caches> {
        let mut caches = Caches::default();
        for index in fs::read_dir(dir).ok()?.flatten() {
            let read = |file: &str| fs::read_to_string(index.path().join(file)).ok();
            let (Some(kind), Some(level)) = (read("type"), read("level")) else { continue };
            let size = match (level.trim(), kind.trim()) {
                (_, "Instruction") => continue,
                ("1", _) => &mut caches.l1d,
                ("2", _) => &mut caches.l2,
                ("3", _) => &mut caches.l3,
                _ => continue,
            };
            *size = read("size").and_then(|s| parse_size(&s)).unwrap_or(0);
            let line = read("coherency_line_size").and_then(|s| s.trim().parse().ok());
            caches.line = caches.line.max(line.unwrap_or(0));
        }
        (caches.l1d > 0).then_some(caches)
    }

    pub(super) fn parse_size(text: &str) -> Option<usize> {
        let text = text.trim();
        let (digits, unit) = match text.as_bytes().last()? {
            b'K' => (&text[..text.len() - 1], 1 << 10),
            b'M' => (&text[..text.len() - 1], 1 << 20),
            _ => (text, 1),
        };
        digits.parse::<usize>().ok()?.checked_mul(unit)
    }

    #[derive(Debug, Default, PartialEq, Eq)]
    pub(super) struct Limits {
        /// Whole CPUs of the quota, at least 1.
        pub(super) cpus: Option<usize>,
        pub(super) memory: Option<u64>,
    }

    /// The tightest limits of the cgroups in `groups`, which is `/proc/self/cgroup`, and of those
    /// around them.
    pub(super) fn cgroup_limits(groups: &str, root: &Path) -> Limits {
        let mut limits = Limits::default();
        for group in groups.lines() {
            let mut fields = group.splitn(3, ':').skip(1);
            let (Some(controllers), Some(path)) = (fields.next(), fields.next()) else { continue };
            let path = path.trim_start_matches('/');
            // Seen from a container, the group can be outside of what is mounted.
            let path = if path.split('/').any(|part| part == "..") { "" } else { path };
            let v1 = |name| controllers.split(',').any(|c| c == name);
            if controllers.is_empty() {
                walk(root, path, |dir| {
                    let quota = read(dir, "cpu.max");
                    if let Some((quota, period)) = quota.as_deref().and_then(|q| q.split_once(' ')) {
                        limits.limit_cpus(quota, period);
                    }
                    limits.limit_memory(read(dir, "memory.max"));
                });
            }
            if v1("cpu") {
                walk(&root.join("cpu"), path, |dir| {
                    if let (Some(quota), Some(period)) =
                        (read(dir, "cpu.cfs_quota_us"), read(dir, "cpu.cfs_period_us"))
                    {
                        limits.limit_cpus(&quota, &period);
                    }
                });
            }
            if v1("memory") {
                walk(&root.join("memory"), path, |dir| {
                    limits.limit_memory(read(dir, "memory.limit_in_bytes"))
                });
            }
        }
        limits
    }

    fn walk(root: &Path, path: &str, mut visit: impl FnMut(&Path)) {
        root.join(path).ancestors().take_while(|dir| dir.starts_with(root)).for_each(&mut visit);
    }

    fn read(dir: &Path, file: &str) -> Option<String> {
        Some(fs::read_to_string(dir.join(file)).ok()?.trim().to_owned())
    }

    impl Limits {
        /// Without a limit the quota is `max` or -1, neither of which is a `usize`.
        fn limit_cpus(&mut self, quota: &str, period: &str) {
            let (Ok(quota), Ok(period)) = (quota.parse::<usize>(), period.parse::<usize>()) else {
                return;
            };
            if let Some(cpus) = quota.checked_div(period) {
                let cpus = cpus.max(1);
                self.cpus = Some(self.cpus.map_or(cpus, |c| c.min(cpus)));
            }
        }

        /// Without a limit it is `max`, or `i64::MAX` rounded down to whole pages.
        fn limit_memory(&mut self, bytes: Option<String>) {
            if let Some(bytes) = bytes.and_then(|b| b.parse::<u64>().ok())
                && bytes < 1 << 62
            {
                self.memory = Some(self.memory.map_or(bytes, |m| m.min(bytes)));
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::Caches;
    use std::ffi::CStr;

    fn sysctl(name: &CStr) -> usize {
        // Some of them have 4 bytes and some 8. Both are little-endian.
        let mut value = 0u64;
        let mut len = size_of_val(&value);
        // SAFETY: the name ends in a NUL, and `len` is the size of `value`.
        let failed = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if failed == 0 { value as usize } else { 0 }
    }

    /// Level 0 has the performance cores and level 1 the efficiency cores. Intel Macs have
    /// neither, only the names without a level.
    pub(super) fn caches() -> Option<Caches> {
        let line = sysctl(c"hw.cachelinesize");
        let caches = [
            [c"hw.l1dcachesize", c"hw.l2cachesize", c"hw.l3cachesize"],
            [
                c"hw.perflevel0.l1dcachesize",
                c"hw.perflevel0.l2cachesize",
                c"hw.perflevel0.l3cachesize",
            ],
            [
                c"hw.perflevel1.l1dcachesize",
                c"hw.perflevel1.l2cachesize",
                c"hw.perflevel1.l3cachesize",
            ],
        ]
        .map(|level| level.map(sysctl))
        .into_iter()
        .map(|[l1d, l2, l3]| Caches { l1d, l2, l3, line })
        .reduce(Caches::either)?;
        (caches.l1d > 0).then_some(caches)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Caches;
    use std::arch::x86_64::CpuidResult;

    /// The intrinsic is unsafe in Rust 1.89, the oldest supported version, and safe in new ones.
    #[allow(unused_unsafe)]
    fn cpuid(leaf: u32, subleaf: u32) -> CpuidResult {
        // SAFETY: every x86-64 CPU has the instruction.
        unsafe { std::arch::x86_64::__cpuid_count(leaf, subleaf) }
    }

    pub(super) fn vendor_and_family() -> ([u8; 12], u32) {
        let id = cpuid(0, 0);
        let mut vendor = [0; 12];
        for (part, register) in vendor.as_chunks_mut::<4>().0.iter_mut().zip([id.ebx, id.edx, id.ecx]) {
            *part = register.to_le_bytes();
        }
        (vendor, family(cpuid(1, 0).eax))
    }

    pub(super) fn family(signature: u32) -> u32 {
        match signature >> 8 & 0xF {
            0xF => 0xF + (signature >> 20 & 0xFF),
            family => family,
        }
    }

    pub(super) fn caches() -> Option<Caches> {
        // The first is Intel's leaf and the second AMD's. A CPU may answer with those of another
        // leaf when it does not have one.
        let leaf = [(0, 0x04), (0x8000_0000, 0x8000_001D)]
            .into_iter()
            .find(|&(last, leaf)| cpuid(last, 0).eax >= leaf && cpuid(leaf, 0).eax & 0x1F != 0)?
            .1;
        let mut caches = Caches::default();
        for cache in (0..16).map(|i| cpuid(leaf, i)).take_while(|c| c.eax & 0x1F != 0) {
            const INSTRUCTION: u32 = 2;
            if cache.eax & 0x1F == INSTRUCTION {
                continue;
            }
            let field = |shift: u32, bits: u32| (cache.ebx >> shift & ((1 << bits) - 1)) as usize + 1;
            let (line, partitions, ways) = (field(0, 12), field(12, 10), field(22, 10));
            let bytes = line * partitions * ways * (cache.ecx as usize + 1);
            match cache.eax >> 5 & 7 {
                1 => caches.l1d = bytes,
                2 => caches.l2 = bytes,
                3 => caches.l3 = bytes,
                _ => {}
            }
            caches.line = caches.line.max(line);
        }
        // This may be a performance core. The efficiency cores of all hybrid CPUs so far have
        // 32 KiB.
        let hybrid = cpuid(0, 0).eax >= 7 && cpuid(7, 0).edx >> 15 & 1 == 1;
        if hybrid {
            caches.l1d = caches.l1d.min(32 << 10);
        }
        (caches.l1d > 0).then_some(caches)
    }
}

// The report.

impl HardwareProfile {
    /// The profile and the kernels that run on this machine, one item per line.
    pub fn doctor_report(&self) -> String {
        use fmt::Write;
        let kib = |bytes: usize| format!("{} KiB", bytes >> 10);
        let mut out = String::new();
        let mut line = |name: &str, value: &dyn fmt::Display| {
            writeln!(out, "{name:<20} {value}").expect("writing to a string cannot fail");
        };
        line("L1d, smallest", &kib(self.l1d_bytes));
        line("L2, smallest", &kib(self.l2_bytes));
        line("L3, largest", &kib(self.l3_bytes));
        line("cache sizes from", &self.cache_source.as_str());
        line("cache line", &format!("{} B, values padded to {DESTRUCTIVE_CACHE_LINE} B", self.cache_line_bytes));
        line("page", &kib(self.page_bytes));
        line("threads at once", &self.logical_cores);
        match self.cgroup_mem_limit_bytes {
            Some(bytes) => line("cgroup memory limit", &format!("{} MiB", bytes >> 20)),
            None => line("cgroup memory limit", &"none"),
        }
        line("CPU features", &self.isa.names().join(" "));
        line("SIMD tier", &self.simd.as_str());
        for kernel in crate::simd::manifest::probe() {
            let checked = match kernel.matches_scalar {
                Some(true) => ", matches scalar",
                Some(false) => ", DIFFERS FROM SCALAR",
                None => "",
            };
            let why = kernel.fallback_reason().map(|why| format!(" ({why})")).unwrap_or_default();
            line(kernel.name, &format!("{}{checked}{why}", kernel.selected.as_str()));
        }
        out
    }

    /// The same as JSON.
    pub fn doctor_json(&self) -> String {
        // Names and reasons are constants without quotes or backslashes.
        let list = |items: &[&str]| {
            format!("[{}]", items.iter().map(|i| format!("\"{i}\"")).collect::<Vec<_>>().join(", "))
        };
        let or_null = |value: Option<String>| value.unwrap_or_else(|| "null".into());
        let kernels: Vec<_> = crate::simd::manifest::probe()
            .iter()
            .map(|k| {
                let implemented: Vec<_> = k.implemented.iter().map(|tier| tier.as_str()).collect();
                format!(
                    "    {{\"name\": \"{}\", \"selected\": \"{}\", \"implemented\": {}, \
                     \"matches_scalar\": {}, \"fallback_reason\": {}}}",
                    k.name,
                    k.selected.as_str(),
                    list(&implemented),
                    or_null(k.matches_scalar.map(|same| same.to_string())),
                    or_null(k.fallback_reason().map(|why| format!("\"{why}\""))),
                )
            })
            .collect();
        let g = &self.geometry;
        format!(
            "{{\n  \"l1d_bytes\": {},\n  \"l2_bytes\": {},\n  \"l3_bytes\": {},\n  \
             \"cache_source\": \"{}\",\n  \"cache_line_bytes\": {},\n  \
             \"cache_padding_bytes\": {DESTRUCTIVE_CACHE_LINE},\n  \"page_bytes\": {},\n  \
             \"logical_cores\": {},\n  \"cgroup_mem_limit_bytes\": {},\n  \"isa\": {},\n  \
             \"simd_tier\": \"{}\",\n  \"geometry\": {{\"warp_f32_lanes\": {}, \
             \"l1d_filter_bytes\": {}, \"l2_tile_bytes\": {}, \"l2_hot_bytes\": {}, \
             \"prefetch_lines\": {}, \"parallel_workers\": {}}},\n  \"kernels\": [\n{}\n  ]\n}}",
            self.l1d_bytes,
            self.l2_bytes,
            self.l3_bytes,
            self.cache_source.as_str(),
            self.cache_line_bytes,
            self.page_bytes,
            self.logical_cores,
            or_null(self.cgroup_mem_limit_bytes.map(|bytes| bytes.to_string())),
            list(&self.isa.names()),
            self.simd.as_str(),
            g.warp_f32_lanes,
            g.l1d_filter_bytes,
            g.l2_tile_bytes,
            g.l2_hot_bytes,
            g.prefetch_lines,
            g.parallel_workers,
            kernels.join(",\n"),
        )
    }

    /// Fails if a kernel runs as scalar code here, for whatever reason, or gives a wrong result.
    pub fn doctor_strict(&self) -> Result<(), String> {
        crate::simd::manifest::strict(&crate::simd::manifest::probe())
    }
}

#[cfg(test)]
mod tests;

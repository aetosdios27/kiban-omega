use super::*;

const KIB: usize = 1 << 10;

/// A 16-core desktop CPU with AVX2.
fn specs() -> HardwareSpecs {
    HardwareSpecs {
        l1d_bytes: 48 * KIB,
        l2_bytes: 2048 * KIB,
        l3_bytes: 24576 * KIB,
        cache_line_bytes: 64,
        page_bytes: 4096,
        logical_cores: 16,
        cgroup_mem_limit_bytes: None,
        isa: IsaFeatures { sse42: true, avx2: true, ..IsaFeatures::default() },
    }
}

/// SplitMix64
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

#[test]
fn this_machine_has_caches_that_were_found_and_not_assumed() {
    let hw = HardwareProfile::get();
    HardwareProfile::from_specs(hw.specs).unwrap();
    assert_eq!(*hw, HardwareProfile::detect());
    if cfg!(target_os = "macos") {
        assert_eq!(hw.cache_source, CacheSource::Sysctl);
    }
    // Some virtual ARM machines have nothing in sysfs, and x86-64 ones can still ask the CPU.
    if cfg!(target_arch = "x86_64") {
        assert_ne!(hw.cache_source, CacheSource::Assumed);
        assert!(hw.isa.sse42 || hw.simd == SimdTier::Scalar);
    }
    assert_eq!(hw.simd, crate::simd::SimdTier::detect());
}

#[test]
fn sizes_fit_every_machine() {
    let mut random = Random(3);
    for _ in 0..20_000 {
        let line = 16 << random.below(5);
        let l1d = line * (8 * KIB / line + random.below(512 * KIB / line));
        let specs = HardwareSpecs {
            l1d_bytes: l1d,
            l2_bytes: l1d + random.below(32 << 20),
            l3_bytes: random.below(1 << 30),
            cache_line_bytes: line,
            page_bytes: 4096 << random.below(5),
            logical_cores: 1 + random.below(1024),
            cgroup_mem_limit_bytes: None,
            isa: IsaFeatures {
                sse42: random.below(2) == 1,
                avx2: random.below(2) == 1,
                avx512f: random.below(2) == 1,
                avx512bw: random.below(2) == 1,
                gfni: random.below(2) == 1,
                sve: random.below(2) == 1,
                ..IsaFeatures::default()
            },
        };
        let hw = HardwareProfile::from_specs(specs).unwrap();
        let g = hw.geometry;
        // Within the cache, and no more than half as large as it could be.
        assert!(g.l1d_filter_bytes.is_power_of_two(), "{hw:?}");
        assert!((l1d / 3 + 1..=l1d * 2 / 3).contains(&g.l1d_filter_bytes), "{hw:?}");
        assert!(g.l2_tile_bytes.is_power_of_two(), "{hw:?}");
        assert!((hw.l2_bytes / 4..=hw.l2_bytes / 2).contains(&g.l2_tile_bytes), "{hw:?}");
        assert!((g.l2_tile_bytes..hw.l2_bytes).contains(&g.l2_hot_bytes), "{hw:?}");
        assert!((1..=512).contains(&(g.prefetch_lines * line)), "{hw:?}");
        // As many workers as threads that can run, however many those are.
        let workers = WorkerCount::from(&hw);
        assert_eq!(workers.get(), specs.logical_cores);
        assert_eq!(workers.half().get(), (specs.logical_cores / 2).max(1));
        assert_eq!(PageSize::from(&hw).bytes(), specs.page_bytes);
        assert_eq!(SpinBackoff::from(&hw).will_yield(), specs.logical_cores == 1);
    }
}

#[test]
fn a_large_server_gets_a_worker_for_every_core() {
    // Graviton 4 with 64, 96 and 192 cores.
    for cores in [64, 96, 192] {
        let hw = HardwareProfile::from_specs(HardwareSpecs {
            l1d_bytes: 64 * KIB,
            logical_cores: cores,
            isa: IsaFeatures { neon: true, sve: true, sve2: true, ..IsaFeatures::default() },
            ..specs()
        })
        .unwrap();
        assert_eq!(hw.geometry.parallel_workers, cores);
        // It has SVE2, but Kiban has nothing that uses it.
        assert_eq!(hw.simd, SimdTier::Scalar);
    }
}

#[test]
fn impossible_specs_are_refused_by_name() {
    for (bad, field) in [
        (HardwareSpecs { l1d_bytes: 0, ..specs() }, "l1d_bytes"),
        (HardwareSpecs { l1d_bytes: 48, ..specs() }, "l1d_bytes"),
        (HardwareSpecs { l1d_bytes: 48 * KIB + 1, ..specs() }, "l1d_bytes"),
        (HardwareSpecs { l2_bytes: 0, ..specs() }, "l2_bytes"),
        (HardwareSpecs { l2_bytes: 32 * KIB, ..specs() }, "l2_bytes"),
        (HardwareSpecs { l2_bytes: usize::MAX, ..specs() }, "l2_bytes"),
        (HardwareSpecs { cache_line_bytes: 0, ..specs() }, "cache_line_bytes"),
        (HardwareSpecs { cache_line_bytes: 48, ..specs() }, "cache_line_bytes"),
        (HardwareSpecs { page_bytes: 0, ..specs() }, "page_bytes"),
        (HardwareSpecs { page_bytes: 5000, ..specs() }, "page_bytes"),
        (HardwareSpecs { logical_cores: 0, ..specs() }, "logical_cores"),
    ] {
        let error = HardwareProfile::from_specs(bad).unwrap_err();
        assert_eq!(error.field, field, "{error}");
    }
    assert!(HardwareProfile::from_specs(specs()).is_ok());
}

#[test]
fn a_tier_needs_all_of_its_features() {
    let all = IsaFeatures {
        sse42: true,
        avx2: true,
        gfni: true,
        avx512f: true,
        avx512bw: true,
        ..IsaFeatures::default()
    };
    assert_eq!(all.tier(), SimdTier::Avx512Gfni);
    assert_eq!(IsaFeatures { gfni: false, ..all }.tier(), SimdTier::Avx512);
    assert_eq!(IsaFeatures { avx512bw: false, ..all }.tier(), SimdTier::Avx2Gfni);
    // Atom cores have GFNI without AVX2.
    let atom = IsaFeatures { sse42: true, gfni: true, ..IsaFeatures::default() };
    assert_eq!(atom.tier(), SimdTier::Sse42);
    let arm = IsaFeatures { neon: true, crc: true, pmull: true, ..IsaFeatures::default() };
    assert_eq!(arm.tier(), SimdTier::ArmCrc);
    assert_eq!(IsaFeatures { crc: false, ..arm }.tier(), SimdTier::Scalar);
}

#[test]
fn pdep_is_slow_on_amd_before_zen_3_only() {
    assert!(has_microcoded_pdep(b"AuthenticAMD", 0x15));
    assert!(has_microcoded_pdep(b"AuthenticAMD", 0x17));
    assert!(has_microcoded_pdep(b"HygonGenuine", 0x18));
    assert!(!has_microcoded_pdep(b"AuthenticAMD", 0x19));
    assert!(!has_microcoded_pdep(b"AuthenticAMD", 0x1A));
    assert!(!has_microcoded_pdep(b"GenuineIntel", 6));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn the_extended_family_counts() {
    assert_eq!(x86::family(0x000A_06A4), 6); // Core Ultra 9 185H
    assert_eq!(x86::family(0x0083_0F10), 0x17); // EPYC 7742
    assert_eq!(x86::family(0x00A2_0F10), 0x19); // Ryzen 9 5950X
}

#[test]
fn persisted_blocks_do_not_follow_the_page_size() {
    let hw = HardwareProfile::from_specs(HardwareSpecs { page_bytes: 16 * KIB, ..specs() }).unwrap();
    assert_eq!(PageSize::from(&hw).bytes(), 16 * KIB);
    assert_eq!(FormatBlock::WAL_FRAME.bytes(), 4096);
    assert_eq!(crate::wal::FRAME_SIZE, 4096);
}

#[cfg(unix)]
#[test]
fn direct_io_suits_the_file_and_the_machine() {
    let block = FsBlock::of(&std::fs::File::open(std::env::current_exe().unwrap()).unwrap()).unwrap();
    let hw = HardwareProfile::get();
    let align = DirectIoAlign::new(hw, block).bytes();
    assert!(align.is_multiple_of(block.bytes()) && align.is_multiple_of(hw.page_bytes));
}

#[test]
fn padded_values_are_a_line_apart() {
    let pair = [CachePadded::new(1u8), CachePadded::new(2)];
    let apart = &raw const pair[1] as usize - &raw const pair[0] as usize;
    assert_eq!(apart, DESTRUCTIVE_CACHE_LINE);
    assert_eq!(*pair[0] + *pair[1], 3);
}

#[test]
fn backoff_spins_and_then_yields() {
    let mut backoff = SpinBackoff::from(&HardwareProfile::from_specs(specs()).unwrap());
    let mut spins = 0;
    while !backoff.will_yield() {
        backoff.snooze();
        spins += 1;
    }
    assert_eq!(spins, 7);
    backoff.snooze();
    assert!(backoff.will_yield());
    backoff.reset();
    assert!(!backoff.will_yield());
}

#[test]
fn both_reports_name_every_kernel() {
    let hw = HardwareProfile::get();
    let (text, json) = (hw.doctor_report(), hw.doctor_json());
    for kernel in crate::simd::manifest::probe() {
        assert!(text.contains(kernel.name), "{text}");
        assert!(json.contains(&format!("\"name\": \"{}\"", kernel.name)), "{json}");
    }
    assert_eq!(json.matches('{').count(), json.matches('}').count());
}

#[cfg(target_os = "linux")]
mod linux_files {
    use super::super::linux::{Limits, allowed_cpus, cgroup_limits, parse_size, sysfs_caches};
    use super::*;
    use std::{fs, path::PathBuf};

    /// Files as the kernel would show them, gone when this is.
    struct Tree(PathBuf);

    impl Tree {
        fn new(name: &str, files: &[(&str, &str)]) -> Self {
            let root = std::env::temp_dir().join(format!("kiban-hw-{}-{name}", std::process::id()));
            for (path, text) in files {
                let path = root.join(path);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, format!("{text}\n")).unwrap();
            }
            Self(root)
        }

        fn cache(&self, cpu: usize, index: usize, [level, kind, size]: [&str; 3]) {
            let dir = self.0.join(format!("cpu{cpu}/cache/index{index}"));
            fs::create_dir_all(&dir).unwrap();
            for (file, text) in
                [("level", level), ("type", kind), ("size", size), ("coherency_line_size", "64")]
            {
                fs::write(dir.join(file), format!("{text}\n")).unwrap();
            }
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_smallest_l1d_of_the_allowed_cpus_counts() {
        // A Core Ultra 9 185H: a performance core, an efficiency core, and a low-power one that
        // cannot use the L3.
        let tree = Tree::new("hybrid", &[]);
        for (cpu, l1d) in [(0, "48K"), (12, "32K"), (20, "32K")] {
            tree.cache(cpu, 0, ["1", "Data", l1d]);
            tree.cache(cpu, 1, ["1", "Instruction", "16K"]);
            tree.cache(cpu, 2, ["2", "Unified", "2048K"]);
        }
        tree.cache(0, 3, ["3", "Unified", "24M"]);
        tree.cache(12, 3, ["3", "Unified", "24M"]);
        let caches = |cpus: &[usize]| sysfs_caches(&tree.0, cpus);
        let performance =
            Caches { l1d: 48 * KIB, l2: 2048 * KIB, l3: 24576 * KIB, line: 64 };
        assert_eq!(caches(&[0]), Some(performance));
        assert_eq!(caches(&[0, 12, 20]), Some(Caches { l1d: 32 * KIB, ..performance }));
        assert_eq!(caches(&[20]), Some(Caches { l1d: 32 * KIB, l3: 0, ..performance }));
        // CPU 5 is offline.
        assert_eq!(caches(&[0, 5]), Some(performance));
        assert_eq!(caches(&[5]), None);
    }

    #[test]
    fn the_affinity_of_the_process_is_known() {
        let cpus = allowed_cpus();
        assert!(!cpus.is_empty());
        // Without a quota these agree. The standard library only looks at the calling thread.
        assert!(cpus.len() >= std::thread::available_parallelism().unwrap().get());
    }

    #[test]
    fn cache_sizes_have_units() {
        assert_eq!(parse_size("48K\n"), Some(48 * KIB));
        assert_eq!(parse_size("24M"), Some(24576 * KIB));
        assert_eq!(parse_size("512"), Some(512));
        assert_eq!(parse_size("K"), None);
        assert_eq!(parse_size(""), None);
    }

    #[test]
    fn the_tightest_cgroup_v2_limit_counts() {
        let tree = Tree::new(
            "v2",
            &[
                ("app/cpu.max", "800000 100000"),
                ("app/memory.max", "1073741824"),
                ("app/job/cpu.max", "max 100000"),
                ("app/job/memory.max", "2147483648"),
                ("tiny/cpu.max", "50000 100000"),
                ("tiny/memory.max", "max"),
            ],
        );
        let limits = |groups| cgroup_limits(groups, &tree.0);
        assert_eq!(limits("0::/app/job\n"), Limits { cpus: Some(8), memory: Some(1 << 30) });
        // Half a CPU is one worker.
        assert_eq!(limits("0::/tiny\n"), Limits { cpus: Some(1), memory: None });
        assert_eq!(limits("0::/\n"), Limits::default());
        assert_eq!(limits("0::/../../app\n"), Limits::default());
        assert_eq!(limits("nonsense"), Limits::default());
    }

    #[test]
    fn cgroup_v1_limits_count_too() {
        let tree = Tree::new(
            "v1",
            &[
                ("cpu/docker/cpu.cfs_quota_us", "350000"),
                ("cpu/docker/cpu.cfs_period_us", "100000"),
                ("cpu/cpu.cfs_quota_us", "-1"),
                ("cpu/cpu.cfs_period_us", "100000"),
                ("memory/docker/memory.limit_in_bytes", "536870912"),
                ("memory/memory.limit_in_bytes", "9223372036854771712"),
            ],
        );
        let groups = "4:memory:/docker\n3:cpu,cpuacct:/docker\n1:name=systemd:/docker\n";
        let limits = cgroup_limits(groups, &tree.0);
        assert_eq!(limits, Limits { cpus: Some(3), memory: Some(512 << 20) });
        assert_eq!(cgroup_limits("4:memory:/\n3:cpu:/\n", &tree.0), Limits::default());
    }
}

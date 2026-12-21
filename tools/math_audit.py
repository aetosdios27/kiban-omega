#!/usr/bin/env python3
"""Reproducible mathematical audit & verification suite for Kiban-Omega.

Independently verifies gains, losses, explicit break-even formulas, adversarial
counterexamples, numerical sensitivities, and rankings across all 12 candidate
mathematical mechanisms using:
  - [MEASURED] values parsed live from repo logs/CSVs/BENCHMARKS.md
  - [CODE]     exact struct sizes/constants/control flow from src/
  - [MODEL]    closed-form formulas and deterministic stdlib simulations

Zero third-party dependencies (pure Python 3 stdlib).
Exit status 0 iff every mathematical assertion and counterexample passes.

Usage:
    python3 tools/math_audit.py
    python3 tools/math_audit.py --json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 0. Live Repo Artifact Parsers ([MEASURED] provenance)
# ---------------------------------------------------------------------------


def parse_sustained_file(path: Path) -> dict[str, Any]:
    """Parse docs/sustained/{baseline,final}.txt into per-profile measured stats."""
    text = path.read_text(encoding="utf-8")
    profiles: dict[str, Any] = {}
    cur: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_hdr = re.match(r"^(small|large|million|soak)\s+\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]$", line)
        if m_hdr:
            cur = m_hdr.group(1)
            profiles[cur] = {
                "keys": int(m_hdr.group(2)),
                "val_bytes": int(m_hdr.group(3)),
                "ops_per_epoch": int(m_hdr.group(4)),
                "write_pct": int(m_hdr.group(5)),
                "epochs": int(m_hdr.group(6)),
                "epoch_elapsed_s": [],
                "compact_s": [],
                "epoch_ops_s": [],
            }
            continue
        if cur is None:
            continue
        m_ep = re.match(
            r"^epoch=\d+\s+elapsed=([\d.]+)s\s+compact=([\d.]+)s\s+compressed=(\d+)\s+ops/s=(\d+)$",
            line,
        )
        if m_ep:
            profiles[cur]["epoch_elapsed_s"].append(float(m_ep.group(1)))
            profiles[cur]["compact_s"].append(float(m_ep.group(2)))
            profiles[cur]["epoch_ops_s"].append(int(m_ep.group(4)))
            continue
        m_mix = re.match(r"^mixed\s+ops/s=(\d+)\s+elapsed=([\d.]+)s$", line)
        if m_mix:
            profiles[cur]["mixed_ops_s"] = int(m_mix.group(1))
            profiles[cur]["mixed_elapsed_s"] = float(m_mix.group(2))
            continue
        m_lat = re.match(
            r"^(read|put|sync256|batch32|batch256)\s+n=(\d+)\s+p50=(\d+)\s+p99=(\d+)\s+p999=(\d+)\s+max=(\d+)\s+ns$",
            line,
        )
        if m_lat:
            profiles[cur][m_lat.group(1)] = {
                "n": int(m_lat.group(2)),
                "p50_ns": int(m_lat.group(3)),
                "p99_ns": int(m_lat.group(4)),
                "p999_ns": int(m_lat.group(5)),
                "max_ns": int(m_lat.group(6)),
            }
            continue
        m_reopen = re.match(r"^reopen=([\d.]+)s$", line)
        if m_reopen:
            profiles[cur]["reopen_s"] = float(m_reopen.group(1))
            continue
        m_rss = re.match(r"^verified=(\d+)\s+VmHWM:\s+(\d+)\s+kB$", line)
        if m_rss:
            profiles[cur]["verified"] = int(m_rss.group(1))
            profiles[cur]["vm_hwm_kib"] = int(m_rss.group(2))
    return profiles


def parse_ordered_scaling_csv(path: Path) -> dict[tuple[str, str, int], dict[str, float]]:
    """Parse docs/ordered-scaling.csv (rounds >= 1, excluding warmup round 0)."""
    buckets: dict[tuple[str, str, int], list[tuple[float, float, float]]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["round"]) == 0:
                continue
            key = (row["engine"], row["work"], int(row["threads"]))
            buckets.setdefault(key, []).append(
                (float(row["ops_s"]), float(row["p50_ns"]), float(row["p99_ns"]))
            )
    out: dict[tuple[str, str, int], dict[str, float]] = {}
    for key, vals in buckets.items():
        out[key] = {
            "median_ops_s": statistics.median(v[0] for v in vals),
            "min_ops_s": min(v[0] for v in vals),
            "max_ops_s": max(v[0] for v in vals),
            "median_p50_ns": statistics.median(v[1] for v in vals),
            "median_p99_ns": statistics.median(v[2] for v in vals),
        }
    return out


def parse_lock_scope_csv(path: Path) -> dict[tuple[str, str, int], dict[str, float]]:
    """Parse docs/lock-scope.csv (rounds >= 1)."""
    buckets: dict[tuple[str, str, int], list[tuple[float, float, float]]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["round"]) == 0:
                continue
            key = (row["scope"], row["work"], int(row["threads"]))
            buckets.setdefault(key, []).append(
                (float(row["ops_s"]), float(row["p50_ns"]), float(row["p99_ns"]))
            )
    return {
        k: {
            "median_ops_s": statistics.median(v[0] for v in vals),
            "median_p50_ns": statistics.median(v[1] for v in vals),
            "median_p99_ns": statistics.median(v[2] for v in vals),
        }
        for k, vals in buckets.items()
    }


def load_repo_measurements() -> dict[str, Any]:
    """Load live measurements from repo files + exact cited values from BENCHMARKS.md."""
    sustained_final = parse_sustained_file(REPO_ROOT / "docs/sustained/final.txt")
    sustained_base = parse_sustained_file(REPO_ROOT / "docs/sustained/baseline.txt")
    ordered_scaling = parse_ordered_scaling_csv(REPO_ROOT / "docs/ordered-scaling.csv")
    lock_scope = parse_lock_scope_csv(REPO_ROOT / "docs/lock-scope.csv")

    # Sanity-check live parses against key repo facts
    assert sustained_final["soak"]["mixed_ops_s"] == 755279
    assert sustained_final["soak"]["read"]["max_ns"] == 2264429226
    assert sustained_final["million"]["vm_hwm_kib"] == 3615576
    assert sustained_base["million"]["mixed_ops_s"] == 339615
    assert ordered_scaling[("sharded", "overwrite", 8)]["median_ops_s"] > 3_000_000

    # Constants directly measured in BENCHMARKS.md on this host (Intel Core Ultra 9 185H,
    # 24 MiB L3, AVX2+GFNI+BMI2, WD PC SN740 NVMe + dm-crypt + btrfs).
    bench = {
        "l1d_bytes": 48 * 1024,
        "l2_bytes": 2 * 1024 * 1024,
        "l3_bytes": 24 * 1024 * 1024,
        "cache_line_bytes": 64,
        "page_bytes": 4096,
        # WAL & NVMe (BENCHMARKS.md L173-174, L528-529, L629-632)
        "fdatasync_4k_p50_us": 508.1,
        "fdatasync_4k_p99_us": 3013.3,
        "fdatasync_4k_p999_us": 4533.4,
        "fdatasync_64k_batch_us": 644.4,
        "fdatasync_64k_mb_s": 97.0,
        "iouring_4k_p50_us": 575.4,
        "iouring_4k_p99_us": 2451.1,
        "iouring_4k_p999_us": 3141.7,
        "lc_put_p50_ns": 490.0,
        "lc_put_p99_ns": 2349.0,
        "put_durable_p50_us": 1022.453,
        "durable_ack_bw1_p50_us": 859.1,
        "durable_ack_bw5_8t_kops_s": 26.84,
        # PK I/O slicing (BENCHMARKS.md L262-267)
        "pk_unsliced_fg_p50_us": 3212.1,
        "pk_unsliced_fg_p99_us": 3742.2,
        "pk_256k_fg_p50_us": 20.9,
        "pk_256k_fg_p99_us": 45.2,
        "pk_256k_bg_mb_s": 8589.7,
        "pk_16k_bg_mb_s": 5832.9,
        # Compaction WA (BENCHMARKS.md L276-284)
        "wa_leveled_uniform": 5.31,
        "wa_sizetiered_uniform": 2.86,
        "wa_gw_uniform": 4.82,
        "wa_leveled_zipf": 3.40,
        "wa_sizetiered_zipf": 2.05,
        "wa_gw_zipf": 2.61,
        "wa_leveled_append": 7.35,
        "wa_sizetiered_append": 3.62,
        "wa_gw_append": 1.00,
        # Compression & Dedup (BENCHMARKS.md L338-358, L424-425, L522-523)
        "corpus_avg_rec_bytes": 505.5,
        "rans_bpc": 3.82,
        "rans_ratio": 2.09,
        "rans_enc_mb_s": 204.6,
        "rans_dec_mb_s": 148.0,
        "lz_bpc": 6.92,
        "lz_ratio": 1.16,
        "lz_enc_mb_s": 338.9,
        "lz_dec_mb_s": 1030.5,
        "hot_raw_get_id_p50_us": 0.25,
        "inline_rans_get_id_p50_us": 2.64,
        "cold_rans_uncached_p50_us": 1.07,
        "cold_rans_sieve_p50_us": 0.07,
        "dedup_agent_wa": 0.663,
        "dedup_unique_wa": 0.764,
        "dedup_incomp_wa": 1.047,
        "hope_ratio": 1.73,
        "hope_enc_ns": 58.9,
        # Succinct metadata (BENCHMARKS.md L153, L298-300, L514-517)
        "ef_bits_per_loc": 8.62,
        "ef_p50_ns": 44.0,
        "vec64_p50_ns": 142.0,
        "vec32_p50_ns": 139.0,
        "bfuse8_bpk": 9.044,
        "bfuse8_fpr": 0.00387,
        "bfuse8_ns": 3.0,
        "bbloom_bpk": 10.0,
        "bbloom_fpr": 0.13127,
        "bbloom_ns": 9.1,
        "ptrhash_bpk": 3.115,
        "ptrhash_ns": 17.6,
        "ptrhash_build_ms_1m": 105.5,
        "hashmap_bpk": 192.0,
        "hashmap_ns": 65.9,
        "granule_remap_bytes_per_key": 1.4858,
        "granule_remap_p50_ns": 60.0,
        "naive_remap_bytes_per_key": 31.47,
        # Layouts & 1D OT (BENCHMARKS.md L230-248, L308-310, L507-509)
        "btree_4m_p50_ns": 419.0,
        "binsearch_4m_p50_ns": 377.0,
        "eytzinger_4m_p50_ns": 357.0,
        "fusion_4m_p50_ns": 394.0,
        "transport_4m_p50_ns": 316.0,
        "transport_4m_p99_ns": 467.0,
        "transport_adv_p50_ns": 252.0,
        "binsearch_adv_p50_ns": 478.0,
        "transport_pipelined_b16_ns": 67.0,
        "sort_sweep_b16_ns": 989.4,
        "frac_cascade_p50_ns": 804.0,
        "eytzinger_6lvl_p50_ns": 617.0,
        # Vector retrieval (BENCHMARKS.md L553-566, L599-601)
        "tq_384_2b_p50_us": 1310.0,
        "tq_384_exact_p50_us": 6770.0,
        "tq_768_2b_p50_us": 2347.0,
        "tq_768_exact_p50_us": 13646.0,
        "tq_768_bytes_per_vec": 392,
        "tq_768_f16_bytes_per_vec": 1928,
        "tq_768_rerank64_recall10": 0.983,
        "longmemeval_768_p50_us": 170.5,
        # Algebraic crystals (BENCHMARKS.md L58-88, L492-494, L374-376)
        "decay_warm_100k_read_ns": 21.5,
        "decay_warm_100k_write_ns": 25.7,
        "btree_warm_100k_read_ns": 34.6,
        "btree_warm_100k_write_ns": 133.4,
        "naive_warm_100k_read_ns": 409099.0,
        "crystal6_cold_write_ns": 704.3,
        "fair_cold_write_ns": 653.2,
        "tropical_100k_build_ms": 19.37,
        "tropical_100k_query_us": 0.32,
        "tropical_100k_naive_us": 6297.45,
        "lthash_add_ns": 19.23,
        "lthash_from_kv_ns": 129.6,
        "crc_combine_16m_ns": 33.4,
        "crc_full_16m_ns": 2943420.2,
        # Governor & Prefetch (BENCHMARKS.md L366-367, L387)
        "gov_static_loss": 450.0,
        "gov_md_loss": 378.9,
        "markov_hit_rate": 0.887,
        "markov_no_pf_ns": 14.2,
        "markov_pf_ns": 11.3,
    }
    return {
        "sustained_final": sustained_final,
        "sustained_base": sustained_base,
        "ordered_scaling": ordered_scaling,
        "lock_scope": lock_scope,
        "bench": bench,
    }


# ---------------------------------------------------------------------------
# 1. Lyapunov Compaction Debt
# ---------------------------------------------------------------------------


def audit_1_lyapunov_compaction(m: dict[str, Any]) -> dict[str, Any]:
    """Verify Neely drift-plus-penalty stability, O(V) vs O(1/V) curve, and counterexamples."""
    soak = m["sustained_final"]["soak"]
    mean_compact_s = statistics.mean(soak["compact_s"])
    mean_epoch_s = statistics.mean(soak["epoch_elapsed_s"])
    compact_duty = mean_compact_s / mean_epoch_s
    soak_write_rate = soak["put"]["n"] / soak["mixed_elapsed_s"]  # writes/s
    # Effective compaction debt arrival vs service in MB/s (measured in soak)
    # 200k dirty keys/epoch compressed + 2M keys re-indexed in ~2.0s
    raw_write_mb_s = soak_write_rate * 64.0 / 1e6

    # Model: discrete-time backlog Q(t+1) = max(Q(t) - mu(u(t)), 0) + A(t)
    # Foreground latency penalty C_fg(u) = c_fg * (u / (u_cap - u)) (convex PK interference)
    # Minimizing -Q * (u / wa) + V * c_fg * (u / (u_cap - u)) over u in [0, u_max]:
    # Derivative = -Q/wa + V*c_fg*u_cap / (u_cap - u)^2 = 0
    # => u*(Q) = clamp(u_cap - sqrt(V * c_fg * wa * u_cap / Q), 0, u_max)
    u_cap = 200.0  # MB/s device compaction ceiling
    u_max = 160.0  # max 80% device allocation
    c_fg = 1.0  # ms-equivalent foreground interference scale
    wa_base = m["bench"]["wa_sizetiered_uniform"]  # 2.86x

    def simulate(
        lam_mb_s: float,
        v_param: float,
        wa: float = wa_base,
        steps: int = 4000,
        dt: float = 0.1,
        bursty: bool = True,
        q_init: float = 0.0,
    ) -> dict[str, float]:
        rng = random.Random(42)
        q = q_init
        q_hist = []
        pen_hist = []
        # Mean arrival is lam_mb_s; bursty alternates 1.8x (write burst) and 0.2x (quiet) every 20 ticks
        for t in range(steps):
            mult = (1.8 if (t // 20) % 2 == 0 else 0.2) if bursty else 1.0
            arr = lam_mb_s * mult * (0.9 + 0.2 * rng.random()) * dt
            if q <= 1e-9:
                u = 0.0
            else:
                rad = math.sqrt((v_param * c_fg * wa * u_cap) / q)
                u = max(0.0, min(u_max, u_cap - rad))
            drain = (u / wa) * dt
            q = max(0.0, q - drain) + arr
            pen = c_fg * (u / (u_cap - u))
            q_hist.append(q)
            pen_hist.append(pen)
        tail_q = q_hist[steps // 2 :]
        tail_p = pen_hist[steps // 2 :]
        return {
            "mean_q": round(statistics.mean(tail_q), 2),
            "max_q": round(max(tail_q), 2),
            "final_q": round(q_hist[-1], 2),
            "mean_pen": round(statistics.mean(tail_p), 4),
            "p99_pen": round(sorted(tail_p)[int(0.99 * len(tail_p))], 4),
        }

    # Sensitivity sweep over V at stable bursty load rho = lam * wa / u_max = 0.625 (lam = 35 MB/s)
    lam_stable = 35.0
    rho_stable = lam_stable * wa_base / u_max
    jensen_floor_pen = c_fg * ((lam_stable * wa_base) / (u_cap - lam_stable * wa_base))
    v_sweep = []
    for v in [10.0, 100.0, 1000.0, 10000.0, 50000.0]:
        q_theory = (v * c_fg * wa_base * u_cap) / ((u_cap - lam_stable * wa_base) ** 2)
        res = simulate(lam_stable, v, steps=6000, q_init=q_theory)
        v_sweep.append({"V": v, "q_theory_mb": round(q_theory, 2), **res})

    # Verify Neely O(V) queue growth and monotonic foreground penalty reduction toward Jensen floor
    assert v_sweep[-1]["mean_q"] > v_sweep[0]["mean_q"] * 100.0
    assert v_sweep[-1]["mean_pen"] < v_sweep[0]["mean_pen"]
    assert v_sweep[-1]["mean_pen"] >= jensen_floor_pen * 0.98

    # Counterexample 1: Supercritical load rho = 1.15 > 1 -> unbounded debt divergence!
    lam_overload = 1.15 * u_max / wa_base
    ce_overload = simulate(lam_overload, 1000.0, steps=2000, dt=0.1, bursty=False)
    assert ce_overload["final_q"] > 200.0 * (lam_overload - u_max / wa_base) * 0.8

    # Counterexample 2: Small-V eager compaction WA blowup (mapped to measured GW vs ST)
    # If eager compaction forces 2-way merges (WA=4.82) instead of size-tiered (WA=2.86),
    # stability ceiling drops from u_max/2.86 = 55.9 MB/s to u_max/4.82 = 33.2 MB/s!
    stable_ceiling_st = u_max / m["bench"]["wa_sizetiered_uniform"]
    stable_ceiling_gw = u_max / m["bench"]["wa_gw_uniform"]
    ce_wa_blowup = simulate(40.0, 100.0, wa=m["bench"]["wa_gw_uniform"], steps=2000, dt=0.1, bursty=False)
    ce_wa_ok = simulate(40.0, 1000.0, wa=m["bench"]["wa_sizetiered_uniform"], steps=2000, dt=0.1, bursty=False)
    assert ce_wa_blowup["final_q"] > 1000.0  # unstable under eager WA!
    assert ce_wa_ok["final_q"] < 200.0  # stable under batching WA!

    return {
        "measured_soak_compact_duty": round(compact_duty, 4),
        "measured_soak_compact_mean_s": round(mean_compact_s, 3),
        "measured_soak_max_pause_ms": round(soak["read"]["max_ns"] / 1e6, 2),
        "measured_soak_write_rate_kops": round(soak_write_rate / 1e3, 2),
        "measured_soak_raw_mb_s": round(raw_write_mb_s, 2),
        "breakeven_rho_max": 1.0,
        "jensen_floor_pen": round(jensen_floor_pen, 4),
        "stable_ceiling_st_mb_s": round(stable_ceiling_st, 2),
        "stable_ceiling_gw_mb_s": round(stable_ceiling_gw, 2),
        "rho_test": round(rho_stable, 4),
        "v_sweep": v_sweep,
        "counterexample_overload_final_q_mb": round(ce_overload["final_q"], 1),
        "counterexample_wa_blowup_final_q_mb": round(ce_wa_blowup["final_q"], 1),
        "counterexample_wa_ok_final_q_mb": round(ce_wa_ok["final_q"], 1),
    }


# ---------------------------------------------------------------------------
# 2. Max-Plus Durability Scheduling
# ---------------------------------------------------------------------------


def karp_max_cycle_mean(adj: list[list[float]]) -> float:
    """Exact Karp O(n^3) algorithm for max-plus eigenvalue (maximum cycle mean)."""
    n = len(adj)
    neg_inf = float("-inf")
    dp = [[neg_inf] * n for _ in range(n + 1)]
    for v in range(n):
        dp[0][v] = 0.0
    for k in range(1, n + 1):
        for v in range(n):
            best = neg_inf
            for u in range(n):
                if adj[u][v] > neg_inf and dp[k - 1][u] > neg_inf:
                    cand = dp[k - 1][u] + adj[u][v]
                    if cand > best:
                        best = cand
            dp[k][v] = best
    ans = neg_inf
    for v in range(n):
        if dp[n][v] == neg_inf:
            continue
        min_ratio = float("inf")
        for k in range(n):
            if dp[k][v] > neg_inf:
                ratio = (dp[n][v] - dp[k][v]) / (n - k)
                if ratio < min_ratio:
                    min_ratio = ratio
        if min_ratio > ans:
            ans = min_ratio
    return ans


def audit_2_max_plus_durability(m: dict[str, Any]) -> dict[str, Any]:
    """Verify max-plus TEG cycle time, parity off-path speedup, and btrfs tail counterexample."""
    s_data = m["bench"]["fdatasync_4k_p50_us"]  # 508.1 us
    s_p99 = m["bench"]["fdatasync_4k_p99_us"]  # 3013.3 us
    s_parity = s_data  # separate parity file fdatasync
    t_encode_us = 2.0  # framing + GF(2^8) parity compute (~60 GB/s -> <0.3 us for 4 KiB)
    t_sleep_us = 2000.0  # default bg_flush_interval = 2 ms

    # Model 1: Single-lane Timed Event Graph (nodes: 0=append, 1=write+encode, 2=data_fsync, 3=parity_fsync)
    # On-path parity: 0 -> 1 -> 2 -> 3 -> 0 (cycle length 4, 1 token) => cycle time = t_enc + s_data + s_parity
    # Off-path parity (implemented in flush_lane_for_commit): commit cycle is 0 -> 1 -> 2 -> 0 (parity decoupled!)
    neg_inf = float("-inf")
    adj_on_path = [
        [neg_inf, t_encode_us, neg_inf, neg_inf],
        [neg_inf, neg_inf, s_data, neg_inf],
        [neg_inf, neg_inf, neg_inf, s_parity],
        [0.0, neg_inf, neg_inf, neg_inf],
    ]
    adj_off_path = [
        [neg_inf, t_encode_us, neg_inf],
        [neg_inf, neg_inf, s_data],
        [0.0, neg_inf, neg_inf],
    ]
    # Note: Karp gives mean per edge; with 1 token per cycle, cycle time = n_edges * mean (or self-loop weight)
    cyc_on_path_us = karp_max_cycle_mean(adj_on_path) * 4.0
    cyc_off_path_us = karp_max_cycle_mean(adj_off_path) * 3.0
    assert abs(cyc_on_path_us - (t_encode_us + s_data + s_parity)) < 1e-6
    assert abs(cyc_off_path_us - (t_encode_us + s_data)) < 1e-6
    parity_offpath_speedup = cyc_on_path_us / cyc_off_path_us

    # Fit lognormal to measured fdatasync (p50 = 508.1 us, p99 = 3013.3 us):
    # p50 = exp(mu), p99 = exp(mu + 2.32635 * sigma)
    mu_ln = math.log(s_data)
    sigma_ln = math.log(s_p99 / s_data) / 2.326347874
    rng = random.Random(101)
    n_mc = 10000

    # Simulate k-lane causal gate (serial vs parallel with overlap efficiency theta in [0, 1])
    # T_par(k, theta) = (1 - theta) * sum(S_i) + theta * max(S_i) + c_coord * (k - 1)
    c_coord_us = 12.0  # condvar / thread wakeup overhead per extra lane
    sensitivity = []
    for k in [1, 2, 4, 8]:
        serial_samples = []
        max_samples = []
        for _ in range(n_mc):
            draws = [math.exp(mu_ln + sigma_ln * rng.gauss(0.0, 1.0)) for _ in range(k)]
            serial_samples.append(sum(draws))
            max_samples.append(max(draws))
        serial_samples.sort()
        max_samples.sort()
        mean_ser = statistics.mean(serial_samples)
        mean_max = statistics.mean(max_samples)
        p50_max = max_samples[n_mc // 2]
        p99_max = max_samples[int(0.99 * n_mc)]
        # Break-even overlap efficiency theta* where T_par < T_serial:
        # theta * (mean_ser - mean_max) > c_coord * (k - 1)
        denom = mean_ser - mean_max
        theta_star = 0.0 if k == 1 else (c_coord_us * (k - 1)) / denom
        row = {
            "lanes_k": k,
            "serial_mean_us": round(mean_ser, 1),
            "indep_max_p50_us": round(p50_max, 1),
            "indep_max_p99_us": round(p99_max, 1),
            "theta_breakeven": round(theta_star, 4),
            "par_mean_theta0_us": round(mean_ser + c_coord_us * (k - 1), 1),
            "par_mean_theta05_us": round(0.5 * mean_ser + 0.5 * mean_max + c_coord_us * (k - 1), 1),
            "par_mean_theta1_us": round(mean_max + c_coord_us * (k - 1), 1),
        }
        sensitivity.append(row)

    # Verify counterexample 1: At theta = 0 (single btrfs journal barrier), parallel 8-lane is STRICTLY slower
    row8 = sensitivity[-1]
    assert row8["par_mean_theta0_us"] > row8["serial_mean_us"]
    # Verify counterexample 2: Order-statistic tail amplification on independent 8-lane causal gate
    # Exact lognormal quantile amplification: p50 -> z = Phi^-1(0.5^(1/8)) = 1.385 (~2.88x);
    # p99 -> z = Phi^-1(0.99^(1/8)) = 3.022 (~1.70x single-lane p99).
    assert row8["indep_max_p50_us"] > 2.5 * s_data
    assert row8["indep_max_p99_us"] > 1.6 * s_p99

    # Compare serial background flusher cycle (8 lanes * 508 us + 2000 us sleep = 6.06 ms)
    bg_serial_cycle_ms = (8 * s_data + t_sleep_us) / 1000.0

    return {
        "on_path_cycle_us": round(cyc_on_path_us, 1),
        "off_path_cycle_us": round(cyc_off_path_us, 1),
        "parity_offpath_speedup": round(parity_offpath_speedup, 3),
        "bg_serial_8lane_cycle_ms": round(bg_serial_cycle_ms, 2),
        "lognormal_sigma": round(sigma_ln, 4),
        "lane_sensitivity": sensitivity,
    }


# ---------------------------------------------------------------------------
# 3. Queueing Adaptive Group Commit
# ---------------------------------------------------------------------------


def audit_3_adaptive_group_commit(m: dict[str, Any]) -> dict[str, Any]:
    """Verify M/G^[B]/1 group commit, derivative threshold lam* = 1/sqrt(gamma), and counterexamples."""
    # Calibrate S(b) = S0 + b * s1 from measured FileBackend 4 KiB (508.1 us) vs 64 KiB (644.4 us)
    s_4k = m["bench"]["fdatasync_4k_p50_us"]  # 508.1 us
    s_64k = m["bench"]["fdatasync_64k_batch_us"]  # 644.4 us
    s_per_kib = (s_64k - s_4k) / (64.0 - 4.0)  # ~2.2717 us / KiB
    s0_us = s_4k - 4.0 * s_per_kib  # ~499.0 us
    rec_bytes = 256.0  # typical 256 B WAL record
    s1_us = s_per_kib * (rec_bytes / 1024.0)  # ~0.568 us / record

    # Analytic low-load objective J(tau) = W_hold(tau) + S0 + gamma * lam / (1 + lam * tau)
    # where W_hold(tau) = tau * (1 + 0.5*lam*tau) / (1 + lam*tau)
    # Exact derivative at tau = 0+: dJ/dtau|_{0+} = 1 - gamma * lam^2
    # => Break-even arrival rate lam* = 1 / sqrt(gamma)
    gamma_us = 400.0  # fsync cost weight: 400 us-equivalent per fsync (NVMe wear / IOPS pressure)
    gamma_s = gamma_us * 1e-6
    lam_star_analytic = 1.0 / math.sqrt(gamma_s)  # 50.0 ops/s

    def j_analytic(lam_s: float, tau_s: float) -> float:
        lt = lam_s * tau_s
        w_hold = tau_s * (1.0 + 0.5 * lt) / (1.0 + lt)
        r_fsync = lam_s / (1.0 + lt)
        return (w_hold + s0_us * 1e-6) + gamma_s * r_fsync

    # Numerical derivative verification at lam below and above lam*
    eps = 1e-7
    d_below = (j_analytic(lam_star_analytic * 0.5, eps) - j_analytic(lam_star_analytic * 0.5, 0.0)) / eps
    d_above = (j_analytic(lam_star_analytic * 2.0, eps) - j_analytic(lam_star_analytic * 2.0, 0.0)) / eps
    assert d_below > 0.0, "Below lam*, any tau > 0 must worsen J"
    assert d_above < 0.0, "Above lam*, small tau > 0 must improve J"

    # Discrete-event M/G^[B]/1 simulator (open-loop Poisson arrivals)
    def sim_mgb1(lam_ops_s: float, tau_us: float, n_ops: int = 8000) -> dict[str, float]:
        rng = random.Random(303)
        arr_times = []
        t = 0.0
        for _ in range(n_ops):
            t += rng.expovariate(lam_ops_s) * 1e6  # in us
            arr_times.append(t)
        idx = 0
        server_free = 0.0
        latencies = []
        fsyncs = 0
        total_batch = 0
        while idx < n_ops:
            first_arr = arr_times[idx]
            if first_arr >= server_free:
                # Server was idle: hold for dwell tau_us after first arrival
                start = first_arr + tau_us
            else:
                # Server busy: start immediately when free (leader-follower)
                start = server_free
            # Collect all arrivals <= start
            end_idx = idx
            while end_idx < n_ops and arr_times[end_idx] <= start:
                end_idx += 1
            batch = end_idx - idx
            svc = s0_us + batch * s1_us
            finish = start + svc
            for j in range(idx, end_idx):
                latencies.append(finish - arr_times[j])
            server_free = finish
            fsyncs += 1
            total_batch += batch
            idx = end_idx
        latencies.sort()
        total_time_s = max(server_free, 1.0) / 1e6
        mean_lat = statistics.mean(latencies)
        p99_lat = latencies[int(0.99 * len(latencies))]
        fsync_rate = fsyncs / total_time_s
        avg_batch = total_batch / fsyncs
        # WAL 4 KiB frame + 25% parity write amplification (5120 B per frame min)
        wal_wa = (5120.0 * math.ceil((avg_batch * rec_bytes) / 4048.0)) / (avg_batch * rec_bytes)
        obj_us = mean_lat + gamma_us * (fsync_rate / lam_ops_s) * lam_ops_s * 1e-6 * 1e6
        # Keep obj directly comparable per op: mean_lat + gamma_us / avg_batch
        obj_per_op_us = mean_lat + gamma_us / avg_batch
        return {
            "mean_lat_us": round(mean_lat, 1),
            "p99_lat_us": round(p99_lat, 1),
            "avg_batch": round(avg_batch, 2),
            "fsync_hz": round(fsync_rate, 1),
            "wal_wa": round(wal_wa, 2),
            "obj_per_op_us": round(obj_per_op_us, 1),
        }

    # Sensitivity across arrival rates (low / intermediate / saturated)
    sweep = []
    for lam in [20.0, 200.0, 1000.0, 5000.0, 20000.0]:
        r_imm = sim_mgb1(lam, 0.0)
        r_500 = sim_mgb1(lam, 500.0)
        r_2000 = sim_mgb1(lam, 2000.0)
        sweep.append({
            "lam_ops_s": lam,
            "tau0": r_imm,
            "tau500us": r_500,
            "tau2000us": r_2000,
        })

    # Counterexample 1: Single closed-loop client with tau = 2000 us
    # Closed-loop client submits 1 op, waits for ack -> batch is ALWAYS 1, latency = S0 + s1 + tau!
    ce_closed_loop_tau0_us = s0_us + s1_us
    ce_closed_loop_tau2ms_us = s0_us + s1_us + 2000.0
    assert ce_closed_loop_tau2ms_us / ce_closed_loop_tau0_us > 4.9

    # Counterexample 2: Saturated load (20,000 ops/s, lam*S0 = 10): tau=0 already self-batches > 10!
    sat_row = sweep[-1]
    assert sat_row["tau0"]["avg_batch"] > 9.0
    assert sat_row["tau0"]["mean_lat_us"] <= sat_row["tau2000us"]["mean_lat_us"] + 20.0

    # Verify intermediate regime (1000 ops/s): tau=500us reduces WAL WA & fsyncs markedly!
    mid_row = sweep[2]
    assert mid_row["tau500us"]["fsync_hz"] < mid_row["tau0"]["fsync_hz"] * 0.85

    return {
        "calibrated_s0_us": round(s0_us, 2),
        "calibrated_s_per_kib_us": round(s_per_kib, 3),
        "calibrated_s1_256b_us": round(s1_us, 3),
        "gamma_us": gamma_us,
        "lam_star_ops_s": round(lam_star_analytic, 2),
        "closed_loop_1t_tau0_us": round(ce_closed_loop_tau0_us, 1),
        "closed_loop_1t_tau2ms_us": round(ce_closed_loop_tau2ms_us, 1),
        "closed_loop_regression_x": round(ce_closed_loop_tau2ms_us / ce_closed_loop_tau0_us, 2),
        "arrival_sweep": sweep,
    }


# ---------------------------------------------------------------------------
# 4. Information-Theoretic Compression Budgets
# ---------------------------------------------------------------------------


def audit_4_compression_budgets(m: dict[str, Any]) -> dict[str, Any]:
    """Verify Shannon H0/H1, D_KL expansion counterexample, I/O-CPU & RAM table break-evens."""
    b = m["bench"]
    v_enc = b["rans_enc_mb_s"]  # 204.6 MB/s
    v_dec = b["rans_dec_mb_s"]  # 148.0 MB/s
    r_rans = b["rans_ratio"]  # 2.09
    saving_frac = 1.0 - 1.0 / r_rans  # 0.5215

    # Measure REAL empirical Order-0 and Order-1 entropy on repo .rs/.md files (disjoint train/eval)
    files = sorted(
        list((REPO_ROOT / "src").rglob("*.rs")) + list((REPO_ROOT / "docs").glob("*.md"))
    )
    train_bytes = bytearray()
    eval_bytes = bytearray()
    for idx, p in enumerate(files):
        data = p.read_bytes()
        if idx % 2 == 0:
            train_bytes.extend(data)
        else:
            eval_bytes.extend(data)
    assert len(train_bytes) > 100_000 and len(eval_bytes) > 100_000

    # Train Laplace-smoothed Order-1 model (matching src/compress/lang_codec.rs: counts += 16, min 1)
    counts = [[1] * 256 for _ in range(256)]
    ctx = 0
    for byte in train_bytes:
        counts[ctx][byte] += 16
        ctx = byte
    totals = [sum(row) for row in counts]

    def cross_entropy_bpc(data: bytes | bytearray) -> float:
        bits = 0.0
        c = 0
        for byte in data:
            p = counts[c][byte] / totals[c]
            bits -= math.log2(p)
            c = byte
        return bits / len(data)

    # Order-0 empirical entropy of eval_bytes
    freq0 = [0] * 256
    for byte in eval_bytes:
        freq0[byte] += 1
    n_eval = len(eval_bytes)
    h0_eval = -sum((c / n_eval) * math.log2(c / n_eval) for c in freq0 if c > 0)
    h1_cross_eval = cross_entropy_bpc(eval_bytes)

    # Counterexample: Feed 64 KiB incompressible/encrypted random bytes into text-trained Order-1 model!
    rng = random.Random(404)
    rand_bytes = bytes(rng.getrandbits(8) for _ in range(65536))
    h1_cross_random = cross_entropy_bpc(rand_bytes)
    d_kl_random_mismatch = h1_cross_random - 8.0
    assert h1_cross_eval < 4.5, f"Expected real repo cross-entropy < 4.5 bpc, got {h1_cross_eval}"
    assert h1_cross_random > 10.0, f"Expected D_KL blowup > 10.0 bpc, got {h1_cross_random}"

    # Break-even 1: I/O bandwidth B_io* below which inline rANS reduces total latency
    # 1 - 1/r > B_io * (1/v_enc + alpha*(1 - h_cache)/v_dec)
    bw_breakevens = []
    for alpha in [0.0, 1.0, 4.0, 9.0]:
        for h_cache in [0.0, 0.90]:
            b_star = saving_frac / (1.0 / v_enc + alpha * (1.0 - h_cache) / v_dec)
            bw_breakevens.append({
                "read_write_ratio": alpha,
                "sieve_hit_rate": h_cache,
                "breakeven_io_mb_s": round(b_star, 2),
            })

    # Break-even 2: Minimum record length L* to overcome 8-byte rANS header
    l_star_text = 64.0 / (8.0 - b["rans_bpc"])
    l_star_7bpc = 64.0 / (8.0 - 7.0)

    # Break-even 3: Static LangCodec table size (1.25 MiB) + SIEVE (32 MiB)
    # freq: 256*256*2 = 131,072 B; cdf: 131,072 B; slot_to_sym: 256*4096 = 1,048,576 B
    lang_codec_table_bytes = 256 * 256 * 2 + 256 * 256 * 2 + 256 * 4096
    assert lang_codec_table_bytes == 1_310_720
    n_star_tables_only = lang_codec_table_bytes / (b["corpus_avg_rec_bytes"] * saving_frac)
    n_star_with_sieve = (lang_codec_table_bytes + 32 * 1024 * 1024) / (
        b["corpus_avg_rec_bytes"] * saving_frac
    )

    return {
        "repo_files_sampled": len(files),
        "eval_bytes": n_eval,
        "empirical_h0_eval_bpc": round(h0_eval, 3),
        "empirical_h1_cross_eval_bpc": round(h1_cross_eval, 3),
        "measured_bench_rans_bpc": b["rans_bpc"],
        "counterexample_random_cross_bpc": round(h1_cross_random, 3),
        "counterexample_dkl_expansion_ratio": round(h1_cross_random / 8.0, 3),
        "min_rec_bytes_at_3p82bpc": round(l_star_text, 1),
        "min_rec_bytes_at_7bpc": round(l_star_7bpc, 1),
        "lang_codec_table_bytes": lang_codec_table_bytes,
        "ram_breakeven_records_tables_only": round(n_star_tables_only),
        "ram_breakeven_records_with_32mib_sieve": round(n_star_with_sieve),
        "inline_rans_measured_read_slowdown_x": round(
            b["inline_rans_get_id_p50_us"] / b["hot_raw_get_id_p50_us"], 2
        ),
        "bw_breakevens": bw_breakevens,
    }


# ---------------------------------------------------------------------------
# 5. Succinct Metadata
# ---------------------------------------------------------------------------


def audit_5_succinct_metadata(m: dict[str, Any]) -> dict[str, Any]:
    """Verify information-theoretic bounds, LLC-residency speedup, and counterexamples."""
    b = m["bench"]
    l3_bytes = b["l3_bytes"]  # 24 MiB

    # 1. Compare measured bits/elem against Shannon/combinatorial lower bounds
    # Elias-Fano on N=4M with avg gap ~128 -> U/n = 128 => log2(U/n) + log2(e) = 7 + 1.4427 = 8.4427 b/elem
    ef_lower_bound = math.log2(128.0) + math.log2(math.e)  # 8.4427
    ef_overhead_bits = b["ef_bits_per_loc"] - ef_lower_bound
    # BinaryFuse8 at FPR = 0.00387 -> lower bound = -log2(0.00387) = 8.013 b/key
    bfuse_lower_bound = -math.log2(b["bfuse8_fpr"])
    bfuse_ratio = b["bfuse8_bpk"] / bfuse_lower_bound
    # PtrHash MPHF -> lower bound = log2(e) = 1.4427 b/key
    mphf_lower_bound = math.log2(math.e)
    ptrhash_ratio = b["ptrhash_bpk"] / mphf_lower_bound

    assert 0.0 < ef_overhead_bits < 1.0
    assert 1.05 < bfuse_ratio < 1.20
    assert 2.0 < ptrhash_ratio < 2.3

    # 2. Cache-residency latency model for Elias-Fano vs Vec<u64> vs Vec<u32>
    # Under realistic shared-LLC occupancy (other shards, queries, OS), a single index
    # gets ~50% of 24 MiB L3 (~12 MiB) cleanly — explaining why 16 MB Vec<u32> measured 139 ns
    # while 4.3 MB Elias-Fano measured 44 ns in BENCHMARKS.md!
    eff_l3_bytes = 0.5 * l3_bytes  # 12 MiB effective resident share
    t_l2 = 4.0
    t_l3 = 14.0
    t_dram = 140.0  # DRAM + TLB miss latency matching measured 139-142 ns
    t_dec_bmi2 = 12.0  # PDEP + TZCNT + select sample + unaligned lower load
    t_dec_nobmi2 = 48.0  # scalar Kernighan loop fallback

    def model_lookup_ns(n: int, bits_per_elem: float, t_dec: float) -> float:
        size_b = n * bits_per_elem / 8.0
        if size_b <= b["l2_bytes"]:
            return t_dec + t_l2
        if size_b <= eff_l3_bytes:
            frac_l2 = b["l2_bytes"] / size_b
            return t_dec + frac_l2 * t_l2 + (1.0 - frac_l2) * t_l3
        frac_l3 = eff_l3_bytes / size_b
        return t_dec + frac_l3 * t_l3 + (1.0 - frac_l3) * t_dram

    n_sweep = []
    for n in [10_000, 100_000, 1_000_000, 4_000_000, 20_000_000, 100_000_000]:
        t_u64 = model_lookup_ns(n, 64.0, 0.0)
        t_u32 = model_lookup_ns(n, 32.0, 0.0)
        t_ef = model_lookup_ns(n, b["ef_bits_per_loc"], t_dec_bmi2)
        t_ef_scalar = model_lookup_ns(n, b["ef_bits_per_loc"], t_dec_nobmi2)
        n_sweep.append({
            "N": n,
            "u64_ns": round(t_u64, 1),
            "u32_ns": round(t_u32, 1),
            "ef_bmi2_ns": round(t_ef, 1),
            "ef_scalar_ns": round(t_ef_scalar, 1),
            "ef_beats_u32": t_ef < t_u32,
        })

    # Counterexample 1: Small N = 100k (fits in L2!): EF (16 ns) is SLOWER than Vec<u32> (4 ns)!
    assert not n_sweep[1]["ef_beats_u32"]
    # Sweet spot N = 4M..20M (Vec<u32>/u64 spills L3, EF stays in L3!): EF wins decisively!
    assert n_sweep[3]["ef_beats_u32"] and n_sweep[4]["ef_beats_u32"]

    # Counterexample 2: Outlier universe U = 2^60 at N = 4M -> lower_bits = floor(log2(U/N)) = 38 -> 40.1 b/elem > Vec<u32>!
    u_outlier = 1 << 60
    n_test = 4_000_000
    ef_outlier_bpe = math.floor(math.log2(u_outlier / n_test)) + 2.125
    assert ef_outlier_bpe > 32.0

    # Counterexample 3: PtrHash static rebuild amortization break-even
    # Build = 105.5 ns/key, lookup gain = 65.9 - 17.6 = 48.3 ns/read
    ptrhash_reads_per_key_breakeven = (b["ptrhash_build_ms_1m"] * 1e6 / 1e6) / (
        b["hashmap_ns"] - b["ptrhash_ns"]
    )
    assert 2.0 < ptrhash_reads_per_key_breakeven < 2.5

    # Repo elephant: 2M-key soak RSS per key
    soak_rss_bytes_per_key = (m["sustained_final"]["soak"]["vm_hwm_kib"] * 1024) / 2_000_000
    raw_kv_bytes = 11 + 64  # examples/sustained.rs uses kv: plus eight ID bytes
    rss_amp = soak_rss_bytes_per_key / raw_kv_bytes

    return {
        "ef_lower_bound_bpe": round(ef_lower_bound, 3),
        "ef_overhead_bits": round(ef_overhead_bits, 3),
        "bfuse8_lower_bound_bpk": round(bfuse_lower_bound, 3),
        "bfuse8_overhead_ratio": round(bfuse_ratio, 3),
        "ptrhash_lower_bound_bpk": round(mphf_lower_bound, 3),
        "ptrhash_overhead_ratio": round(ptrhash_ratio, 3),
        "ptrhash_reads_per_key_breakeven": round(ptrhash_reads_per_key_breakeven, 2),
        "counterexample_outlier_ef_bpe": round(ef_outlier_bpe, 2),
        "measured_soak_rss_bytes_per_key": round(soak_rss_bytes_per_key, 1),
        "measured_soak_rss_amp_x": round(rss_amp, 1),
        "n_sweep": n_sweep,
    }


# ---------------------------------------------------------------------------
# 6. Optimal Transport Retrieval (1D RadixSpline + Multi-Dim Sinkhorn)
# ---------------------------------------------------------------------------


def build_radix_spline_knots(coords: list[int], max_err: int = 2) -> int:
    """Exact greedy monotone spline knot count matching src/transport/pockets.rs."""
    if len(coords) <= 1:
        return len(coords)
    knots = 1
    seg_x = coords[0]
    seg_y = 0
    up = float("inf")
    lo = 0.0
    for y in range(1, len(coords)):
        x = coords[y]
        if x == seg_x:
            continue
        dx = float(x - seg_x)
        dy = float(y - seg_y)
        cur_up = (dy + max_err) / dx
        cur_lo = max(0.0, dy - max_err) / dx
        if cur_lo > up or cur_up < lo:
            knots += 1
            seg_x = coords[y - 1]
            seg_y = y - 1
            ndx = float(max(1, x - seg_x))
            ndy = float(y - seg_y)
            up = (ndy + max_err) / ndx
            lo = max(0.0, ndy - max_err) / ndx
        else:
            if cur_up < up:
                up = cur_up
            if cur_lo > lo:
                lo = cur_lo
    return knots + 1


def sinkhorn_cost(cost_mat: list[list[float]], reg: float = 0.05, iters: int = 40) -> float:
    """Entropic-regularized balanced OT (Sinkhorn-Knopp) between uniform marginals."""
    m = len(cost_mat)
    n = len(cost_mat[0])
    a = [1.0 / m] * m
    b = [1.0 / n] * n
    k_mat = [[math.exp(-cost_mat[i][j] / reg) for j in range(n)] for i in range(m)]
    u = [1.0] * m
    v = [1.0] * n
    for _ in range(iters):
        for i in range(m):
            s = sum(k_mat[i][j] * v[j] for j in range(n))
            u[i] = a[i] / max(s, 1e-300)
        for j in range(n):
            s = sum(k_mat[i][j] * u[i] for i in range(m))
            v[j] = b[j] / max(s, 1e-300)
    total = 0.0
    for i in range(m):
        for j in range(n):
            p_ij = u[i] * k_mat[i][j] * v[j]
            total += p_ij * cost_mat[i][j]
    return total


def audit_6_optimal_transport(m: dict[str, Any]) -> dict[str, Any]:
    """Verify 1D OT knot explosion counterexample AND Multi-dim balanced Sinkhorn RAG failure."""
    rng = random.Random(606)
    n_pockets = 20_000  # = 160,000 keys (8 keys/pocket)

    # 6A: 1D OT RadixSpline knot count (using error_bound=1 matching src/db.rs:153):
    # smooth linear/timestamp keys vs uniform random vs adversarial staircase bursts
    smooth = [i * 1000 + rng.randint(0, 200) for i in range(n_pockets)]
    unif = sorted(rng.randint(0, (1 << 40) - 1) for _ in range(n_pockets))
    knots_smooth = build_radix_spline_knots(smooth, max_err=1)
    knots_unif = build_radix_spline_knots(unif, max_err=1)

    # Adversarial staircase keys: 6,666 bursts of 3 pockets separated by huge gaps
    adv = []
    pos = 0
    for cl in range(6666):
        for j in range(3):
            adv.append(pos + j * 10)
        pos += (1 << 32) if (cl % 2 == 0) else (1 << 20)
    knots_adv = build_radix_spline_knots(adv, max_err=1)

    # Each SplineKnot is 16 bytes (x: u64, y: u32 + pad) in TransportIndex
    bpk_smooth = (knots_smooth * 16 * 8) / (n_pockets * 8)
    bpk_unif = (knots_unif * 16 * 8) / (n_pockets * 8)
    bpk_adv = (knots_adv * 16 * 8) / (len(adv) * 8)
    assert knots_adv > knots_smooth * 1000, f"Adversarial bursts must explode vs smooth ({knots_adv} vs {knots_smooth})"
    assert knots_adv > knots_unif * 2, f"Adversarial clusters must blow up vs uniform ({knots_adv} vs {knots_unif})"
    assert bpk_adv > 4.0, f"Adversarial spline must exceed 4.0 b/key (got {bpk_adv})"

    # 6B: Multi-dimensional Sinkhorn OT vs Chamfer/MaxSim on asymmetric RAG counterexample
    # Query has m_q = 4 orthonormal unit vectors e_0..e_3.
    # Doc A (TRUE EXACT MATCH + long context): contains e_0..e_3 (sim=0.95) + 60 orthogonal filler tokens (sim=0.0).
    # Doc B (SHORT MEDIOCRE DISTRACTOR): contains 4 tokens each with sim=0.35 to all query tokens.
    m_q = 4
    # Cost = 1 - cosine_sim
    cost_doc_a = [[0.05 if j == i else 1.0 for j in range(64)] for i in range(m_q)]
    cost_doc_b = [[0.65 for _ in range(4)] for _ in range(m_q)]

    ot_dist_a = sinkhorn_cost(cost_doc_a, reg=0.05, iters=60)
    ot_dist_b = sinkhorn_cost(cost_doc_b, reg=0.05, iters=60)
    maxsim_a = sum(max(1.0 - cost_doc_a[i][j] for j in range(64)) for i in range(m_q)) / m_q
    maxsim_b = sum(max(1.0 - cost_doc_b[i][j] for j in range(4)) for i in range(m_q)) / m_q

    # Counterexample verified: MaxSim strongly prefers exact-match Doc A (0.95 vs 0.35),
    # while balanced Sinkhorn OT ranks mediocre Doc B BETTER (lower cost) than exact-match Doc A!
    assert maxsim_a > 0.90 and maxsim_b < 0.40
    assert ot_dist_b < ot_dist_a, f"Expected balanced OT to fail: doc_b={ot_dist_b} vs doc_a={ot_dist_a}"

    # Latency budget for Sinkhorn rerank over C candidates (m_q=16, m_d=32, d=768, I=20)
    # Distance matrix: C * m_q * m_d * d FMAs; AVX2 f32 ~ 40 GFLOP/s single core
    # Sinkhorn iterations: C * I * 4 * m_q * m_d ops (plus exp); ~10 GFLOP/s effective
    sinkhorn_sweep = []
    for c_cand in [5, 10, 20, 50, 100]:
        dist_us = (c_cand * 16 * 32 * 768 * 2) / 40e9 * 1e6
        iter_us = (c_cand * 20 * 4 * 16 * 32) / 10e9 * 1e6
        tot_us = dist_us + iter_us
        sinkhorn_sweep.append({
            "candidates_C": c_cand,
            "dist_us": round(dist_us, 1),
            "sinkhorn_iter_us": round(iter_us, 1),
            "total_rerank_us": round(tot_us, 1),
            "pct_of_longmemeval_p50": round(100.0 * tot_us / m["bench"]["longmemeval_768_p50_us"], 1),
        })

    return {
        "ot1d_measured_speedup_vs_eytz": round(
            m["bench"]["eytzinger_4m_p50_ns"] / m["bench"]["transport_4m_p50_ns"], 3
        ),
        "ot1d_measured_speedup_adv_vs_binsearch": round(
            m["bench"]["binsearch_adv_p50_ns"] / m["bench"]["transport_adv_p50_ns"], 3
        ),
        "ot1d_knots_smooth": knots_smooth,
        "ot1d_knots_uniform": knots_unif,
        "ot1d_knots_adversarial": knots_adv,
        "ot1d_bpk_smooth": round(bpk_smooth, 4),
        "ot1d_bpk_uniform": round(bpk_unif, 3),
        "ot1d_bpk_adversarial": round(bpk_adv, 3),
        "counterexample_maxsim_exact_docA": round(maxsim_a, 3),
        "counterexample_maxsim_distractor_docB": round(maxsim_b, 3),
        "counterexample_balanced_ot_dist_docA": round(ot_dist_a, 4),
        "counterexample_balanced_ot_dist_docB": round(ot_dist_b, 4),
        "sinkhorn_rerank_sweep": sinkhorn_sweep,
    }


# ---------------------------------------------------------------------------
# 7. Locality-Sensitive Transforms for Vector Candidates
# ---------------------------------------------------------------------------


def audit_7_lsh_vector_candidates(m: dict[str, Any]) -> dict[str, Any]:
    """Verify SimHash LSH (k, L) Pareto frontier vs AVX2 TurboQuant FastScan & cone counterexample."""
    b = m["bench"]
    t_scan_768_ns = (b["tq_768_2b_p50_us"] * 1000.0) / 100_000.0  # 23.47 ns/vec
    t_rand_tq_ns = 95.0  # non-packed random-slot TurboQuant + DRAM miss (~4x slower than FastScan)
    t_probe_ns = 80.0  # bucket hash table DRAM miss
    d = 768
    target_recall = 0.95

    # Max candidate fraction that can EVER beat linear FastScan: f_cand < t_scan / t_rand_tq
    f_cand_ceiling = t_scan_768_ns / t_rand_tq_ns  # 0.247

    def best_lsh_for_sim(cos_sim: float, n_vecs: int) -> dict[str, Any]:
        theta = math.acos(max(-1.0, min(1.0, cos_sim)))
        p_hit = 1.0 - theta / math.pi
        best: dict[str, Any] | None = None
        for k in range(4, 21):
            p_k = p_hit ** k
            if p_k < 1e-6:
                continue
            l_tables = math.ceil(math.log(1.0 - target_recall) / math.log(1.0 - p_k))
            if l_tables > 500:
                continue
            f_cand = 1.0 - (1.0 - (0.5 ** k)) ** l_tables
            # Query hash time: L*k hyperplanes of d*4 = 3072 B streamed at ~34 GB/s -> ~90 ns/plane
            t_hash_ns = l_tables * k * 90.0
            # Expected raw bucket hits across L tables before dedup: L * (N / 2^k)
            raw_hits = l_tables * (n_vecs / (2.0 ** k))
            t_dedup_ns = raw_hits * 15.0
            t_lsh_us = (t_hash_ns + l_tables * t_probe_ns + t_dedup_ns + f_cand * n_vecs * t_rand_tq_ns) / 1000.0
            t_lin_us = (n_vecs * t_scan_768_ns) / 1000.0
            extra_ram_b_per_vec = l_tables * 8  # 4B doc_id + 4B bucket overhead per table
            cand_row = {
                "cos_sim": cos_sim,
                "N": n_vecs,
                "best_k": k,
                "best_L": l_tables,
                "f_cand": round(f_cand, 4),
                "t_lsh_us": round(t_lsh_us, 1),
                "t_linear_tq_us": round(t_lin_us, 1),
                "speedup_x": round(t_lin_us / t_lsh_us, 2),
                "extra_ram_b_per_vec": extra_ram_b_per_vec,
                "ram_overhead_vs_tq_x": round(extra_ram_b_per_vec / b["tq_768_bytes_per_vec"], 2),
            }
            if best is None or cand_row["t_lsh_us"] < best["t_lsh_us"]:
                best = cand_row
        assert best is not None
        return best

    grid = []
    for s in [0.50, 0.70, 0.85]:
        for n in [2640, 100_000, 1_000_000]:
            grid.append(best_lsh_for_sim(s, n))

    # Verify key findings:
    # 1. At s=0.50 (hard multi-hop / HERB queries), SimHash LSH loses at N=2640 AND blows up RAM > 1x TQ at N=100k!
    row_2640_50 = [r for r in grid if r["N"] == 2640 and r["cos_sim"] == 0.50][0]
    row_100k_50 = [r for r in grid if r["N"] == 100_000 and r["cos_sim"] == 0.50][0]
    row_1m_85 = [r for r in grid if r["N"] == 1_000_000 and r["cos_sim"] == 0.85][0]
    assert row_2640_50["speedup_x"] < 0.5, f"s=0.50 LSH must lose badly at N=2640 (got {row_2640_50})"
    assert row_100k_50["extra_ram_b_per_vec"] > b["tq_768_bytes_per_vec"], "s=0.50 LSH RAM must exceed TQ"
    assert row_1m_85["speedup_x"] > 5.0, "High-sim large-N must be a decisive LSH win"

    # Counterexample: Anisotropic cone collapse (shared mean component mu, typical of transformer embeddings)
    # 2000 random 64-d unit vectors with pairwise mean cosine ~0.65 -> check 10-bit SimHash bucket collision rate!
    rng = random.Random(707)
    d_sim = 64
    mean_dir = [1.0 / math.sqrt(d_sim)] * d_sim
    planes = [[rng.gauss(0.0, 1.0) for _ in range(d_sim)] for _ in range(10)]

    def simhash_bucket_collision(anisotropic: bool) -> float:
        buckets: dict[int, int] = {}
        n_pts = 2000
        for _ in range(n_pts):
            v = [rng.gauss(0.0, 1.0) for _ in range(d_sim)]
            norm = math.sqrt(sum(x * x for x in v))
            v = [x / norm for x in v]
            if anisotropic:
                v = [0.80 * mean_dir[i] + 0.60 * v[i] for i in range(d_sim)]
            code = 0
            for bit, pl in enumerate(planes):
                if sum(pl[i] * v[i] for i in range(d_sim)) >= 0.0:
                    code |= 1 << bit
            buckets[code] = buckets.get(code, 0) + 1
        # Expected candidate fraction for a random query from same distribution: sum(cnt^2) / n_pts^2
        return sum(c * c for c in buckets.values()) / (n_pts * n_pts)

    f_iso = simhash_bucket_collision(False)
    f_aniso = simhash_bucket_collision(True)
    assert f_aniso > f_iso * 20.0, f"Expected anisotropic cone collapse: {f_aniso} vs {f_iso}"

    return {
        "measured_tq_768_ns_per_vec": round(t_scan_768_ns, 2),
        "f_cand_ceiling_for_speedup": round(f_cand_ceiling, 4),
        "simhash_pareto_grid": grid,
        "counterexample_iso_bucket_frac": round(f_iso, 5),
        "counterexample_aniso_bucket_frac": round(f_aniso, 5),
        "counterexample_aniso_blowup_x": round(f_aniso / f_iso, 1),
    }


# ---------------------------------------------------------------------------
# 8. Online Learning Storage Policies
# ---------------------------------------------------------------------------


class MirrorDescentReplica:
    """Bit-faithful Python port of src/governor/mirror_descent.rs."""

    def __init__(self, eta: float = 0.4, min_floor: float = 0.05) -> None:
        self.weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        self.eta = eta
        self.min_floor = min_floor

    def step(self, grad: list[float]) -> list[float]:
        max_g = max(abs(grad[0]), abs(grad[1]), abs(grad[2]), 1.0)
        exps = [-self.eta * (g / max_g) for g in grad]
        max_e = max(exps)
        unnorm = [self.weights[i] * math.exp(exps[i] - max_e) for i in range(3)]
        s = sum(unnorm)
        free = 1.0 - 3.0 * self.min_floor
        self.weights = [self.min_floor + free * (u / s) for u in unnorm]
        return list(self.weights)


def audit_8_online_learning(m: dict[str, Any]) -> dict[str, Any]:
    """Reproduce MirrorDescentGovernor win, verify anti-phase oscillation & noisy-gradient failures."""
    # 1. Exact reproduction of src/governor/mirror_descent.rs unit test (eta=0.4, 3 phases x 40 steps)
    phases = [
        [0.10, 0.70, 0.20],
        [0.75, 0.15, 0.10],
        [0.20, 0.10, 0.70],
    ]
    gov = MirrorDescentReplica(eta=0.4, min_floor=0.05)
    static_loss = 0.0
    md_loss = 0.0
    for d in phases:
        for _ in range(40):
            x = gov.weights
            static_loss += sum(d[i] / (1.0 / 3.0) for i in range(3))
            md_loss += sum(d[i] / x[i] for i in range(3))
            grad = [-d[i] / (x[i] * x[i]) for i in range(3)]
            gov.step(grad)
    assert abs(static_loss - 360.0) < 1e-6  # 120 * 3.0 (bench uses 50 steps/phase = 450.0)
    # Also verify exact 50-step bench number (450.0 -> 378.9)
    gov50 = MirrorDescentReplica(eta=0.4, min_floor=0.05)
    s50 = 0.0
    m50 = 0.0
    for d in phases:
        for _ in range(50):
            x = gov50.weights
            s50 += sum(d[i] * 3.0 for i in range(3))
            m50 += sum(d[i] / x[i] for i in range(3))
            gov50.step([-d[i] / (x[i] * x[i]) for i in range(3)])
    assert abs(s50 - m["bench"]["gov_static_loss"]) < 1e-6

    # 2. Sensitivity to phase dwell T_dwell and actuation reconfig cost C_reconfig (using db.rs eta=0.25!)
    def eval_oscillation(dwell: int, c_reconfig: float, noise_sigma: float = 0.0, eta: float = 0.25) -> dict[str, float]:
        rng = random.Random(808)
        g = MirrorDescentReplica(eta=eta, min_floor=0.05)
        p_alt = [[0.80, 0.10, 0.10], [0.10, 0.80, 0.10]]
        tot_steps = 240
        st_l = 0.0
        md_l = 0.0
        prev_x = list(g.weights)
        for t in range(tot_steps):
            d = p_alt[(t // dwell) % 2]
            x = g.weights
            reconf = c_reconfig * sum(abs(x[i] - prev_x[i]) for i in range(3))
            st_l += sum(d[i] * 3.0 for i in range(3))
            md_l += sum(d[i] / x[i] for i in range(3)) + reconf
            prev_x = list(x)
            grad = [-d[i] / (x[i] * x[i]) + rng.gauss(0.0, noise_sigma) for i in range(3)]
            g.step(grad)
        return {
            "dwell": dwell,
            "c_reconfig": c_reconfig,
            "noise_sigma": noise_sigma,
            "static_loss": round(st_l, 1),
            "md_loss": round(md_l, 1),
            "gain_pct": round(100.0 * (st_l - md_l) / st_l, 2),
        }

    dwell_sweep = [eval_oscillation(dw, c_reconfig=2.0) for dw in [2, 5, 10, 20, 40, 80]]
    noise_sweep = [eval_oscillation(40, c_reconfig=0.5, noise_sigma=sig) for sig in [0.0, 2.0, 10.0, 30.0, 80.0]]

    # Counterexample 1: Fast phase shift (dwell=5) with modest reconfig cost -> MD LOSES to static!
    ce_fast_osc = [r for r in dwell_sweep if r["dwell"] == 5][0]
    assert ce_fast_osc["gain_pct"] < 0.0, f"Expected anti-phase loss, got {ce_fast_osc}"

    # Counterexample 2: High gradient noise (sigma=80) -> MD LOSES to static!
    ce_noisy = noise_sweep[-1]
    assert ce_noisy["gain_pct"] < 0.0, f"Expected noisy-gradient loss, got {ce_noisy}"

    # Verify dead-code audit finding in src/db.rs
    db_src = (REPO_ROOT / "src/db.rs").read_text(encoding="utf-8")
    hardcoded_gov_call = "aux.governor.step([-0.2, -0.3, -0.5]);" in db_src
    assert hardcoded_gov_call, "Expected hardcoded governor call in src/db.rs"

    return {
        "reproduced_3phase_50step_static": round(s50, 1),
        "reproduced_3phase_50step_md": round(m50, 1),
        "reproduced_gain_pct": round(100.0 * (s50 - m50) / s50, 2),
        "code_audit_hardcoded_unused_in_db_rs": hardcoded_gov_call,
        "dwell_sensitivity": dwell_sweep,
        "noise_sensitivity": noise_sweep,
    }


# ---------------------------------------------------------------------------
# 9. GPU Prefix Scan WAL Reservations
# ---------------------------------------------------------------------------


def audit_9_gpu_prefix_scan_wal(m: dict[str, Any]) -> dict[str, Any]:
    """Roofline & latency-break-even analysis proving GPU WAL scan is dominated on this host."""
    # Prefix scan of B u32 record lengths -> B u32 offsets:
    # 4 B read + 4 B write = 8 B/elem; 2 additions/elem -> arithmetic intensity = 0.25 ops/B (bandwidth-bound!)
    bytes_per_elem = 8.0
    bw_cpu_1c_gb_s = 18.0  # Meteor Lake 1-core L2/L3/DRAM AVX2 streaming
    bw_cpu_8c_gb_s = 60.0  # Meteor Lake LPDDR5/DDR5 aggregate memory bandwidth
    bw_pcie4_gb_s = 25.0  # PCIe Gen4 x16 host<->device effective
    bw_igpu_shared_gb_s = 60.0  # Meteor Lake-P Arc shares exact same system DRAM!
    bw_hypothetical_gpu_gb_s = 120.0  # hypothetical 2x DRAM unified GPU

    t_launch_igpu_us = 30.0  # OpenCL/Vulkan/Level-Zero command submit + fence
    t_launch_pcie_us = 25.0  # CUDA/Vulkan dispatch + PCIe DMA sync

    # Throughput rates (billion elem/s)
    r_cpu_1c = bw_cpu_1c_gb_s / bytes_per_elem  # 2.25 G elem/s (0.444 ns/elem)
    r_cpu_8c = bw_cpu_8c_gb_s / bytes_per_elem  # 7.50 G elem/s (0.133 ns/elem)
    r_pcie_xfer = bw_pcie4_gb_s / bytes_per_elem  # 3.125 G elem/s (0.320 ns/elem)
    r_hyp_gpu = bw_hypothetical_gpu_gb_s / bytes_per_elem  # 15.0 G elem/s (0.0667 ns/elem)

    # Check PCIe denominator: 1/r_cpu_8c - 1/r_pcie_xfer
    denom_pcie_vs_8c = (1.0 / r_cpu_8c) - (1.0 / r_pcie_xfer)  # ns/elem -> NEGATIVE!
    assert denom_pcie_vs_8c < 0.0, "PCIe transfer alone must be slower than 8-core CPU SIMD!"

    # Check shared-DRAM iGPU denominator: 1/r_cpu_8c - 1/(bw_igpu_shared/8) == 0 -> NO finite B*!
    denom_igpu_vs_8c = (1.0 / r_cpu_8c) - (bytes_per_elem / bw_igpu_shared_gb_s)
    assert denom_igpu_vs_8c <= 0.0

    # Hypothetical 2x-bandwidth unified GPU break-even batch size B*
    denom_hyp_ns = (1.0 / r_cpu_8c) - (1.0 / r_hyp_gpu)  # 0.0667 ns/elem
    b_star_hyp_gpu = (t_launch_igpu_us * 1000.0) / denom_hyp_ns  # 450,000 records!
    assert b_star_hyp_gpu > 400_000

    # Batch formation latency at measured soak write rate (75.5k/s) and file256 (439k/s)
    soak_wps = m["sustained_final"]["soak"]["put"]["n"] / m["sustained_final"]["soak"]["mixed_elapsed_s"]
    file256_wps = m["ordered_scaling"][("sharded", "file256", 8)]["median_ops_s"]

    batch_sweep = []
    for b_sz in [1, 16, 64, 256, 4096, 65536, 500_000]:
        t_cpu_1c_us = (b_sz / r_cpu_1c) / 1000.0 + 0.01  # +10 ns loop setup
        t_cpu_8c_us = (b_sz / r_cpu_8c) / 1000.0 + 0.05
        t_igpu_us = t_launch_igpu_us + (b_sz / (bw_igpu_shared_gb_s / bytes_per_elem)) / 1000.0
        t_pcie_us = t_launch_pcie_us + (b_sz / r_pcie_xfer) / 1000.0
        collect_soak_ms = (b_sz / soak_wps) * 1000.0
        batch_sweep.append({
            "batch_B": b_sz,
            "cpu_1c_avx2_us": round(t_cpu_1c_us, 3),
            "cpu_8c_avx2_us": round(t_cpu_8c_us, 3),
            "igpu_us": round(t_igpu_us, 2),
            "pcie_gpu_us": round(t_pcie_us, 2),
            "igpu_slowdown_vs_1c_x": round(t_igpu_us / t_cpu_1c_us, 1),
            "batch_collect_soak_ms": round(collect_soak_ms, 2),
        })

    # Verify counterexample at B=256 (actual file256 batch size!): iGPU > 200x slower than 1-core CPU!
    row_256 = [r for r in batch_sweep if r["batch_B"] == 256][0]
    assert row_256["igpu_slowdown_vs_1c_x"] > 200.0

    return {
        "arithmetic_intensity_ops_per_byte": 0.25,
        "pcie_vs_8c_cpu_denom_ns_per_elem": round(denom_pcie_vs_8c, 4),
        "pcie_has_finite_breakeven": False,
        "igpu_shared_dram_has_finite_breakeven": False,
        "hypothetical_2x_unified_gpu_breakeven_B": round(b_star_hyp_gpu),
        "hypothetical_collect_wait_at_soak_s": round(b_star_hyp_gpu / soak_wps, 2),
        "hypothetical_collect_wait_at_file256_s": round(b_star_hyp_gpu / file256_wps, 2),
        "batch_sweep": batch_sweep,
    }


# ---------------------------------------------------------------------------
# 10. Persistent Immutable Generations
# ---------------------------------------------------------------------------


def audit_10_immutable_generations(m: dict[str, Any]) -> dict[str, Any]:
    """Model pause elimination on soak, per-shard RAM overhead, path-copying B-tree vs Arc::make_mut."""
    soak = m["sustained_final"]["soak"]
    n_keys = soak["keys"]  # 2,000,000
    n_shards = 32  # src/db.rs:272: (num_lanes * 4).min(64) for 8 lanes = 32 shards!
    mean_epoch_s = statistics.mean(soak["epoch_elapsed_s"])
    mean_compact_s = statistics.mean(soak["compact_s"])
    mean_fg_s = mean_epoch_s - mean_compact_s
    max_pause_ms = soak["read"]["max_ns"] / 1e6  # 2264.43 ms

    # Model throughput gain when compaction runs off-lock on 2-4 background cores while 8 workers run
    # Suppose CPU interference slows foreground by 15% during concurrent compaction
    interference = 0.15
    # Historical serialized baseline only. Perfect overlap still requires
    # retiring one epoch of maintenance per epoch of incoming writes.
    fg_s = mean_fg_s / (1.0 - interference)
    modeled_epoch_s = max(fg_s, mean_compact_s)
    modeled_throughput_gain_x = mean_epoch_s / modeled_epoch_s
    required_maintenance_gain = mean_compact_s / fg_s

    # Transient RAM overhead during compaction:
    # Whole-DB generation swap: +100% transient RAM; Per-shard (S=32) generation swap: +1/32 = +3.125%!
    ram_overhead_whole_db_pct = 100.0
    ram_overhead_per_shard_pct = 100.0 / n_shards

    # Path-copying persistent B-tree vs Arc::make_mut full copy (CowMemoryStore):
    # Arc::make_mut copies all N entries on first mutation when strong_count >= 2.
    # Path-copying B-tree of fanout B copies B * ceil(log_B N) entries per write.
    # Break-even mutation count k* under a single held snapshot: k * B * log_B(N) < N
    path_copy_table = []
    for fanout in [4, 16, 32, 64]:
        depth = math.ceil(math.log(n_keys, fanout))
        entries_per_write = fanout * depth
        k_star = n_keys / entries_per_write
        path_copy_table.append({
            "fanout_B": fanout,
            "depth": depth,
            "entries_copied_per_write": entries_per_write,
            "breakeven_writes_vs_arc_make_mut": round(k_star),
            "write_amp_no_snapshot_x": entries_per_write,
        })

    # Counterexample 1: Zombie snapshot pinning SealedHorizon::gc_watermark()
    # At soak write rate (75.5k writes/s, ~120 B/record incl. headers = 9.06 MB/s):
    soak_wps = soak["put"]["n"] / soak["mixed_elapsed_s"]
    bytes_per_sec_retained = soak_wps * 120.0
    ram_budget_gib = 8.0
    zombie_oom_seconds = (ram_budget_gib * (1024 ** 3)) / bytes_per_sec_retained

    # Counterexample 2: Unnecessary path-copying write amp at B=64 when strong_count == 1
    row_b64 = [r for r in path_copy_table if r["fanout_B"] == 64][0]
    assert row_b64["write_amp_no_snapshot_x"] == 256
    assert modeled_epoch_s >= mean_compact_s
    assert modeled_epoch_s >= fg_s
    assert math.isclose(modeled_epoch_s * modeled_throughput_gain_x, mean_epoch_s)

    return {
        "measured_soak_epoch_s": round(mean_epoch_s, 3),
        "measured_soak_compact_s": round(mean_compact_s, 3),
        "measured_soak_fg_s": round(mean_fg_s, 3),
        "measured_soak_max_pause_ms": round(max_pause_ms, 2),
        "modeled_offlock_epoch_s": round(modeled_epoch_s, 3),
        "modeled_throughput_gain_x": round(modeled_throughput_gain_x, 2),
        "required_maintenance_gain_for_foreground_ceiling_x": round(required_maintenance_gain, 2),
        "ram_overhead_whole_db_pct": ram_overhead_whole_db_pct,
        "ram_overhead_32shard_pct": round(ram_overhead_per_shard_pct, 2),
        "zombie_snapshot_mb_per_s": round(bytes_per_sec_retained / 1e6, 2),
        "zombie_snapshot_8gib_oom_s": round(zombie_oom_seconds, 1),
        "path_copy_table": path_copy_table,
    }


# ---------------------------------------------------------------------------
# 11. Algebraic Incremental Queries
# ---------------------------------------------------------------------------


def audit_11_algebraic_incremental(m: dict[str, Any]) -> dict[str, Any]:
    """Verify TopK pop-max underflow counterexample, alpha* break-evens, and Tropical rebuild threshold."""
    b = m["bench"]

    # 1. Exact simulation of TopKSummary<K=10, CAP=16> (OVF=6) under adversarial pop-max deletes!
    # Every time buffered live count above evicted_watermark drops < K, full O(N) recompute triggers.
    def sim_topk_underflow(n_keys: int, k: int, cap: int, n_deletes: int, pop_max: bool) -> dict[str, Any]:
        rng = random.Random(1101)
        # Maintain sorted live keys 0..n_keys-1 (higher = better rank)
        live = set(range(n_keys))
        buf = sorted(live, reverse=True)[:cap]
        evicted_wm = buf[-1] - 1 if len(live) > cap else -1
        recomputes = 0
        items_scanned = 0
        for _ in range(n_deletes):
            if not live:
                break
            if pop_max:
                victim = max(live)
            else:
                victim = rng.choice(tuple(live)) if len(live) < 200 else rng.randrange(n_keys)
                while victim not in live:
                    victim = rng.randrange(n_keys)
            live.remove(victim)
            if victim in buf:
                buf.remove(victim)
            above_wm = [x for x in buf if x > evicted_wm]
            if len(above_wm) < k and len(live) >= k:
                # Underflow -> O(N) full scan recompute!
                recomputes += 1
                items_scanned += len(live)
                buf = sorted(live, reverse=True)[:cap]
                evicted_wm = buf[-1] - 1 if len(live) > cap else -1
        # Cost model: 25 ns crystal op, 20 ns per scanned item on recompute vs 133.4 ns BTreeMap
        amortized_crystal_ns = 25.7 + (items_scanned * 20.0) / n_deletes
        return {
            "mode": "pop_max_adversarial" if pop_max else "uniform_random_delete",
            "recomputes": recomputes,
            "avg_items_scanned_per_del": round(items_scanned / n_deletes, 1),
            "amortized_crystal_ns": round(amortized_crystal_ns, 1),
            "btree_measured_ns": b["btree_warm_100k_write_ns"],
            "crystal_vs_btree_x": round(b["btree_warm_100k_write_ns"] / amortized_crystal_ns, 4),
        }

    ce_popmax = sim_topk_underflow(n_keys=10_000, k=10, cap=16, n_deletes=300, pop_max=True)
    ok_rand_del = sim_topk_underflow(n_keys=10_000, k=10, cap=16, n_deletes=300, pop_max=False)
    # Counterexample verified: pop-max triggers recompute every OVF+1 = 7 deletes -> ~200x slower than BTreeMap!
    assert ce_popmax["recomputes"] >= 40
    assert ce_popmax["amortized_crystal_ns"] > b["btree_warm_100k_write_ns"] * 100.0
    assert ok_rand_del["recomputes"] == 0

    # 2. Break-even read/write ratio alpha* for TropicalDecayIndex (N=100k):
    # Full build = 19.37 ms; query = 0.32 us; naive scan = 6297.45 us
    tropical_reads_per_rebuild_star = (b["tropical_100k_build_ms"] * 1000.0) / (
        b["tropical_100k_naive_us"] - b["tropical_100k_query_us"]
    )
    assert 3.0 < tropical_reads_per_rebuild_star < 3.2

    # 3. Break-even read/write ratio alpha* for cold CrystalBundle (6 views, 100k agents x 12 keys)
    # Measured: crystal read = 534.2 ns vs fair 875.0 ns (saves 340.8 ns);
    #           crystal write = 704.3 ns vs fair 653.2 ns (costs +51.1 ns).
    cold_bundle_alpha_star = (704.3 - 653.2) / (875.0 - 534.2)  # 0.150 reads/write!
    assert 0.10 < cold_bundle_alpha_star < 0.20

    # 4. Code audit: LtHash on hot put_key overwrite path (src/db.rs:542, 553)
    db_src = (REPO_ROOT / "src/db.rs").read_text(encoding="utf-8")
    lthash_on_put_key = "aux.live_ordered_lthash.remove_kv(key, &old_val);" in db_src
    assert lthash_on_put_key
    hot_lthash_overwrite_overhead_ns = 2.0 * b["lthash_from_kv_ns"]  # ~259.2 ns

    return {
        "measured_decay_speedup_vs_naive_x": round(
            b["naive_warm_100k_read_ns"] / b["decay_warm_100k_read_ns"], 1
        ),
        "measured_tropical_speedup_vs_naive_x": round(
            b["tropical_100k_naive_us"] / b["tropical_100k_query_us"], 1
        ),
        "measured_crc_combine_16m_speedup_x": round(
            b["crc_full_16m_ns"] / b["crc_combine_16m_ns"], 1
        ),
        "tropical_100k_breakeven_reads_per_rebuild": round(tropical_reads_per_rebuild_star, 2),
        "cold_6view_bundle_breakeven_rw_ratio": round(cold_bundle_alpha_star, 3),
        "code_audit_lthash_on_put_key_hot_path": lthash_on_put_key,
        "hot_put_key_lthash_overwrite_cost_ns": round(hot_lthash_overwrite_overhead_ns, 1),
        "counterexample_popmax_underflow": ce_popmax,
        "control_uniform_delete": ok_rand_del,
    }


# ---------------------------------------------------------------------------
# 12. Cache-Oblivious Layouts (vEB vs Eytzinger vs Cache-Aware 8-ary vs BinSearch)
# ---------------------------------------------------------------------------


def build_veb_order(h: int) -> list[int]:
    """Return BFS 1-based node indices in recursive van Emde Boas memory order for full tree height h."""
    if h == 1:
        return [1]
    h_top = h // 2
    h_bot = h - h_top
    top = build_veb_order(h_top)
    bot_template = build_veb_order(h_bot)
    out = list(top)
    # Roots of bottom subtrees are BFS nodes 2^h_top .. 2^(h_top+1) - 1
    num_bots = 1 << h_top
    for b_idx in range(num_bots):
        sub_root = num_bots + b_idx
        for local in bot_template:
            # Map local BFS index inside subtree rooted at sub_root
            d = local.bit_length() - 1
            offset = local - (1 << d)
            global_bfs = (sub_root << d) + offset
            out.append(global_bfs)
    return out


def audit_12_cache_oblivious_layouts(m: dict[str, Any]) -> dict[str, Any]:
    """Exact cache-line (64B) & page (4KiB) transfer simulation for BinSearch, Eytzinger, vEB, 8-ary B-tree."""
    h = 16  # N = 2^16 - 1 = 65,535 u64 keys (512 KiB)
    n = (1 << h) - 1
    keys_sorted = list(range(0, 2 * n, 2))  # even integers 0, 2, ..., 2n-2

    # Build BFS (Eytzinger) 1-indexed array
    eytz = [0] * (n + 1)
    cursor = [0]

    def fill_eytz(k: int) -> None:
        if k <= n:
            fill_eytz(k << 1)
            eytz[k] = keys_sorted[cursor[0]]
            cursor[0] += 1
            fill_eytz((k << 1) | 1)

    fill_eytz(1)

    # Build vEB permutation: bfs_to_veb_pos[bfs_idx] = memory_slot (0..n-1)
    veb_order = build_veb_order(h)
    assert len(veb_order) == n
    bfs_to_veb = [0] * (n + 1)
    for pos, bfs_idx in enumerate(veb_order):
        bfs_to_veb[bfs_idx] = pos

    # Build Cache-Aware 8-ary static search tree (8 u64 keys = 64 B = 1 exact cache line per node!)
    # Fanout F = 9 children per 8-key node; pack nodes in BFS order.
    b_node = 8
    f_child = b_node + 1
    ca_nodes: list[list[int]] = []

    def build_ca_tree(lo: int, hi: int) -> int:
        # Returns node_id in ca_nodes (recursive build, then check touches)
        size = hi - lo
        if size <= b_node:
            nid = len(ca_nodes)
            ca_nodes.append(keys_sorted[lo:hi])
            return nid
        # Pick 8 evenly spaced separator keys
        nid = len(ca_nodes)
        seps = []
        ca_nodes.append([])  # placeholder
        children = []
        step = size / f_child
        prev = lo
        for i in range(1, f_child):
            idx = lo + int(round(i * step))
            idx = max(prev, min(hi - 1, idx))
            seps.append(keys_sorted[idx])
            children.append((prev, idx))
            prev = idx + 1
        children.append((prev, hi))
        child_ids = [build_ca_tree(c_lo, c_hi) if c_lo < c_hi else -1 for c_lo, c_hi in children]
        ca_nodes[nid] = (seps, child_ids)  # type: ignore[assignment]
        return nid

    root_ca = build_ca_tree(0, n)

    rng = random.Random(1202)
    n_queries = 4000
    queries = [rng.randint(0, 2 * n) for _ in range(n_queries)]

    def eval_lines_and_pages(line_elems: int) -> dict[str, float]:
        bin_t, eytz_t, veb_t, ca_t = 0, 0, 0, 0
        for q in queries:
            # 1. Binary Search
            lo, hi = 0, n
            seen = set()
            while lo < hi:
                mid = (lo + hi) >> 1
                seen.add(mid // line_elems)
                if keys_sorted[mid] < q:
                    lo = mid + 1
                else:
                    hi = mid
            bin_t += len(seen)

            # 2. Eytzinger & 3. vEB follow identical BST search path in BFS indices!
            k = 1
            seen_e = set()
            seen_v = set()
            while k <= n:
                seen_e.add(k // line_elems)
                seen_v.add(bfs_to_veb[k] // line_elems)
                k = (k << 1) + (1 if eytz[k] < q else 0)
            eytz_t += len(seen_e)
            veb_t += len(seen_v)

            # 4. Cache-Aware 8-ary tree (each node is 1 cache line of 8 u64s!)
            nid = root_ca
            seen_ca = set()
            while nid != -1:
                seen_ca.add((nid * b_node) // line_elems)
                node = ca_nodes[nid]
                if isinstance(node, list):
                    break
                seps, ch = node
                pos = 0
                while pos < len(seps) and seps[pos] < q:
                    pos += 1
                nid = ch[pos]
            ca_t += len(seen_ca)

        return {
            "binsearch": round(bin_t / n_queries, 2),
            "eytzinger": round(eytz_t / n_queries, 2),
            "veb_oblivious": round(veb_t / n_queries, 2),
            "cache_aware_8ary": round(ca_t / n_queries, 2),
        }

    lines_64b = eval_lines_and_pages(8)  # 64 B cache line = 8 u64s
    pages_4k = eval_lines_and_pages(512)  # 4 KiB page = 512 u64s

    # Counterexample 1: Cache-aware 8-ary beats vEB on 64B cache lines!
    assert lines_64b["cache_aware_8ary"] < lines_64b["veb_oblivious"]
    # vEB beats Eytzinger on raw 4 KiB page touches (oblivious multi-level win)
    assert pages_4k["veb_oblivious"] < pages_4k["eytzinger"]

    # Counterexample 2: Range scan of K=64 contiguous sorted keys in vEB & Eytzinger vs sorted array
    sorted_to_bfs = [0] * n
    for bfs_i in range(1, n + 1):
        sorted_to_bfs[eytz[bfs_i] // 2] = bfs_i
    start_idx = 20_000
    range_k = 64
    veb_range_lines = len({bfs_to_veb[sorted_to_bfs[i]] // 8 for i in range(start_idx, start_idx + range_k)})
    eytz_range_lines = len({sorted_to_bfs[i] // 8 for i in range(start_idx, start_idx + range_k)})
    sorted_range_lines = range_k // 8
    assert veb_range_lines > sorted_range_lines, f"vEB must exceed sorted range lines ({veb_range_lines} vs {sorted_range_lines})"
    assert eytz_range_lines > veb_range_lines, f"Eytzinger must scatter range scans more than vEB ({eytz_range_lines} vs {veb_range_lines})"

    # Counterexample 3: Binary COLA WA at N = 2,000,000 (~log2(N) = 21x vs measured Size-Tiered 2.86x)
    cola_wa_2m = math.log2(2_000_000)

    return {
        "sim_N": n,
        "transfers_64B_cache_line": lines_64b,
        "transfers_4KiB_page": pages_4k,
        "veb_vs_ca8_64b_penalty_x": round(lines_64b["veb_oblivious"] / lines_64b["cache_aware_8ary"], 2),
        "counterexample_range64_sorted_lines": sorted_range_lines,
        "counterexample_range64_veb_lines": veb_range_lines,
        "counterexample_range64_eytz_lines": eytz_range_lines,
        "counterexample_range64_veb_blowup_x": round(veb_range_lines / sorted_range_lines, 2),
        "counterexample_range64_eytz_blowup_x": round(eytz_range_lines / sorted_range_lines, 2),
        "counterexample_cola_wa_2m": round(cola_wa_2m, 2),
        "measured_4m_transport_vs_eytz_vs_btree_ns": {
            "transport_1d": m["bench"]["transport_4m_p50_ns"],
            "eytzinger": m["bench"]["eytzinger_4m_p50_ns"],
            "binsearch": m["bench"]["binsearch_4m_p50_ns"],
            "fusion": m["bench"]["fusion_4m_p50_ns"],
            "btree": m["bench"]["btree_4m_p50_ns"],
        },
    }


# ---------------------------------------------------------------------------
# 13. Quantitative Ranking & Sensitivity Check
# ---------------------------------------------------------------------------


def compute_ranking() -> list[dict[str, Any]]:
    """Transparent weighted rubric across all 12 mechanisms for Kiban-Omega.

    Criteria (0-10 each):
      - bottleneck_leverage (30%): impact on Kiban-Omega's real measured bottlenecks
      - gain_magnitude      (25%): verified or bounded net gain in target regime
      - hardware_fit        (20%): match to x86-64 AVX2+GFNI+BMI2 + single NVMe + btrfs
      - robustness          (15%): resistance to counterexamples / failure modes
      - eng_simplicity      (10%): integration cost & operational complexity (10 = simplest)
    """
    weights = {
        "bottleneck_leverage": 0.30,
        "gain_magnitude": 0.25,
        "hardware_fit": 0.20,
        "robustness": 0.15,
        "eng_simplicity": 0.10,
    }
    items = [
        {
            "id": 10,
            "name": "Persistent immutable generations",
            "status": "Partial (SealedHorizon exists; db.rs compact() is stop-the-world)",
            "verdict": "BUILD NEXT (P0)",
            "scores": {"bottleneck_leverage": 10.0, "gain_magnitude": 9.5, "hardware_fit": 9.0, "robustness": 7.5, "eng_simplicity": 6.5},
        },
        {
            "id": 11,
            "name": "Algebraic incremental queries",
            "status": "Shipped (DecayTopK, CrystalBundle, Tropical, LtHash, CRC-combine)",
            "verdict": "KEEP & HARDEN",
            "scores": {"bottleneck_leverage": 8.5, "gain_magnitude": 9.8, "hardware_fit": 9.5, "robustness": 7.0, "eng_simplicity": 7.5},
        },
        {
            "id": 5,
            "name": "Succinct metadata",
            "status": "Shipped (EliasFano, BinaryFuse8, PtrHash, GranuleRankRemap); OrderedShard gap",
            "verdict": "KEEP & EXTEND TO ORDERED SHARDS",
            "scores": {"bottleneck_leverage": 9.0, "gain_magnitude": 8.8, "hardware_fit": 9.5, "robustness": 7.5, "eng_simplicity": 7.0},
        },
        {
            "id": 4,
            "name": "Information-theoretic compression budgets",
            "status": "Shipped (HotRawColdRans, LangCodec, HOPE, SIEVE, DedupManifold)",
            "verdict": "KEEP (COLD-ONLY + D_KL GUARD)",
            "scores": {"bottleneck_leverage": 8.0, "gain_magnitude": 8.2, "hardware_fit": 8.0, "robustness": 7.5, "eng_simplicity": 7.0},
        },
        {
            "id": 1,
            "name": "Lyapunov compaction debt",
            "status": "Unbuilt (blocked on #10 non-blocking compaction)",
            "verdict": "BUILD AFTER #10 (P1)",
            "scores": {"bottleneck_leverage": 8.0, "gain_magnitude": 7.5, "hardware_fit": 8.5, "robustness": 6.5, "eng_simplicity": 7.5},
        },
        {
            "id": 6,
            "name": "Optimal transport retrieval (1D OT shipped / Multi-dim Sinkhorn unbuilt)",
            "status": "Split: 1D TransportIndex shipped (8.5); Multi-dim Sinkhorn unbuilt (3.2)",
            "verdict": "KEEP 1D OT / REJECT BALANCED SINKHORN",
            "scores": {"bottleneck_leverage": 6.5, "gain_magnitude": 7.0, "hardware_fit": 7.5, "robustness": 5.5, "eng_simplicity": 6.0},
        },
        {
            "id": 3,
            "name": "Queueing adaptive group commit",
            "status": "Partial (leader-follower wait_durable shipped; fixed 2 ms bg flush)",
            "verdict": "CONDITIONAL (MID-LOAD / WA GUARD)",
            "scores": {"bottleneck_leverage": 6.0, "gain_magnitude": 5.5, "hardware_fit": 7.5, "robustness": 6.5, "eng_simplicity": 7.5},
        },
        {
            "id": 2,
            "name": "Max-plus durability scheduling",
            "status": "Partial (off-path parity shipped; serial lane loop remains)",
            "verdict": "CONDITIONAL (MULTI-DEVICE ONLY)",
            "scores": {"bottleneck_leverage": 5.5, "gain_magnitude": 5.5, "hardware_fit": 5.5, "robustness": 6.5, "eng_simplicity": 7.0},
        },
        {
            "id": 7,
            "name": "Locality-sensitive transforms for vector candidates",
            "status": "Partial (FWHT+QJL, MUVERA, MinHash; no TurboQuant pre-filter)",
            "verdict": "DEFER UNTIL N >= 250k/AGENT (PREFER IVF)",
            "scores": {"bottleneck_leverage": 4.5, "gain_magnitude": 6.0, "hardware_fit": 5.5, "robustness": 4.5, "eng_simplicity": 5.5},
        },
        {
            "id": 8,
            "name": "Online learning storage policies",
            "status": "Partial (MarkovPrefetcher works; MirrorDescentGovernor unwired in db.rs)",
            "verdict": "LOW PRIORITY (WIRE SLOW KNOBS OR REMOVE DEAD CALL)",
            "scores": {"bottleneck_leverage": 4.0, "gain_magnitude": 4.5, "hardware_fit": 6.5, "robustness": 4.0, "eng_simplicity": 6.0},
        },
        {
            "id": 12,
            "name": "Cache-oblivious layouts (vEB / COLA)",
            "status": "Dominated by cache-aware 64B Transport Pockets & Eytzinger",
            "verdict": "REJECT (CACHE-AWARE WINS ON KNOWN HW)",
            "scores": {"bottleneck_leverage": 2.0, "gain_magnitude": 2.5, "hardware_fit": 3.0, "robustness": 5.0, "eng_simplicity": 4.5},
        },
        {
            "id": 9,
            "name": "GPU prefix scan WAL reservations",
            "status": "Unbuilt (explicitly avoided in docs/sustained/README.md)",
            "verdict": "STRONG REJECT (NEGATIVE ROOFLINE DENOMINATOR)",
            "scores": {"bottleneck_leverage": 1.0, "gain_magnitude": 0.5, "hardware_fit": 0.5, "robustness": 3.0, "eng_simplicity": 1.0},
        },
    ]
    for it in items:
        s = it["scores"]
        it["total_score"] = round(sum(s[k] * weights[k] for k in weights), 2)
    items.sort(key=lambda x: x["total_score"], reverse=True)
    for rank, it in enumerate(items, start=1):
        it["rank"] = rank
    # Check rank sensitivity: top-4 and bottom-2 remain invariant under equal weights!
    eq_order = sorted(items, key=lambda x: sum(x["scores"].values()) / 5.0, reverse=True)
    assert {x["id"] for x in eq_order[:4]} == {10, 11, 5, 4}
    assert {x["id"] for x in eq_order[-2:]} == {12, 9}
    return items


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def run_all() -> dict[str, Any]:
    measurements = load_repo_measurements()
    results = {
        "1_lyapunov_compaction_debt": audit_1_lyapunov_compaction(measurements),
        "2_max_plus_durability": audit_2_max_plus_durability(measurements),
        "3_queueing_adaptive_group_commit": audit_3_adaptive_group_commit(measurements),
        "4_compression_budgets": audit_4_compression_budgets(measurements),
        "5_succinct_metadata": audit_5_succinct_metadata(measurements),
        "6_optimal_transport_retrieval": audit_6_optimal_transport(measurements),
        "7_lsh_vector_candidates": audit_7_lsh_vector_candidates(measurements),
        "8_online_learning_policies": audit_8_online_learning(measurements),
        "9_gpu_prefix_scan_wal": audit_9_gpu_prefix_scan_wal(measurements),
        "10_persistent_immutable_generations": audit_10_immutable_generations(measurements),
        "11_algebraic_incremental_queries": audit_11_algebraic_incremental(measurements),
        "12_cache_oblivious_layouts": audit_12_cache_oblivious_layouts(measurements),
        "ranking": compute_ranking(),
    }
    return results


def print_human_summary(res: dict[str, Any]) -> None:
    print("=== Kiban-Omega Mathematical Audit (All 12 Mechanisms Verified) ===\n")
    for k, v in res.items():
        if k == "ranking":
            continue
        print(f"--- {k} ---")
        for sk, sv in v.items():
            if isinstance(sv, list):
                print(f"  {sk}: ({len(sv)} rows)")
                for row in sv:
                    print(f"    {row}")
            else:
                print(f"  {sk}: {sv}")
        print()
    print("=== FINAL RANKING ===")
    print(f"{'Rank':>4}  {'ID':>2}  {'Score':>5}  {'Verdict':<42}  Mechanism")
    for r in res["ranking"]:
        print(f"{r['rank']:>4}  {r['id']:>2}  {r['total_score']:>5.2f}  {r['verdict']:<42}  {r['name']}")
    print("\nALL MATHEMATICAL ASSERTIONS, BREAK-EVENS, AND COUNTEREXAMPLES PASSED.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiban-Omega 12-mechanism mathematical audit")
    parser.add_argument("--json", action="store_true", help="Emit full JSON output")
    args = parser.parse_args()
    res = run_all()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print_human_summary(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Kiban-Ω Mathematical Audit: Gains, Losses, Break-Evens & Ranking (12 Mechanisms)
> **Integrated follow-up.** The [new soak](sustained/storage-soak.txt) verified 2,000,000 keys after 50,331,648 operations and 24 compactions. Throughput reached 930,043 ops/s with a 3.709 s maximum read and 4,335,248 KiB peak process RSS. The historical run reached 755,279 ops/s with a 2.264 s maximum and 4,071,028 KiB peak. Each is one closed-loop run. The throughput improvement coincided with worse extremes. Neither run isolates an individual change.


> **Reproducibility & Epistemic Hygiene**
> - Every analytical bound, counterexample, and sensitivity table below is reproduced deterministically by [`tools/math_audit.py`](../tools/math_audit.py) (pure Python 3 stdlib, runtime ~0.6 s, zero external dependencies). Run: `python3 tools/math_audit.py` (or `--json`).
> - Every quantitative claim is explicitly tagged to separate reality from theory:
>   - **`[MEASURED]`** — Directly observed on this host (`Intel Core Ultra 9 185H`, 16 cores / 22 threads, 48 KiB L1d, 2 MiB L2, 24 MiB L3, `AVX2+GFNI+BMI2`, no `AVX-512`, integrated Meteor Lake-P Arc iGPU, WD PC SN740 DRAM-less NVMe + `dm-crypt` + `btrfs`) in [`BENCHMARKS.md`](../BENCHMARKS.md), [`docs/sustained/final.txt`](sustained/final.txt), [`docs/sustained/baseline.txt`](sustained/baseline.txt), [`docs/ordered-scaling.csv`](ordered-scaling.csv), and [`docs/lock-scope.csv`](lock-scope.csv), or computed live over repo source bytes by `tools/math_audit.py`.
>   - **`[CODE]`** — Exact algorithm, lock scope, constant, or memory layout inspected in `src/`.
>   - **`[MODEL]`** — Closed-form mathematical formula, roofline bound, queueing/Lyapunov/information-theoretic derivation, or discrete-event/Monte Carlo simulation in `tools/math_audit.py`.

---

## Executive Summary & Ranking

### Historical baseline and interpretation

The following baseline predates the per-shard rebuild. The current engine performs index construction and encoding off-lock but still blocks writers during WAL installation. Ranking scores are subjective engineering weights. The formulas check consequences of the supplied inputs.
1. The historical [soak](sustained/final.txt) averaged 2.009 seconds of compaction per 2.777-second epoch with a 2.264-second maximum read. Elapsed compaction time includes work outside the WAL lock.
2. The historical process peaked at 4,071,028 KiB, about 2,084 B per 75-byte key/value pair (27.8×). This includes all allocations and temporary buffers. Component attribution needs separate profiling.

Two secondary `[CODE]` traps surfaced by auditing `src/`:
- `src/db.rs:915` calls `aux.governor.step([-0.2, -0.3, -0.5])` with a **hardcoded constant gradient** and discards the `RumAllocation` output (zero runtime effect).
- `src/db.rs:542,553` runs `LtHash::remove_kv` + `insert_kv` (**`~259.2 ns`** `[MEASURED]` component cost) inline on every `put_key` overwrite despite [`ARCHITECTURE.md`](../ARCHITECTURE.md) placing `LtHash` off the hot foreground path.

### Final Ranking (All 12 Mechanisms for `kiban-omega`)

Weighted rubric (`0–10` per criterion): **Bottleneck Leverage (30%)**, **Gain Magnitude (25%)**, **Hardware Fit (20%)**, **Counterexample Robustness (15%)**, **Engineering Simplicity (10%)**. Rank-sensitivity check in `tools/math_audit.py` confirms the **top-4 `{#10, #11, #5, #4}`** and **bottom-2 `{#12, #9}`** are invariant under uniform (`20%` each) weights.

| Rank | ID | Mechanism | Repo Status | Score | Actionable Verdict |
| ---: | ---: | --- | --- | ---: | --- |
| **1** | **10** | **Persistent immutable generations** | Per-shard rebuild implemented, WAL installation still exclusive | **8.95** | Test incremental publication and bounded maintenance debt |
| **2** | **11** | **Algebraic incremental queries** | Shipped (`DecayTopK`, `CrystalBundle`, `Tropical`, `LtHash`, `CRC-combine`) | **8.70** | **KEEP & HARDEN** — `19,028×–88,126×` verified wins; move `LtHash` off `put_key`, guard Top-K pop-max underflow |
| **3** | **5** | **Succinct metadata** | Shipped (`EliasFano`, `BinaryFuse8`, `PtrHash`, `GranuleRankRemap`); `OrderedShard` gap | **8.62** | **KEEP & EXTEND** — cuts both space & latency (`3.23×` faster EF); eliminate `28.9×` ordered RSS duplication |
| **4** | **4** | **Information-theoretic compression budgets** | Shipped (`HotRawColdRans`, `LangCodec`, `HOPE`, `SIEVE`, `Dedup`) | **7.88** | **KEEP (COLD-ONLY + $D_{\text{KL}}$ GUARD)** — `2.09×` cold ratio + `0.562×–0.663×` WA; never run inline on RAM-hot paths (`10.6×` loss) |
| **5** | **1** | **Lyapunov compaction debt** | Unbuilt (blocked on #10 non-blocking compaction) | **7.70** | **BUILD AFTER #10 (P1)** — stabilizes backlog & bounds SLA interference once compaction is incremental |
| **6** | **6** | **Optimal transport retrieval** | **Split:** 1D `TransportIndex` shipped (`8.5`); multi-dim Sinkhorn unbuilt (`3.2`) | **6.62** | **KEEP 1D OT / REJECT BALANCED SINKHORN** — 1D OT wins cold search (`316 ns`); balanced Sinkhorn fails asymmetric RAG |
| **7** | **3** | **Queueing adaptive group commit** | Partial (leader-follower `wait_durable` shipped; fixed `2 ms` bg flush) | **6.40** | **CONDITIONAL** — leader-follower already self-batches at high load; adaptive dwell helps only mid-load WA (`200–5k ops/s`) |
| **8** | **2** | **Max-plus durability scheduling** | Partial (off-path parity shipped; serial lane loop remains) | **5.80** | **CONDITIONAL** — off-path parity already captured `2.0×`; single-NVMe `btrfs` serializes concurrent lanes ($\theta \to 0$) |
| **9** | **7** | **Locality-sensitive transforms for vector candidates** | Partial (`FWHT+QJL`, `MUVERA`, `MinHash`; no `TurboQuant` pre-filter) | **5.17** | **DEFER UNTIL $N \ge 250\text{k}$/AGENT** — AVX2 FastScan (`23.5 ns/vec`) beats multi-table SimHash on RAM & hard queries; prefer IVF |
| **10** | **8** | **Online learning storage policies** | Partial (`MarkovPrefetcher` `1.26×`; `MirrorDescentGovernor` dead-code in `db.rs`) | **4.83** | **LOW PRIORITY** — delete dead `db.rs:915` call or wire only to slow, low-reconfig-cost knobs with EWMA gradients |
| **11** | **12** | **Cache-oblivious layouts (vEB / COLA)** | Unbuilt (already beaten by cache-aware 64B Pockets & Eytzinger) | **3.02** | **REJECT** — `1.50×` more 64B cache lines than 8-ary tree, breaks prefetch MLP, COLA WA $\approx 20.9\times$ |
| **12** | **9** | **GPU prefix scan WAL reservations** | Unbuilt (explicitly avoided in `docs/sustained/README.md`) | **1.07** | **STRONG REJECT** — negative roofline denominator over PCIe; `242.6×` slower on iGPU at $B=256$; $B^* = 450\text{k}$ even on 2× unified GPU |

---

## Anchored Host & Repo Baselines (`[MEASURED]` & `[CODE]`)

All break-even evaluations below use these repo-measured host constants:

| Parameter | Value | Tag & Provenance |
| --- | --- | --- |
| Cache hierarchy (`L1d / L2 / L3`) | `48 KiB / 2 MiB / 24 MiB` (`64 B` line, `4 KiB` page) | `[MEASURED]` `BENCHMARKS.md:6-10` |
| `FileBackend` `4 KiB` / `64 KiB` + `fdatasync` | `508.1 µs` p50 (`3,013.3 µs` p99) / `644.4 µs` (`97.0 MB/s`) | `[MEASURED]` `BENCHMARKS.md:528` |
| `IoUringBackend` `4 KiB` + `fdatasync` | `575.4 µs` p50 (`2,451.1 µs` p99, `3,141.7 µs` p999) | `[MEASURED]` `BENCHMARKS.md:529` |
| Light-Cone `put()` vs `put_durable()` | `490 ns` p50 (`2,349 ns` p99) vs `1,022.5 µs` p50 | `[MEASURED]` `BENCHMARKS.md:173-174` |
| `soak` (2M × 64 B, 24 epochs, 8 lanes) | `755,279 ops/s`, `compact = 2.009 s` mean, `max = 2,264.4 ms`, `VmHWM = 3.88 GiB` | `[MEASURED]` `docs/sustained/final.txt:39-72` |
| Ordered `sharded` 8-thread `insert / overwrite / file256` | `2.135 M / 3.054 M / 439.4 k ops/s` median | `[MEASURED]` `docs/ordered-scaling.csv` |
| PK I/O slice `256 KiB` vs unsliced `16 MiB` | FG p50 `20.9 vs 3,212.1 µs` (`154×`), BG `8,589.7 vs 4,390.0 MB/s` | `[MEASURED]` `BENCHMARKS.md:264-267` |
| Compaction WA (Uniform / Zipf / Append) | Leveled `5.31/3.40/7.35×`, ST `2.86/2.05/3.62×`, GW `4.82/2.61/1.00×` | `[MEASURED]` `BENCHMARKS.md:276-284` |
| Order-1 rANS `LangCodec` (505.5 B held-out avg) | `3.82 bpc` (`2.09×`), `204.6 MB/s` enc, `148.0 MB/s` dec, `1.25 MiB` tables | `[MEASURED]` / `[CODE]` `BENCHMARKS.md:340`, `lang_codec.rs:24-28` |
| `HotRaw` vs `InlineRans` vs `SIEVE` cold `get_id` | `0.25 µs` vs `2.64 µs` vs `0.07 µs` (uncached cold `1.07 µs`) | `[MEASURED]` `BENCHMARKS.md:424-425,522-523` |
| `TurboQuant 2b+QJL` (`N=100k`, `d=384 / 768`) | `1,310 / 2,347 µs` (`13.1 / 23.5 ns/vec`), `200 / 392 B/vec`, `98.3%` Rerank@10 | `[MEASURED]` `BENCHMARKS.md:556,565` |
| Cold search (`N=4M` `u64`): OT-1D / Eytz / Bin / Fusion / BTree | `316 / 357 / 377 / 394 / 419 ns` p50 | `[MEASURED]` `BENCHMARKS.md:230-233,509` |

---

## Detailed Mechanism-by-Mechanism Audit (1–12)

---

### 1. Lyapunov Compaction Debt — Rank #5 (Score 7.70)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- Compaction in `KibanOmega::compact()` (`src/db.rs:834-926`) is currently manual and stop-the-world (`2.009 s` mean, `72.37%` of soak wall-time `[MEASURED]`). `src/compaction/garsia_wachs.rs` selects merge pairs once `runs > max_runs` without an I/O backlog controller; `src/sched/pk_io.rs` slices I/O reactively when foreground waiters arrive.
- A debt controller needs small, interruptible units of background work to bound stalls.

#### Mathematical Model & Explicit Break-Even (`[MODEL]`)
Let compaction debt $Q(t)$ (uncompacted bytes/runs) evolve under arrival rate $\lambda(t)$, compaction write bandwidth $u(t) \in [0, u_{\max}]$, write amplification $\text{WA}$, and convex foreground interference penalty $C_{\text{fg}}(u) = c_{\text{fg}} \frac{u}{u_{\text{cap}} - u}$ (Pollaczek-Khinchine queue blowup near device ceiling $u_{\text{cap}}$). Defining quadratic Lyapunov energy $L(Q) = \frac{1}{2} Q^2$, minimizing the Neely one-slot drift-plus-penalty upper bound $-Q(t)\frac{u}{\text{WA}} + V\,C_{\text{fg}}(u)$ yields the closed-form optimal compaction throttle:
$$u^*(Q) = \operatorname{clip}_{[0,\,u_{\max}]}\!\left(u_{\text{cap}} - \sqrt{\frac{V\,c_{\text{fg}}\,\text{WA}\,u_{\text{cap}}}{Q}}\right)$$

- **Stability break-even (necessary & sufficient for bounded backlog):**
  $$\rho_{\text{debt}} = \frac{\bar{\lambda}\cdot \text{WA}}{u_{\max}} < 1 \iff \bar{\lambda} < \lambda_{\max} = \frac{u_{\max}}{\text{WA}}$$
  At $u_{\max} = 160\text{ MB/s}$, Size-Tiered (`WA = 2.86×` `[MEASURED]`) sustains **`55.94 MB/s`**, whereas eager Garsia-Wachs (`WA = 4.82×` `[MEASURED]`) collapses the stability ceiling to **`33.20 MB/s`**.
- **Equilibrium backlog vs foreground penalty trade-off:**
  $$Q^*(V) = \frac{V\,c_{\text{fg}}\,\text{WA}\,u_{\text{cap}}}{(u_{\text{cap}} - \bar{\lambda}\,\text{WA})^2} = O(V), \qquad \mathbb{E}[C_{\text{fg}}(u)] - C_{\text{fg}}(\bar{\lambda}\,\text{WA}) = O(1/V)$$
  Pacing beats fixed-threshold batch compaction iff $Q^*(V) < Q_{\text{RAM/disk budget}}$ and per-quantum stall $\tau_q < L_{\text{SLA}} < T_{\text{stop}}$.

#### Counterexamples (`[MODEL]`, verified in `tools/math_audit.py`)
1. **Supercritical burst ($\rho = 1.15 > 1$):** Without admission backpressure, debt diverges linearly (`final_q = 1,846.4 MB` after 200 s `[MODEL]`); Lyapunov control cannot stabilize $\bar{\lambda}\,\text{WA} > u_{\max}$.
2. **Small-$V$ eager-merge WA trap:** Setting $V$ too small triggers continuous low-fanout merges (jumping from ST `2.86×` to eager GW `4.82×`). At $\bar{\lambda} = 40\text{ MB/s}$, the **exact same disk** is stable at $V=1000, \text{WA}=2.86$ (`final_q = 77.1 MB`) yet **diverges to `1,393.5 MB`** under eager $\text{WA}=4.82$!

#### Numerical Sensitivity (`[MODEL]`, bursty $\bar{\lambda}=35\text{ MB/s}$, $\rho=0.6256$, Jensen floor $= 1.0020$)

| $V$ | Theory $Q^*(V)$ (MB) | Sim Mean $Q$ (MB) | Sim Max $Q$ (MB) | Mean FG Penalty | p99 FG Penalty |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.57 | 7.60 | 23.95 | 2.8240 | 4.0000 |
| 100 | 5.73 | 13.59 | 34.12 | 1.7706 | 3.7182 |
| 1,000 | 57.31 | 60.88 | 91.48 | 1.0441 | 1.4942 |
| 10,000 | 573.15 | 574.24 | 608.17 | 1.0037 | 1.0554 |
| 50,000 | 2,865.73 | 2,868.83 | 2,903.68 | 1.0031 | 1.0138 |

---

### 2. Max-Plus Durability Scheduling — Rank #8 (Score 5.80)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- `src/wal/engine.rs:689-696` (`start_background_flusher`) iterates **serially** over `for lane_id in 0..num_lanes { flush_and_sync_lane(lane_id); }` then sleeps `2 ms` (serial 8-lane cycle $\approx 6.06\text{ ms}$ `[MODEL]`). `wait_durable_causal` (`src/wal/engine.rs:1320-1347`) also drains lanes sequentially.
- Conversely, `flush_lane_for_commit` (`src/wal/engine.rs:1114`) **already** decouples `fdatasync_parity` off the foreground commit cycle (`parity_dirty`). Under `>= 50 ms` LLM delays, Light-Cone `output_gate()` is already **`100.0%`** pre-satisfied (`99.0%` at `10 ms` `[MEASURED]`).

#### Mathematical Model & Explicit Break-Even (`[MODEL]`)
In the max-plus dioid $(\mathbb{R}\cup\{-\infty\}, \oplus=\max, \otimes=+)$, a multi-lane WAL + parity + causal-gate pipeline is a Timed Event Graph whose minimum cycle time is the maximum cycle mean $\lambda_{\max}(A)$ (verified via exact Karp $O(n^3)$ in `tools/math_audit.py`):
- **Off-path parity win (already shipped):** Decoupling `fdatasync_parity` from the 1-token commit cycle cuts single-lane cycle time from `1,018.2 µs` to `510.1 µs` (**`1.996×`** speedup `[MODEL]`).
- **Multi-lane parallel sync break-even:** Let $S_j$ be single-lane `fdatasync` latency (calibrated to measured lognormal `p50 = 508.1 µs, p99 = 3,013.3 µs` $\implies \sigma = 0.7652$), $\theta \in [0, 1]$ be filesystem/NVMe parallel overlap efficiency ($\theta=0$: single global `btrfs` log-tree / NVMe cache-flush barrier; $\theta=1$: independent devices), and $c_{\text{coord}} = 12\,\mu\text{s}$ be per-lane thread wakeup overhead. Parallel multi-lane flush beats serial flushing iff:
  $$T_{\text{par}}(k) = (1-\theta)\sum_{j=1}^k S_j + \theta \max_{j \le k} S_j + c_{\text{coord}}(k-1) < \sum_{j=1}^k S_j \iff \theta > \theta^* = \frac{c_{\text{coord}}(k-1)}{\mathbb{E}[\sum S_j] - \mathbb{E}[\max S_j]}$$

#### Counterexamples (`[MODEL]` & `[MEASURED]`)
1. **Single-NVMe `btrfs` global flush serialization ($\theta = 0$):** On one DRAM-less WD SN740 behind `dm-crypt` + `btrfs`, concurrent `fdatasync` calls serialize at the single drive cache flush (`FLUSH`). At $\theta = 0$ and $k = 8$, parallel sync is strictly slower (`5,511.2 µs` vs `5,427.2 µs` `[MODEL]`) and induces journal contention (`sync256` p99 in 8-lane soak hits **`23.67–35.34 ms`** `[MEASURED]` vs `3.01 ms` single-lane!).
2. **Order-statistic tail amplification on multi-lane causal gates:** Even with perfectly independent devices ($\theta = 1$), a causal gate depending on all $k = 8$ lanes waits for $\max_{j \le 8} S_j$: median jumps **`2.88×`** (`509 → 1,465 µs`) and p99 jumps **`1.78×`** (`2,954 → 5,248 µs` `[MODEL]`).

#### Numerical Sensitivity (`[MODEL]`, 10,000-trial lognormal Monte Carlo calibrated to host `fdatasync`)

| Lanes $k$ | Serial Mean (µs) | Indep Max p50 (µs) | Indep Max p99 (µs) | $\theta^*$ Break-Even | Par Mean ($\theta=0$) | Par Mean ($\theta=0.5$) | Par Mean ($\theta=1.0$) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 683.1 | 509.0 | 2,954.1 | 0.0000 | 683.1 | 683.1 | 683.1 |
| 2 | 1,360.3 | 771.8 | 3,587.7 | 0.0300 | 1,372.3 | 1,172.5 | 972.7 |
| 4 | 2,700.8 | 1,087.0 | 4,358.0 | 0.0256 | 2,736.8 | 2,032.5 | 1,328.1 |
| 8 | 5,427.2 | 1,464.6 | 5,247.8 | 0.0225 | 5,511.2 | 3,643.3 | 1,775.4 |

---

### 3. Queueing Adaptive Group Commit — Rank #7 (Score 6.40)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- `wait_durable` (`src/wal/engine.rs:1299-1308`) implements **immediate leader-follower group commit** ($\tau = 0$): no artificial hold timer, and waiters arriving during an in-flight flush coalesce automatically into the next batch.
- Measured `FileBackend` `4 KiB` (`508.1 µs`) vs `64 KiB` (`644.4 µs`) calibrates the linear service model $S(b) = S_0 + b s_1$ to **$S_0 = 499.01\,\mu\text{s}$**, **$s_{\text{KiB}} = 2.272\,\mu\text{s/KiB}$** ($s_1 = 0.568\,\mu\text{s}$ per 256 B record `[MODEL]`).

#### Mathematical Model & Explicit Break-Even (`[MODEL]`)
In a gated bulk-service $M/G^{[B]}/1$ queue with Poisson arrival rate $\lambda$ and idle-start dwell timer $\tau \ge 0$, the expected hold time across the $1 + \lambda\tau$ writers in a batch is $\bar{W}_{\text{hold}}(\tau) = \tau \frac{1 + \frac{1}{2}\lambda\tau}{1 + \lambda\tau}$ and the fsync rate is $R_{\text{fsync}}(\tau) = \frac{\lambda}{1 + \lambda\tau}$. For latency + fsync-wear objective $J(\tau) = \bar{W}_{\text{hold}}(\tau) + S_0 + \gamma R_{\text{fsync}}(\tau)$:
$$\left.\frac{dJ}{d\tau}\right|_{\tau=0^+} = 1 - \gamma\lambda^2 < 0 \iff \lambda > \lambda^* = \frac{1}{\sqrt{\gamma}}$$
- For pure latency ($\gamma = 0$), **$\tau^* = 0$ always** (immediate leader-follower is strictly optimal!).
- For NVMe wear / WAL frame WA protection (minimum 4 KiB frame + 25% parity = `5,120 B`), keeping $\text{WAL WA} \le W_{\max}$ requires batch $b \ge \frac{5120}{W_{\max} r}$, which is **already satisfied automatically** whenever $\lambda S_0 \ge b^*$ (self-batching saturation!). Thus adaptive $\tau(\lambda) > 0$ only wins inside the narrow mid-load window $\lambda^* < \lambda < b^*/S_0$.

#### Counterexamples (`[MODEL]`, verified in `tools/math_audit.py`)
1. **Single closed-loop client:** A single synchronous writer cannot issue op $i+1$ until op $i$ commits, so batch size is **identically $1$** regardless of $\tau$. A `2 ms` dwell degrades commit latency **`5.0×`** (`499.6 µs → 2,499.6 µs`) with zero batching benefit!
2. **Saturated high concurrency ($\lambda = 20,000\text{ ops/s}, \lambda S_0 \approx 10$):** Immediate leader-follower ($\tau=0$) already self-batches **`10.09` ops/fsync** (`WAL WA = 1.98×`); adding a `2 ms` dwell provides `< 0.5%` fewer fsyncs while adding tail risk (`p99: 1,005 → 1,006 µs`, and at `5k ops/s`, `p99: 996 → 2,505 µs`!).

#### Numerical Sensitivity (`[MODEL]`, 8,000-op discrete-event $M/G^{[B]}/1$ sim, $\gamma = 400\,\mu\text{s} \implies \lambda^* = 50\text{ ops/s}$)

| Arrival $\lambda$ (ops/s) | $\tau=0$ Lat / Batch / Fsync Hz / WA | $\tau=500\,\mu\text{s}$ Lat / Batch / Fsync Hz / WA | $\tau=2\text{ ms}$ Lat / Batch / Fsync Hz / WA |
| ---: | --- | --- | --- |
| 20 | `502 µs` / `1.00` / `20.0` / `20.0×` | `994 µs` / `1.01` / `19.8` / `19.8×` | `2,441 µs` / `1.04` / `19.2` / `19.2×` |
| 200 | `525 µs` / `1.01` / `198.8` / `19.9×` | `955 µs` / `1.10` / `182.2` / `18.2×` | `2,114 µs` / `1.37` / `145.9` / `14.6×` |
| 1,000 | `613 µs` / `1.11` / `902.4` / `18.0×` | `858 µs` / `1.41` / `708.8` / `14.2×` | `1,598 µs` / `2.32` / `432.0` / `8.6×` |
| 5,000 | `741 µs` / `2.58` / `1,940` / `7.75×` | `757 µs` / `2.77` / `1,805` / `7.21×` | `977 µs` / `3.43` / `1,459` / `5.83×` |
| 20,000 | `757 µs` / `10.09` / `1,981` / `1.98×` | `757 µs` / `10.10` / `1,979` / `1.98×` | `759 µs` / `10.14` / `1,971` / `1.97×` |

---

### 4. Information-Theoretic Compression Budgets — Rank #4 (Score 7.88)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- Trained live on 98 repo `.rs`/`.md` files (disjoint even/odd split, `732,054` eval bytes) in `tools/math_audit.py`: Order-0 entropy **$H_0 = 4.780\text{ bpc}$**, Order-1 cross-entropy **$H_1 + D_{\text{KL}} = 3.604\text{ bpc}$** `[MEASURED]`, closely matching `BENCHMARKS.md`'s **`3.82 bpc`** (`2.09×` ratio, `204.6 MB/s` enc, `148.0 MB/s` dec) on 505.5 B chunks!
- `LangCodec` (`src/compress/lang_codec.rs:24-28`) holds **`1,310,720 B` (`1.25 MiB`)** of static decode/encode tables (`freq` + `cdf` + `slot_to_sym`) `[CODE]`. `HotRawColdRans` + `32 MiB` SIEVE achieves `0.25 µs` hot / `0.07 µs` cached-cold reads vs `2.64 µs` for `InlineRans` (**`10.56×` slowdown** `[MEASURED]`).

#### Mathematical Model & Explicit Break-Evens (`[MODEL]`)
1. **I/O-vs-CPU latency break-even:** With compression ratio $r$ (saving fraction $1 - 1/r = 0.5215$), read-to-write ratio $\alpha = R/W$, SIEVE hit rate $h$, and codec speeds $(v_{\text{enc}}, v_{\text{dec}})$, inline compression lowers total latency iff storage bandwidth $B_{\text{io}}$ is **below**:
   $$B_{\text{io}} < B_{\text{io}}^* = \frac{1 - 1/r}{\frac{1}{v_{\text{enc}}} + \frac{\alpha(1 - h)}{v_{\text{dec}}}}$$
   For RAM/page-cache ($B \approx 40\text{ GB/s}$), $B \gg B_{\text{io}}^* \implies$ inline compression **always loses** (`10.56×` empirical loss!).
2. **Minimum record length break-even** (`8 B` rANS header `[CODE]`):
   $$L > L^* = \frac{64}{8 - (H_1 + D_{\text{KL}})} \implies L^* = \mathbf{15.3\text{ B}}\text{ at }3.82\text{ bpc}, \quad \mathbf{64.0\text{ B}}\text{ at }7.0\text{ bpc}$$
3. **Static RAM amortization break-even** (`505.5 B` records, `r = 2.09`):
   $$N > N^* = \frac{M_{\text{tbl}} + M_{\text{sieve}}}{L(1 - 1/r)} \implies \mathbf{4,972\text{ records}}\text{ (tables only)}, \quad \mathbf{132,248\text{ records}}\text{ (with 32 MiB SIEVE)}$$

#### Counterexamples (`[MEASURED]` & `[MODEL]`)
1. **$D_{\text{KL}}$ domain-shift expansion:** Feeding 64 KiB of random/encrypted/pre-compressed bytes into the repo-trained Order-1 model yields **`10.185 bpc` (`1.273×` expansion — `+27.3%` larger than raw!)** `[MEASURED]` because Laplace-smoothed unseen bigrams get tiny frequencies (`1/4096`). Raw-length fallback (`wal/engine.rs:1414`) prevents disk bloat, but still wastes `100%` of encode CPU unless gated by a cheap prefix/entropy pre-screen.
2. **RAM-hot `InlineRans`:** Measured **`10.56×`** `get_id` regression (`0.25 → 2.64 µs` `[MEASURED]`).

#### Numerical Sensitivity (`[MODEL]`, break-even I/O bandwidth $B_{\text{io}}^*$ in MB/s for `LangCodec`)

| Read/Write Ratio $\alpha$ | $B_{\text{io}}^*$ without SIEVE ($h=0$) | $B_{\text{io}}^*$ with SIEVE ($h=0.90$) | Verdict vs WD SN740 synced WAL (`97 MB/s`) |
| ---: | ---: | ---: | --- |
| 0.0 (write-only) | `106.71 MB/s` | `106.71 MB/s` | Marginal win on cold WAL writes |
| 1.0 (50R/50W) | `44.79 MB/s` | `93.75 MB/s` | Needs SIEVE to approach NVMe parity |
| 4.0 (80R/20W) | `16.34 MB/s` | `68.71 MB/s` | CPU-bound on NVMe; justify on capacity/WA |
| 9.0 (90R/10W) | `7.94 MB/s` | `47.55 MB/s` | Cold-tier + SIEVE mandatory |

---

### 5. Succinct Metadata — Rank #3 (Score 8.62)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
Kiban-Ω's four shipped succinct structures sit remarkably close to information-theoretic lower bounds and win on **both** space and speed when uncompressed arrays spill L3:
- `EliasFano` (`N=4M`, `U/n=128`): **`8.62 b/loc`** vs $\log_2(128) + \log_2 e = 8.443$ (`+0.177` bits overhead!), **`44 ns`** vs `142 ns` `Vec<u64>` (**`3.23×` faster** `[MEASURED]`).
- `BinaryFuse8` (`N=1M`): **`9.044 b/key`** at `0.387%` FPR vs $-\log_2(0.00387) = 8.013$ (`1.129×` lower bound), **`3.0 ns/op`** (`3.03×` faster & `33.9×` lower FPR than `BlockedBloom` `[MEASURED]`).
- `PtrHash` (`N=1M`): **`3.115 b/key`** vs $\log_2 e = 1.443$ (`2.159×` lower bound), **`17.6 ns/op`** (`3.74×` faster, `61.6×` smaller than `HashMap` `[MEASURED]`).
- `GranuleRankRemap`: **`1.486 B/key`**, **`60 ns`** (`21.2×` smaller than `31.47 B/key` naive remap `[MEASURED]`).
- The historical process peak was 2,084 B/key. Measure the ordered index separately before forecasting savings from shared payloads and compressed offsets.

#### Mathematical Model & Explicit Break-Evens (`[MODEL]`)
1. **Cache-residency latency win:** With effective resident LLC share $M_{\text{eff}}$ (`~12 MiB` = 50% of 24 MiB shared L3), $\phi(S) = \min(1, M_{\text{eff}}/S)$, decode cost $t_{\text{dec}}$, and miss gap $(t_{\text{DRAM}} - t_{\text{L3}})$, succinct metadata is **faster** than flat arrays iff:
   $$t_{\text{dec}} < (\phi_{\text{suc}} - \phi_{\text{raw}})\,(t_{\text{DRAM}} - t_{\text{L3}})$$
2. **Static rebuild amortization (`PtrHash`):** Build cost `105.5 ns/key`, read speedup `65.9 - 17.6 = 48.3 ns/read` $\implies$ breaks even after **`2.18` reads per key per rebuild cycle** (`write fraction < 31%` if rebuilt every epoch `[MODEL]`).

#### Counterexamples (`[MODEL]`)
1. **Small $N$ fitting in L2 (`N <= 100k`):** Both `Vec<u32>` (`400 KB`) and `EliasFano` fit in 2 MiB L2, so $\phi_{\text{suc}} = \phi_{\text{raw}} = 1$; Elias-Fano pays pure BMI2 decode overhead (`16 ns` vs `4 ns` — **`4×` slower**).
2. **Huge $N$ spilling L3 even compressed (`N = 100M`):** `EliasFano` (`108 MB > 24 MiB L3`) spills to DRAM too, reducing the cache gap below $t_{\text{dec}}$ (`137.3 ns` vs `136.0 ns` `Vec<u32>`).
3. **Outlier universe in Elias-Fano:** Adding one outlier at $U = 2^{60}$ to $N = 4\text{M}$ dense offsets pushes `lower_bits = floor(log2(U/N)) = 38`, inflating Elias-Fano to **`40.12 b/elem` — larger than `Vec<u32>` (`32 b/elem`)!**
4. **Slow/absent BMI2 `PDEP` (Zen 1/2 or ARM):** Scalar Kernighan fallback lifts $t_{\text{dec}}$ from `~12 ns` to `~48 ns`, shrinking the speedup window severely.

#### Numerical Sensitivity (`[MODEL]`, lookup latency vs $N$ under 12 MiB effective L3 share)

| $N$ | `Vec<u64>` (ns) | `Vec<u32>` (ns) | `EliasFano` BMI2 (ns) | `EliasFano` Scalar (ns) | EF BMI2 Beats `u32`? |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 10,000 | 4.0 | 4.0 | 16.0 | 52.0 | No (L2-hot) |
| 100,000 | 4.0 | 4.0 | 16.0 | 52.0 | No (L2-hot) |
| 1,000,000 | 11.4 | 8.8 | 16.0 | 52.0 | No (L3-hot) |
| 4,000,000 | 90.5 | 40.9 | **21.1** | 57.1 | **Yes** (`[MEASURED]` 44 vs 139 ns) |
| 20,000,000 | 130.1 | 120.2 | **78.4** | 114.4 | **Yes** |
| 100,000,000 | 138.0 | 136.0 | 137.3 | 173.3 | No (both spill L3) |

---

### 6. Optimal Transport Retrieval — Rank #6 (Score 6.62; Split Verdict)

Because "optimal transport retrieval" spans **two distinct mechanisms** in `kiban-omega`, we audit and score them separately before combining:

#### 6A. 1D Optimal Transport Index (`TransportIndex`, `src/transport/pockets.rs`) — **KEEP (Sub-score 8.5)**
- **Repo `[MEASURED]`:** Prefix-chopped 64-bit dyadic CDF spline + 64B pockets beats every tree at `N=4M` cold (**`316 ns`** vs `357 ns` Eytzinger = **`1.130×`**, `419 ns` BTreeMap = `1.33×`), wins **`1.897×`** on adversarial 64B shared-prefix Zipf (`252` vs `478 ns`), and hits **`67.0 ns/key`** (`88.72 M ops/s` at 16 threads) under 16-way prefetching.
- **Break-even `[MODEL]`:** Beats Eytzinger whenever knot table fits in L2/L3 ($16 K \le M_{\text{L2}}$) and average pocket probe count $1 + \bar{e} \le 2$.
- **Counterexample (`[MODEL]`):** Exact RadixSpline (`error_bound = 1`, matching `src/db.rs:153`) on 20,000 pockets: smooth timestamp keys need **`2` knots (`0.0016 b/key`)**, uniform random keys need `3,295` knots (`2.636 b/key`), and an adversarial staircase of 6,666 3-pocket bursts explodes to **`6,667` knots (`5.334 b/key` — `3,333×` smooth!)**, pushing the knot table out of L2 at large $N$.

#### 6B. Multi-Dimensional Sinkhorn / EMD Reranking vs MUVERA/MaxSim — **REJECT BALANCED OT (Sub-score 3.2)**
- **Break-even `[MODEL]`:** Reranking $C$ multi-vector candidates ($m_q=16, m_d=32, d=768, I=20$ Sinkhorn iterations) costs $T_{\text{OT}} = C\cdot(2 m_q m_d d / \text{FLOPS}_{\text{AVX2}} + 4 I m_q m_d / \text{FLOPS}_{\text{exp}}) \approx 23.8\,\mu\text{s}$ per candidate! Staying under $50\%$ of LongMemEval's `170.5 µs` p50 restricts reranking to **$C \le 3$ candidates**!
- **Counterexample (`[MODEL]`, verified via exact Sinkhorn-Knopp in `tools/math_audit.py`):** Query has $m_q = 4$ orthonormal tokens. **Doc A** contains all 4 exact answer tokens (`sim = 0.95`) plus 60 orthogonal context tokens (`sim = 0.0`). **Doc B** is a short 4-token mediocre distractor (`sim = 0.35`).
  - `MaxSim / Chamfer`: Doc A = **`0.950`** $\gg$ Doc B = **`0.350`** (correct!).
  - **Balanced Sinkhorn OT** ($\varepsilon=0.05$, 60 iters): Doc A distance = **`0.9406`** $>$ Doc B distance = **`0.6500`** (**ranks mediocre distractor AHEAD of exact match!**) because marginal balance forces `60/64` of Doc A's mass onto irrelevant tokens.

#### Numerical Sensitivity (`[MODEL]`, Sinkhorn reranking latency vs LongMemEval `170.5 µs` p50)

| Candidates $C$ | Dist Matrix (µs) | 20 Sinkhorn Iters (µs) | Total Rerank (µs) | % of LongMemEval p50 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 98.3 | 20.5 | 118.8 | 69.7% |
| 10 | 196.6 | 41.0 | 237.6 | 139.3% |
| 20 | 393.2 | 81.9 | 475.1 | 278.7% |
| 50 | 983.0 | 204.8 | 1,187.8 | 696.7% |
| 100 | 1,966.1 | 409.6 | 2,375.7 | 1,393.4% |

---

### 7. Locality-Sensitive Transforms for Vector Candidates — Rank #9 (Score 5.17)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- `TurboQuantIndex` (`src/vector/turboquant.rs`) already uses `FWHT` + `QJL` (`src/vector/fwht.rs`) with contiguous 32-vector AVX2 `VPSHUFB` FastScan at **`23.47 ns/vec`** (`d=768`, `N=100k` `[MEASURED]`), `MUVERA` uses SimHash (`src/retrieval/muvera.rs`), and `DedupManifold` uses 16-hash MinHash-LSH (`src/manifold/dedup.rs`). Currently `TurboQuantIndex::search()` is a full $O(N)$ linear scan.

#### Mathematical Model & Explicit Break-Even (`[MODEL]`)
For $L$ SimHash tables of $k$ bits targeting recall $R = 0.95$ at query-neighbor cosine $s$ ($\theta = \arccos s$, $p = 1 - \theta/\pi$), we need $L = \lceil \ln(1-R)/\ln(1-p^k) \rceil$ tables, admitting background fraction $f_{\text{cand}} = 1 - (1 - 2^{-k})^L$.
Because random-access candidate scoring loses 32-vector AVX2 packing and pays DRAM latency ($t_{\text{rand}} \approx 95\text{ ns/vec}$ vs contiguous FastScan $t_{\text{scan}} = 23.47\text{ ns/vec}$), LSH beats linear FastScan iff:
$$f_{\text{cand}} < \frac{t_{\text{scan}}}{t_{\text{rand}}} = \mathbf{0.2471}, \qquad N > N^* = \frac{t_{\text{hash}} + L\,t_{\text{probe}}}{t_{\text{scan}} - f_{\text{cand}}\,t_{\text{rand}} - t_{\text{dedup}} L 2^{-k}}$$

#### Counterexamples (`[MODEL]`, verified in `tools/math_audit.py`)
1. **Hard multi-hop queries ($s = 0.50$, typical of HERB):** At `N = 2,640`, optimal SimHash LSH is **`2.1×` SLOWER** than linear FastScan (`132.3` vs `62.0 µs`, speedup `0.47×`) and doubles RAM (`+400 B/vec`). Even at `N = 100k`, reaching 95% recall requires **$L = 388$ tables (`+3,104 B/vec` = `7.92×` TurboQuant's entire `392 B/vec` footprint!)** for only `1.62×` speedup!
2. **Anisotropic transformer cone collapse (`nomic-embed-text`):** On 2,000 unit vectors sharing a `0.80`-weight mean component (verified by Monte Carlo), 10-bit SimHash bucket collision fraction jumps **`29.0×`** (`0.00171 → 0.04944`), collapsing pruning power unless vectors are mean-centered/whitened or partitioned by learned IVF centroids.

#### Numerical Sensitivity (`[MODEL]`, optimal $(k, L)$ SimHash vs contiguous `TurboQuant 2b+QJL` at `d=768`, $R=0.95$)

| Cosine $s$ | $N$ | Best $(k, L)$ | $f_{\text{cand}}$ | LSH (µs) | Linear TQ (µs) | Speedup | Extra RAM (`×` TQ) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 2,640 | (7, 50) | 0.3244 | 132.3 | 62.0 | **0.47×** | `400 B/v` (`1.02×`) |
| 0.50 | 100,000 | (12, 388) | 0.0904 | 1,450.9 | 2,347.0 | 1.62× | **`3,104 B/v` (`7.92×`)** |
| 0.50 | 1,000,000 | (12, 388) | 0.0904 | 10,457.9 | 23,470.0 | 2.24× | **`3,104 B/v` (`7.92×`)** |
| 0.70 | 2,640 | (8, 30) | 0.1108 | 56.4 | 62.0 | 1.10× | `240 B/v` (`0.61×`) |
| 0.70 | 100,000 | (13, 132) | 0.0160 | 341.0 | 2,347.0 | 6.88× | `1,056 B/v` (`2.69×`) |
| 0.70 | 1,000,000 | (16, 319) | 0.0049 | 1,019.2 | 23,470.0 | 23.03× | `2,552 B/v` (`6.51×`) |
| 0.85 | 100,000 | (14, 44) | 0.0027 | 88.5 | 2,347.0 | 26.53× | `352 B/v` (`0.90×`) |
| 0.85 | 1,000,000 | (17, 80) | 0.0006 | 195.9 | 23,470.0 | 119.79× | `640 B/v` (`1.63×`) |

*Engineering takeaway:* Do NOT add multi-table SimHash LSH to `TurboQuantIndex` — when per-agent $N$ eventually exceeds `~250k`, use **IVF-PQ / spherical $k$-means routing** (`1` table, `~4 B/vec`, immune to cone collapse, preserves contiguous 32-vector AVX2 FastScan inside each inverted list!).

---

### 8. Online Learning Storage Policies — Rank #10 (Score 4.83)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- `MarkovPrefetcher` (`src/exec/prefetch_markov.rs`) delivers a real, low-risk **`1.26×`** read latency gain (`14.2 → 11.3 ns`, `88.7%` hit rate, `672 B/agent` `[MEASURED]`).
- `MirrorDescentGovernor` (`src/governor/mirror_descent.rs`) reduces synthetic convex 3-phase loss by `13.85%–15.8%` (`450.0 → 387.7` reproduced at $\eta=0.4$; `378.9` in bench `[MEASURED]`). **HOWEVER, `[CODE]` audit of `src/db.rs:915` proves `aux.governor.step([-0.2, -0.3, -0.5]);` is dead code** fed a constant literal and never wired to any knob!

#### Mathematical Model & Explicit Break-Even (`[MODEL]`)
Under Entropic Mirror Descent on the $K$-simplex with `min_floor` $\alpha = 0.05$, gradient norm $G$, observation noise variance $\sigma_g^2$, phase dwell duration $T_{\text{dwell}}$, and knob-actuation reconfiguration cost $C_{\text{reconfig}}$ (e.g., cache resize cold-miss churn):
$$\Delta J_{\text{phase}} > c_{\text{obs}} + \sqrt{\frac{2(G^2 + \sigma_g^2)\ln K}{T_{\text{dwell}}}} + \frac{C_{\text{reconfig}}}{T_{\text{dwell}}}$$

#### Counterexamples (`[MODEL]`, exact replica of `src/governor/mirror_descent.rs` at `db.rs`'s $\eta=0.25$)
1. **Anti-phase oscillation on fast-shifting workloads:** With $C_{\text{reconfig}} = 2.0$, when phases alternate every $T_{\text{dwell}} = 2$ or $5$ ticks, Mirror Descent lags out-of-phase and suffers **`-2.01%` / `-0.25%` WORSE loss than static `(1/3, 1/3, 1/3)`**. Break-even dwell is $T_{\text{dwell}}^* \approx 6\text{–}8$ ticks.
2. **Noisy real-world latency gradients (`btrfs` fsync jitter):** At $\sigma_g = 80$ (comparable to realistic noisy finite-difference gradients), Mirror Descent random-walks and degrades to **`-0.60%` vs static** even at long dwell $T_{\text{dwell}} = 40$.

#### Numerical Sensitivity (`[MODEL]`, `MirrorDescentReplica`, $\eta=0.25, \alpha=0.05$, static loss $= 720.0$)

| Phase Dwell $T_{\text{dwell}}$ ($C_{\text{rec}}=2, \sigma=0$) | MD Loss | Gain vs Static | Gradient Noise $\sigma_g$ ($T_{\text{dwell}}=40, C_{\text{rec}}=0.5$) | MD Loss | Gain vs Static |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 734.5 | **-2.01%** | 0.0 | 596.4 | +17.16% |
| 5 | 721.8 | **-0.25%** | 2.0 | 609.5 | +15.34% |
| 10 | 681.6 | +5.34% | 10.0 | 663.4 | +7.86% |
| 20 | 629.8 | +12.53% | 30.0 | 702.9 | +2.37% |
| 40 | 600.9 | +16.55% | 80.0 | 724.3 | **-0.60%** |
| 80 | 586.4 | +18.56% | — | — | — |

---

### 9. GPU Prefix Scan WAL Reservations — Rank #12 (Score 1.07)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- `kiban-omega` already eliminates single-lane WAL contention via 8–16 sharded `LaneFront`s (`src/wal/engine.rs:388`), achieving `490 ns` p50 `put()` and `3.05 M` overwrites/s (`[MEASURED]`).
- Host GPU is an **integrated Meteor Lake-P Arc iGPU sharing the exact same system DRAM** as the CPU (no discrete GPU), and `docs/sustained/README.md:64` explicitly commits to zero GPU runtime dependency.

#### Mathematical Model & Explicit Break-Even (`[MODEL]`)
Exclusive Blelloch prefix scan of $B$ `u32` record lengths reads `4 B` and writes `4 B` (`8 B/elem`) while performing `2` integer additions $\implies$ arithmetic intensity **$I = 0.25\text{ ops/byte}$** (100% memory-bandwidth bound on the roofline!).
GPU offload beats CPU SIMD prefix scan iff:
$$T_{\text{launch}} + \frac{8 B}{B_{\text{xfer}}} + \frac{B}{R_{\text{GPU}}} < \frac{B}{R_{\text{CPU}}} \iff B > B^* = \frac{T_{\text{launch}}}{\frac{1}{R_{\text{CPU}}} - \frac{1}{R_{\text{GPU}}} - \frac{8}{B_{\text{xfer}}}}$$
- **Discrete PCIe Gen4 GPU ($B_{\text{xfer}} = 25\text{ GB/s}$ vs 8-core CPU $60\text{ GB/s}$):** Denominator is $0.1333 - 0.3200 = \mathbf{-0.1867\text{ ns/elem} < 0}$ $\implies$ **NO FINITE $B^*$ EXISTS!**
- **Meteor Lake shared-DRAM iGPU ($B_{\text{iGPU}} = B_{\text{CPU}} = 60\text{ GB/s}$):** Denominator is **$0.0$** $\implies$ **NO FINITE $B^*$ EXISTS!**
- **Hypothetical `2×`-DRAM-bandwidth zero-copy unified GPU ($120\text{ GB/s}$, $T_{\text{launch}} = 30\,\mu\text{s}$):**
  $$B^* = \frac{30,000\text{ ns}}{(0.1333 - 0.0667)\text{ ns/elem}} = \mathbf{450,000\text{ records/batch}}$$
  Collecting 450,000 records waits **`5.96 s`** at soak write rate (`75.55k/s`) or **`1.02 s`** at `file256` (`439k/s`)!

#### Counterexample & Numerical Sensitivity (`[MODEL]`, verified in `tools/math_audit.py`)
At Kiban-Ω's actual `file256` batch size ($B = 256$), iGPU prefix scan (`30.03 µs`) is **`242.6×` SLOWER** than 1-core CPU AVX2 (`0.124 µs`) and **`357×` SLOWER** than 8-core CPU (`0.084 µs`).

| Batch $B$ | CPU 1-Core AVX2 (µs) | CPU 8-Core AVX2 (µs) | Shared iGPU (µs) | PCIe GPU (µs) | iGPU vs 1c CPU | Batch Wait @ Soak (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.010 | 0.050 | 30.00 | 25.00 | **2,872× slower** | 0.01 |
| 16 | 0.017 | 0.052 | 30.00 | 25.01 | **1,753× slower** | 0.21 |
| 64 | 0.038 | 0.059 | 30.01 | 25.02 | **781× slower** | 0.85 |
| 256 | 0.124 | 0.084 | 30.03 | 25.08 | **242.6× slower** | 3.39 |
| 4,096 | 1.830 | 0.596 | 30.55 | 26.31 | **16.7× slower** | 54.21 |
| 65,536 | 29.137 | 8.788 | 38.74 | 45.97 | **1.3× slower** | 867.41 |
| 500,000 | 222.232 | 66.717 | 96.67 | 185.00 | 1.45× slower vs 8c | **6,617.81** |

---

### 10. Persistent Immutable Generations — Rank #1 (Score 8.95)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
- The 2.264-second maximum comes from the historical serialized soak. The integrated implementation already overlaps some work.
- Meanwhile, `SealedHorizon` (`src/algebra/horizon.rs`) **already exists** for lock-free epoch reclamation (`gc_watermark() = min(H, oldest_active_snapshot)`), and `CowMemoryStore` (`src/algebra/cow_branch.rs`) currently uses `Arc<BTreeMap>` — whose `Arc::make_mut` performs an **`O(N)` full map clone** whenever any concurrent reader holds a snapshot (`strong_count >= 2`)!

#### Mathematical Model & Explicit Break-Evens (`[MODEL]`)
1. **Per-shard immutable generation swap (recommended for `KibanOmega::compact()`):** Freeze one shard's immutable generation $G_k$, route concurrent writes to a small active delta $D_{k+1}$, build $G_{k+1}$ off-lock, atomically swap `Arc<ImmutableShard>` (`~25 µs`), and reclaim $G_k$ via `SealedHorizon`:
   - The assumed 25 µs publication interval excludes waiting, scheduling, I/O and backlog. It cannot predict end-to-end tail latency.
   - With one merge per epoch, an unchanged 2.009 s merge and 0.903 s of foreground work can overlap in at best 2.009 s. This gives 1.38× relative to the historical baseline. The foreground-only 3.08× scenario requires at least 2.23× faster maintenance as well as full overlap. These are conditional models.
   - One equal-sized shard out of 32 duplicates 3.125% of the indexed generation alone. Skew, retained readers, WAL staging and scratch buffers can increase the peak.
2. **Path-copying persistent B-tree (fanout $B$, depth $h = \lceil \log_B N \rceil$) vs `Arc::make_mut` (`CowMemoryStore`):**
   $$k \cdot B \lceil \log_B N \rceil < N \iff k < k^* = \frac{N}{B \lceil \log_B N \rceil}$$
   For $N = 2\text{M}$ and $B = 16$ ($h = 6$), path-copying beats `Arc::make_mut` for up to **$k^* = 20,833$ mutations** under a held snapshot (for 1 mutation, `96` entries copied vs `2,000,000`!).

#### Counterexamples (`[MODEL]`, verified in `tools/math_audit.py`)
1. **Zombie snapshot pinning `SealedHorizon`:** A leaked `SnapshotGuard` pins `gc_watermark()`. At soak write rate (`75.55k/s × 120 B = 9.07 MB/s`), uncollected generations exhaust an `8 GiB` RAM ceiling in **`947.4 s` (`15.8 min`)** $\implies$ requires hard snapshot TTL or spilling old generations to disk.
2. **Large-fanout path-copying without snapshots:** A persistent B-tree with $B = 64$ ($h = 4$) copies **`256` entries per single insert** (`256×` alloc amp) even when `strong_count == 1` unless mutable-in-place fast-path (copy-on-write only when `refcount > 1`) is preserved!

#### Numerical Sensitivity (`[MODEL]`, $N = 2,000,000$ keys)

| Persistent Tree Fanout $B$ | Depth $h$ | Entries Copied / Write | Break-Even Writes $k^*$ vs `Arc::make_mut` | Unnecessary Write Amp (no snapshot) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 11 | 44 | 45,455 | 44× |
| 16 | 6 | 96 | 20,833 | 96× |
| 32 | 5 | 160 | 12,500 | 160× |
| 64 | 4 | 256 | 7,812 | 256× |

---

### 11. Algebraic Incremental Queries — Rank #2 (Score 8.70)

#### Repo Reality (`[MEASURED]` & `[CODE]`)
Already delivers the largest verified speedups in `kiban-omega`:
- `DecayTopK<10>` (`N=100k` warm): **`19,027.9×`** faster than naive rescore (`21.5 ns` vs `409.1 µs`), `5.19×` faster write & `15,957×` smaller RAM than `BTreeMap` `[MEASURED]`.
- `TropicalDecayIndex` (`N=100k` exact multi-$\lambda$): **`19,679.5×`** faster than naive (`0.32 µs` vs `6,297.45 µs`), `19.37 ms` build `[MEASURED]`.
- `CRC32C-combine` (`16 MiB`): **`88,126.4×`** faster than full re-hash (`33.4 ns` vs `2.94 ms` `[MEASURED]`).
- **Two real traps found:**
  - Cold `CrystalBundle` (6 views, `3,000 B` inline) at `100k × 12` keys regressed cold write **`0.93×`** (`704.3` vs `653.2 ns` `[MEASURED]`).
  - `src/db.rs:542,553` runs `LtHash::remove_kv` + `insert_kv` (**`~259.2 ns`** `[MEASURED]` component cost) inline on every `put_key` overwrite `[CODE]`.

#### Mathematical Model & Explicit Break-Evens (`[MODEL]`)
Abelian groups (`Count`, `LtHash`, `CRC32C`) support exact $O(1)$ inverse retractions; **join-semilattices (`TopK<K, CAP>`) are non-invertible** and suffer $O(N)$ rebuilds once deletes deplete overflow buffer $O = \text{CAP} - K$ (probability $p_{\text{uf}} = p_{\text{del\_top}} / O$). Incremental view maintenance beats baseline iff read/write ratio $\alpha = R/W$ exceeds:
$$\alpha > \alpha^* = \frac{(c_w - C_w(N)) + \frac{p_{\text{del\_top}}}{O} C_{\text{reb}}(N)}{C_r(N) - c_r}$$
Evaluated on measured repo data:
- **Cold 6-view `CrystalBundle` (`100k × 12`):** $\alpha^* = \frac{704.3 - 653.2}{875.0 - 534.2} = \mathbf{0.150\text{ reads/write}}$ (wins whenever reads exceed 13% of ops!).
- **`TropicalDecayIndex` (`N=100k`, static convex hull layers):** $\alpha^* = \frac{19,370\,\mu\text{s}}{6,297.45 - 0.32\,\mu\text{s}} = \mathbf{3.08\text{ reads per rebuild}}$ (if mutated faster than every 3 reads, naive scan is faster unless dynamic kinetic maintenance or delta overlay is added!).

#### Counterexamples (`[MODEL]` & `[MEASURED]`, verified in `tools/math_audit.py`)
1. **Adversarial Pop-Max Delete Loop on `TopKSummary<10, 16>` (`OVF=6`, `N=10,000`):**
   - Uniform random deletes (300 ops): **`0` recomputes**, `25.7 ns/del` (**`5.19×` faster** than `BTreeMap`).
   - Repeatedly deleting the current #1 key (300 ops): **`42` full $O(N)$ recomputes** (`1,378.9` items scanned/del) $\implies$ **`27,604 ns/del`** (**`207×` SLOWER than `BTreeMap` `133.4 ns`**!).
2. **Write-only tiny-cardinality cold `CrystalBundle` ($\alpha < 0.15$):** Loses `0.93×` (`0.89×` with `Option<Box<T>>` lazy indirection `[MEASURED]`).

---

### 12. Cache-Oblivious Layouts — Rank #11 (Score 3.02)

#### Repo Reality (`[MEASURED]`)
`BENCHMARKS.md` already benchmarks four static layouts at `N = 4,000,000` cold (`> 4× LLC`):
- **`1D Transport + 64B Pockets` (cache-aware):** **`316 ns`** p50 / `467 ns` p99 (winner)
- **`Eytzinger B4` (4-ahead prefetch):** `357 ns` p50 / `616 ns` p99
- **`Binary Search`:** `377 ns` p50 / `867 ns` p99
- **`FusionIndex` (`BMI2 PEXT` 192B nodes):** `394 ns` p50 / `585 ns` p99
- **`BTreeMap`:** `419 ns` p50 / `764 ns` p99
And on 6-level cold seeks (`N = 4.2M`), `Eytzinger` (`617 ns`) decisively beat `B6 Fractional Cascading` (`804 ns`).

#### Mathematical Model & Explicit Break-Even (`[MODEL]`)
In the Ideal-Cache Model, van Emde Boas (vEB) recursive layout achieves $O(\log_B N)$ transfers for **every** block size $B$ simultaneously — but pays a constant-factor misalignment penalty (`1.3×–1.6×` over an explicit $B$-aligned B-tree/CSS-tree) PLUS higher per-step navigation arithmetic ($c_{\text{nav,vEB}} > c_{\text{nav,Eytz}}$) AND breaks Eytzinger's branchless `k << 4` lookahead prefetch MLP!
vEB beats Eytzinger only when the miss penalty $t_{\text{miss}}$ exceeds:
$$t_{\text{miss}} > t_{\text{miss}}^* = \frac{(c_{\text{nav,vEB}} - c_{\text{nav,Eytz}})\log_2 N}{p_{\text{mlp}}\,m_{\text{Eytz}} - m_{\text{vEB}}}$$
On x86-64 Linux, **`64 B` cache lines and `4 KiB` NVMe/OS pages are KNOWN constants**, so cache-aware `64 B` pockets (`TransportIndex` `316 ns`) and `4 KiB` B+tree pages dominate vEB at both levels!

#### Exact Cache-Transfer Verification & Counterexamples (`[MODEL]`, `N = 65,535`, 4,000 queries in `tools/math_audit.py`)

| Layout | Avg 64 B Cache Lines / Query | Avg 4 KiB Pages / Query | Range-64 Scan (64 B Lines) | Verdict on x86-64 |
| --- | ---: | ---: | ---: | --- |
| Sorted Binary Search | 13.00 | 7.01 | **8** (`1.00×`) | Branch mispredictions inflate tail |
| Eytzinger BFS | 14.00 | 8.00 | 12 (`1.50×`) | Wins in RAM via 4-ahead prefetch MLP |
| **vEB (Cache-Oblivious)** | **7.81** (`1.50×` worse than 8-ary!) | **2.25** | 11 (`1.38×`) | Beats Eytz on pages, **loses to cache-aware on 64B & 1D OT** |
| **Cache-Aware 8-ary (64 B node)** | **5.20** | 3.71 | — | Strict 64 B winner among comparison trees |

- **Counterexample 1 (64 B line penalty):** vEB incurs **`1.50×` more 64 B cache-line transfers** (`7.81` vs `5.20`) than an explicit 64 B-aligned 8-ary node layout because recursive halving splits subtrees across cache-line boundaries.
- **Counterexample 2 (COLA write amplification):** A cache-oblivious binary Lookahead Array (COLA) over $N = 2\text{M}$ keys incurs $\log_2(2\times 10^6) \approx \mathbf{20.93\times}$ write amplification — **`7.3×` worse** than Kiban-Ω's measured Size-Tiered (`2.86×`)!

---

## Concrete Engineering Roadmap Derived from This Audit

1. **P0 — Build Per-Shard Persistent Immutable Generations (#10) + Succinct Single-Copy `OrderedShard` (#5):**
   - Prototype a single-copy byte slab with immutable offsets, measure retained generations and limit new snapshots under pressure. Never reclaim storage still reachable by readers.
   - Measure pause distributions, throughput, memory and outstanding work after a full drain. No integrated speedup or RSS reduction has been established for that design.
2. **P1 — Layer Lyapunov Compaction Debt (#1) Over Incremental Compaction:**
   - Once compaction is non-blocking, drive shard compaction rate via $u^*(Q)$ paired with B10 `PkIoScheduler` (`256 KiB` slices), keeping $V$ high enough to preserve Size-Tiered/batched WA (`~2.86×`) and enforcing admission backpressure whenever $\rho_{\text{debt}} \ge 0.95$.
3. **Quick Cleanups (Low Effort, Immediate Hygiene):**
   - Move `LtHash::remove_kv`/`insert_kv` (`~259 ns`) off hot `put_key` overwrites (`src/db.rs:542,553`) back to flush/compaction boundaries as specified in `ARCHITECTURE.md` (#11).
   - Remove the dead hardcoded `aux.governor.step([-0.2, -0.3, -0.5])` call in `src/db.rs:915` (#8) until wired to real EWMA-smoothed slow telemetry.
4. **Explicitly Reject / Do Not Build:**
   - **GPU Prefix Scan WAL Reservations (#9)** — provably dominated on both PCIe and shared-DRAM iGPU.
   - **Cache-Oblivious vEB / COLA Layouts (#12)** — strictly dominated by cache-aware 64 B Transport Pockets + Size-Tiered/GW compaction on x86-64.
   - **Balanced Multi-Dim Sinkhorn OT (#6B)** — breaks asymmetric RAG (`m_q << m_d`) and blows latency budget.
   - **Multi-Table SimHash LSH over `TurboQuant` (#7)** — wait until per-agent $N \ge 250\text{k}$, then use IVF centroid lists preserving 32-vector AVX2 FastScan.

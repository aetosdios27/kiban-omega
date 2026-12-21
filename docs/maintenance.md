# Bounded Compaction & Flush Debt Scheduler (`maintenance`)

Module: [`src/maintenance.rs`](../src/maintenance.rs)  
The public scheduler is available through `WalEngine::compact_next_dirty_lane`.
Pass the same trained codec as the database. Each call selects at most one lane
using newly appended WAL bytes since open. A successful scan retires only the
captured debt. Concurrent writes remain pending and failures retain work for retry.
A return of None can also mean backoff. The scheduler does not track pre-open
records or subtract work performed by the separate full compactor, so mixing
these calls can cause redundant scans. It skips the ordered-tier rebuild and
dedup refresh. The default full compactor is unchanged.

The adapter tracks scan demand, not physical garbage or unsynced bytes.
A lane can require a full rewrite even for a small ticket. Hard write admission
and the flush policy illustrated below remain optional building blocks. They
are not enforced on foreground writes.

## Overview

`MaintenanceScheduler` manages per-lane flush and compaction debt across `num_lanes` independent lanes with five core guarantees:

1. **Exact dirty-debt accounting**: Every lane tracks `dirty_bytes = unclaimed_bytes + in_flight_bytes`. Dirty debt increases only on writes (`admit_write` / `record_dirty_unbounded`) and is retired **only** when a flush or compaction succeeds for the accounted bytes (`complete_success` or `retire_unclaimed`).
2. **Lyapunov-style weighted work budget**: Per-tick budget interpolates smoothly from `base_tick_budget_bytes` to `max_tick_budget_bytes` with debt pressure, and slices are allocated using a normalized weighted Lyapunov gradient so higher-weight or fuller-relative-to-capacity lanes drain faster while minimizing queue energy.
3. **Starvation avoidance**: Any eligible lane with unclaimed dirty debt whose wait age reaches `max_starvation_ticks` receives a hard scheduling override (`ScheduleReason::StarvationAvoidance`) regardless of write floods on other lanes. When another non-starved lane is critically near high-water, the override slice is capped to `min_quantum_bytes` to prevent starvation rescues from stalling urgent lanes.
4. **Hard high-water backpressure**: `admit_write` enforces both per-lane (`hard_high_water_bytes`) and global (`global_hard_high_water_bytes`) caps with checked `u64` arithmetic and **zero state mutation** on rejection.
5. **Failure accounting & bounded backoff**: Hard failures (`IoError`, `Full`, `Timeout`, `Corruption`, `Other`) retire zero bytes, restore the ticket's accounted bytes back to `unclaimed_bytes`, record per-kind counters, and apply overflow-safe exponential backoff capped at `max_backoff_ticks`.

## Mathematical Model

For lanes $l \in [0, N)$ with positive weight $w_l > 0$, soft watermark $S_l$, hard watermark $H_l$, dirty debt $D_l$, and unclaimed debt $U_l = D_l - F_l$ (where $F_l$ is in-flight ticketed debt):

- **Conservation invariants** (checked by `check_invariants()`):
  - $D_l = U_l + F_l$
  - $\text{global\_dirty} = \sum_l D_l$, $\text{global\_in\_flight} = \sum_l F_l$
  - $\text{admitted}_l = \text{retired}_l + D_l$
  - $F_l$ equals the exact sum of active `WorkTicket::accounted_bytes()` for lane $l$
  - $U_l > 0 \iff \text{waiting\_since\_tick}_l$ is `Some(_)`
- **Lyapunov potential**:
  $$L(Q) = \frac{1}{2} \sum_{l=0}^{N-1} w_l \left(\frac{D_l}{S_l}\right)^2$$
- **Selection gradient** (deterministic tie-break: largest wait age, then smallest `lane_id`):
  $$g_l = w_l \cdot \tilde{u}_l + \gamma \cdot \max(0, \tilde{u}_l - 1)^2, \qquad \tilde{u}_l = \frac{U_l}{S_l}$$
  plus a soft linear age bias $\alpha \cdot (\text{age}_l / A_{\max})$ below the hard starvation ceiling.
- **Dynamic tick budget**:
  $$p = \max\!\left(\text{clamp}\!\left(\frac{D_{\text{global}} - S_{\text{global}}}{H_{\text{global}} - S_{\text{global}}}, 0, 1\right),\; \max_l \text{clamp}\!\left(\frac{D_l - S_l}{H_l - S_l}, 0, 1\right)\right)$$
  $$B_{\text{tick}} = B_{\text{base}} + \text{round}\big((B_{\text{max}} - B_{\text{base}}) \cdot p\big)$$
- **Per-lane weighted quantum**:
  When multiple eligible lanes exist, lane $l$ gets `round(B_tick * g_l / sum(g))`, clamped to `[min_quantum_bytes, max_quantum_bytes]`, `unclaimed_bytes`, and `remaining_tick_budget`. A single eligible lane receives up to `min(unclaimed_bytes, max_quantum_bytes, remaining_tick_budget)`.
- **Exponential backoff**:
  For consecutive hard failures $k \ge 1$:
  $$\text{delay}(k) = \min\!\left(\text{backoff\_base\_ticks} \cdot 2^{\min(k - 1, 30)},\; \text{max\_backoff\_ticks}\right)$$
  `degraded` flips to `true` when $k \ge \text{degraded\_threshold}$ and resets (along with `consecutive_failures` and `backoff_until_tick`) on the first completion that retires $> 0$ bytes.
- **Anti-masking rules**:
  - `FailureKind::Cancelled` restores bytes to `unclaimed_bytes` and increments cancellation counters without incrementing `consecutive_failures` or adding backoff.
  - Zero-progress completions (`complete_success(ticket, 0, tick)`) retire zero bytes, increment `zero_progress_completions`, preserve `consecutive_failures` and backoff, and restore the prior `waiting_since_tick` so a stalled backend returning `Ok(0)` cannot mask starvation or clear failures.
  - Over-flushed bytes (`flushed_bytes > ticket.accounted_bytes()`) are **not** silently retired; they are returned in `CompletionReport::excess_flushed_bytes` so the caller must retire them explicitly via `retire_unclaimed`.
  - Forged, mismatched, or double-completed tickets return `Err(SchedulerError::InvalidTicket { .. })` without mutating any live ticket.

## Per-Lane API Summary

| Stage | Method | Behavior |
|---|---|---|
| Construct | `MaintenanceScheduler::new(config)` | Validates all lane/global/budget/quantum/backoff bounds. |
| Write (gated) | `admit_write(lane_id, bytes, now_tick)` | Checks per-lane & global hard caps before mutating state; returns `Admission { pressure, .. }` or `BackpressureError`. |
| Write (ungated) | `record_dirty_unbounded(lane_id, bytes, now_tick)` | Records already-committed dirty bytes (e.g., recovery replay); flags `over_limit_records` if past cap; still rejects `u64` overflow. |
| Schedule | `schedule_next(now_tick)` | Selects next eligible lane (starvation override or Lyapunov weighted) and reserves a `#[must_use] WorkTicket`. |
| Targeted claim | `begin_lane_work(lane_id, max_bytes, now_tick)` | Claims up to `max_bytes` on a specific lane while respecting backoff and `max_in_flight_tickets`. |
| Retire (ticketed) | `complete_success(ticket, flushed_bytes, now_tick)` | Retires `min(flushed_bytes, accounted_bytes)`, returns remainder, reports excess without auto-retiring it. |
| Fail (ticketed) | `complete_failure(ticket, kind, now_tick)` | Retires 0 bytes, restores `accounted_bytes`, updates failure counters and exponential backoff. |
| Cancel / recover | `cancel_ticket`, `abandon_ticket_by_id`, `reclaim_stale_tickets` | Releases in-flight bytes back to `unclaimed_bytes` without retiring debt. |
| Direct flush | `retire_unclaimed(lane_id, flushed_bytes, now_tick)` | For unticketed synchronous flushes (`wait_durable`/`sync_all`); never touches bytes held by active tickets. |
| Direct failure | `record_failure(lane_id, kind, now_tick)` | Records an unticketed flush failure without retiring debt. |
| Tuning | `set_lane_weight(lane_id, weight)` | Dynamically updates a lane's positive Lyapunov weight. |
| Observability | `snapshot()`, `lane_snapshot(lane_id)`, `lyapunov_energy()`, `pressure_level(lane_id)`, `should_throttle(lane_id)`, `is_backpressured(lane_id, bytes)`, `check_invariants()` | Read-only inspection and invariant checking. |

## Example: Wiring into a Multi-Lane WAL

Wrap `MaintenanceScheduler` in a `Mutex` (it performs no internal locking and takes `&mut self`). Use a monotonic logical tick (for example, `elapsed_ms` or an atomic flush-round counter):

```rust
use std::io;
use std::sync::Mutex;
use kiban_omega::maintenance::{
    BackpressureError, FailureKind, LaneConfig, MaintenanceConfig, MaintenanceScheduler,
};

struct WalMaintenance {
    sched: Mutex<MaintenanceScheduler>,
}

impl WalMaintenance {
    fn new(num_lanes: usize) -> Self {
        let mut cfg = MaintenanceConfig::new_uniform(num_lanes);
        cfg.lanes[0] = LaneConfig {
            weight: 2.0, // hot/latency-sensitive lane
            soft_high_water_bytes: 512 * 1024,
            hard_high_water_bytes: 2 * 1024 * 1024,
            max_in_flight_tickets: 1, // matches serialized io_states[lane]
        };
        Self {
            sched: Mutex::new(MaintenanceScheduler::new(cfg).expect("valid config")),
        }
    }

    /// 1. Foreground write path: admit before appending to LaneFront.
    fn admit_wal_write(&self, lane_id: usize, encoded_bytes: u64, tick: u64) -> io::Result<()> {
        let mut sched = self.sched.lock().unwrap();
        match sched.admit_write(lane_id, encoded_bytes, tick) {
            Ok(_adm) => Ok(()),
            Err(BackpressureError::LaneHighWater { retry_after_ticks, .. })
            | Err(BackpressureError::GlobalHighWater { retry_after_ticks, .. }) => {
                Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!("WAL backpressure active; retry after {retry_after_ticks} ticks"),
                ))
            }
            Err(e) => Err(io::Error::new(io::ErrorKind::InvalidInput, e)),
        }
    }

    /// 2. Background flusher round: drain work up to the tick's Lyapunov budget.
    fn run_bg_round(
        &self,
        tick: u64,
        mut flush_lane: impl FnMut(u16, u64) -> io::Result<u64>,
    ) {
        // Reclaim any ticket abandoned by a panicking worker before scheduling.
        {
            let mut sched = self.sched.lock().unwrap();
            let _ = sched.reclaim_stale_tickets(32, tick);
        }

        loop {
            let ticket = {
                let mut sched = self.sched.lock().unwrap();
                match sched.schedule_next(tick) {
                    Some(t) => t,
                    None => break,
                }
            };

            // Perform disk I/O completely outside the scheduler mutex.
            let res = flush_lane(ticket.lane_id() as u16, ticket.accounted_bytes());

            let mut sched = self.sched.lock().unwrap();
            match res {
                Ok(flushed_bytes) => {
                    let rep = sched
                        .complete_success(ticket, flushed_bytes, tick)
                        .expect("ticket issued by this scheduler");
                    // Only retire excess if flush_lane genuinely synced more than the ticket
                    // (for example, an unsliced WalEngine::flush_lane call).
                    if rep.excess_flushed_bytes > 0 {
                        let _ = sched.retire_unclaimed(
                            rep.lane_id,
                            rep.excess_flushed_bytes,
                            tick,
                        );
                    }
                }
                Err(err) => {
                    let kind = match err.kind() {
                        io::ErrorKind::StorageFull => FailureKind::Full,
                        io::ErrorKind::TimedOut => FailureKind::Timeout,
                        io::ErrorKind::InvalidData => FailureKind::Corruption,
                        _ => FailureKind::IoError,
                    };
                    let _ = sched.complete_failure(ticket, kind, tick);
                }
            }
        }
    }

    /// 3. Synchronous flush path (`wait_durable` / `sync_all`) without a ticket.
    fn on_direct_flush(&self, lane_id: usize, result: &io::Result<u64>, tick: u64) {
        let mut sched = self.sched.lock().unwrap();
        match result {
            Ok(flushed_bytes) => {
                let _ = sched.retire_unclaimed(lane_id, *flushed_bytes, tick);
            }
            Err(_) => {
                let _ = sched.record_failure(lane_id, FailureKind::IoError, tick);
            }
        }
    }
}
```

### Integration Notes for `WalEngine`

- Only count **durable** bytes in `flushed_bytes`: in `WalEngine::flush_lane`, retire the payload bytes of sealed batches (and the net delta of an `open` frame) only *after* `fdatasync_lane` succeeds.
- If `flush_lane` returns `Err(e)`, hand the failed batches back (as `WalEngine` already does) and call `complete_failure` / `record_failure` so debt stays accounted and backoff engages.
- `tick` must be non-decreasing (if a caller passes a smaller value, `MaintenanceScheduler` clamps to `current_tick`).

## Verification

Standalone checks (no `src/lib.rs` change required):

```sh
rustc --edition 2024 --crate-type=lib -D warnings src/maintenance.rs -o /tmp/libmaintenance.rlib
rustc --edition 2024 --test -D warnings src/maintenance.rs -o /tmp/maintenance_test && /tmp/maintenance_test
rustc --edition 2024 -O --test -D warnings src/maintenance.rs -o /tmp/maintenance_test_rel && /tmp/maintenance_test_rel
```

Once `pub mod maintenance;` is added to `src/lib.rs`:

```sh
cargo test --lib maintenance::tests
```

### Covered Tests & Deterministic Simulations

12 unit and simulation tests pass in both debug and release with `-D warnings`:

- `config_validation_rejects_invalid_parameters`: zero lanes, invalid weights (`0.0`, `NaN`), inverted watermarks, zero concurrency, invalid budget/quantum/ratio/backoff/threshold.
- `exact_accounting_partial_excess_zero_progress_and_forged_tickets`: partial flush return, forged/mismatched/double-complete ticket rejection, explicit excess reporting, `Ok(0)` non-clearing, and `retire_unclaimed` leaving `in_flight_bytes` untouched.
- `lyapunov_energy_decreases_monotonically_on_drain_and_respects_weights`: higher-weight lane retires more and holds less debt under congestion; draining reduces `lyapunov_energy()` strictly monotonically to `0.0`.
- `tick_budget_scales_from_base_to_max_with_pressure`: budget expands from `base_tick_budget_bytes` to `max_tick_budget_bytes` at hard high-water and never overspends.
- `starvation_avoidance_rescues_small_lane_under_flood`: continuously flooded lane 0 never starves a 16-byte write on lane 1 past `max_starvation_ticks`.
- `hard_high_water_backpressure_and_overflow_never_mutate_state`: per-lane and global caps, `u64::MAX` overflow checks on both `admit_write` and `record_dirty_unbounded`, and `over_limit_records` blocking further admission.
- `failure_accounting_backoff_cancellation_and_recovery`: exponential backoff capped at `max_backoff_ticks`, `degraded` activation and clear, `Cancelled` isolation, per-kind failure breakdown, stale ticket reclamation, and clean recovery drain.
- `permanent_failure_storm_bounds_debt_strictly_at_high_water`: 500 ticks of continuous writes against a 100%-failing backend keep per-lane and global debt strictly within hard caps with zero retired bytes.
- `non_monotonic_clock_never_panics_or_underflows`: backward ticks clamp safely to `current_tick`.
- `zero_progress_and_cancel_preserve_starvation_age_and_normalized_capacity_priority`: normalized capacity gradient (`0.9` vs `0.4` yields exact `round(100 * 0.9 / 1.3) = 69` bytes), `Ok(0)` and `cancel_ticket` preserve `waiting_since_tick`, and equal-age starved lanes rotate fairly.
- `lyapunov_stability_under_sustained_admissible_load`: 2,000-tick bursty admissible run stays well below hard-cap energy (`mean < 4.5`, `peak < 10.0` vs hard-cap energy `32.0`).
- `deterministic_adversarial_simulation_64_seeds`: 64 seeds × 800 ticks (+ drain) combining floods, dynamic weight shifts, intermittent lane blackouts, out-of-order completions, partial/over-flushes, `Ok(0)` stalls, all 6 `FailureKind`s, stale ticket reclamation, and clock jitter; asserts exact match against an independent per-lane ledger every tick, full recovery to zero debt, and bit-for-bit replay determinism.

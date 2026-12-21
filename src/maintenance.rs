//! Bounded Compaction & Flush Debt Scheduler with Lyapunov-Style Weighted Work
//! Budget, Starvation Avoidance, Hard High-Water Backpressure, and Failure
//! Accounting.
//!
//! Designed for multi-lane storage engines such as `WalEngine`: foreground
//! writes update per-lane dirty debt via [`MaintenanceScheduler::admit_write`]
//! (or [`MaintenanceScheduler::record_dirty_unbounded`]), the scheduler hands
//! out bounded [`WorkTicket`]s according to Lyapunov drift minimization and a
//! hard starvation-avoidance ceiling, and dirty debt is retired **only** when a
//! flush or compaction succeeds for the accounted bytes.
//!
//! This module depends only on `std` and holds no internal locks so it can be
//! run deterministically in simulations or wrapped in a `Mutex` inside an
//! engine.

use std::collections::BTreeMap;
use std::fmt;

/// Backpressure state derived from per-lane and global debt relative to soft,
/// critical, and hard watermarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PressureLevel {
    /// Debt is below soft high-water.
    #[default]
    Normal,
    /// Debt is at or above soft high-water, below the critical threshold.
    Soft,
    /// Debt is at or above the critical threshold (still at or below hard cap).
    Critical,
}

/// Classification of a failed or cancelled flush/compaction attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FailureKind {
    /// Underlying device or filesystem I/O error.
    IoError,
    /// Storage medium full / out of space.
    Full,
    /// Flush or compaction attempt timed out.
    Timeout,
    /// Integrity / checksum / parity verification failure.
    Corruption,
    /// Cooperative preemption or shutdown cancellation. Does not increment
    /// `consecutive_failures` or apply exponential backoff.
    Cancelled,
    /// Any other failure cause.
    Other,
}

/// Reason a [`WorkTicket`] was issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScheduleReason {
    /// Selected by Lyapunov-weighted gradient (`weight * normalized_debt`).
    LyapunovWeighted,
    /// Selected by the hard starvation-avoidance override.
    StarvationAvoidance,
    /// Selected because debt reached or exceeded the critical watermark.
    HighWaterUrgent,
    /// Requested directly for a specific lane via [`MaintenanceScheduler::begin_lane_work`].
    DirectRequest,
}

/// Per-lane breakdown of recorded failure kinds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FailureCounts {
    pub io_error: u64,
    pub full: u64,
    pub timeout: u64,
    pub corruption: u64,
    pub cancelled: u64,
    pub other: u64,
}

impl FailureCounts {
    #[inline]
    fn record(&mut self, kind: FailureKind) {
        match kind {
            FailureKind::IoError => self.io_error = self.io_error.saturating_add(1),
            FailureKind::Full => self.full = self.full.saturating_add(1),
            FailureKind::Timeout => self.timeout = self.timeout.saturating_add(1),
            FailureKind::Corruption => self.corruption = self.corruption.saturating_add(1),
            FailureKind::Cancelled => self.cancelled = self.cancelled.saturating_add(1),
            FailureKind::Other => self.other = self.other.saturating_add(1),
        }
    }

    /// Sum of non-cancellation failures.
    #[inline]
    pub const fn hard_total(&self) -> u64 {
        self.io_error
            .saturating_add(self.full)
            .saturating_add(self.timeout)
            .saturating_add(self.corruption)
            .saturating_add(self.other)
    }

    /// Sum of all recorded failure events including cancellations.
    #[inline]
    pub const fn total(&self) -> u64 {
        self.hard_total().saturating_add(self.cancelled)
    }
}

/// Static configuration for a single lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneConfig {
    /// Positive Lyapunov weight `w_l`. Larger values drive lower steady-state
    /// debt and higher budget share relative to other lanes.
    pub weight: f64,
    /// Soft watermark (bytes). Used both as the normalization scale for the
    /// Lyapunov potential and to signal [`PressureLevel::Soft`].
    pub soft_high_water_bytes: u64,
    /// Hard watermark (bytes). [`MaintenanceScheduler::admit_write`] rejects
    /// writes that would push this lane's dirty debt past this cap.
    pub hard_high_water_bytes: u64,
    /// Maximum concurrent in-flight tickets permitted on this lane.
    /// Defaults to `1` to match per-lane serialized WAL flushers.
    pub max_in_flight_tickets: usize,
}

impl LaneConfig {
    /// Creates a balanced lane configuration with sensible defaults.
    pub const fn new(soft_high_water_bytes: u64, hard_high_water_bytes: u64) -> Self {
        Self {
            weight: 1.0,
            soft_high_water_bytes,
            hard_high_water_bytes,
            max_in_flight_tickets: 1,
        }
    }
}

/// Configuration for [`MaintenanceScheduler`].
#[derive(Clone, Debug, PartialEq)]
pub struct MaintenanceConfig {
    /// Per-lane capacities, weights, and concurrency limits.
    pub lanes: Vec<LaneConfig>,
    /// Global soft watermark across all lanes (bytes).
    pub global_soft_high_water_bytes: u64,
    /// Global hard cap across all lanes (bytes).
    pub global_hard_high_water_bytes: u64,
    /// Nominal per-tick work budget when system pressure is low (bytes).
    pub base_tick_budget_bytes: u64,
    /// Maximum per-tick work budget when pressure reaches hard watermarks (bytes).
    pub max_tick_budget_bytes: u64,
    /// Minimum slice granted when scheduling a lane (capped by lane debt and
    /// remaining tick budget).
    pub min_quantum_bytes: u64,
    /// Maximum slice granted in a single [`WorkTicket`] (bytes), bounding tail
    /// latency like Pollaczek-Khinchine slicing.
    pub max_quantum_bytes: u64,
    /// Maximum number of ticks an eligible lane with unclaimed dirty debt may
    /// wait for service before triggering a hard starvation-avoidance override.
    pub max_starvation_ticks: u64,
    /// Fraction of `hard_high_water_bytes` at which [`PressureLevel::Critical`]
    /// activates (strictly in `(0.0, 1.0]`).
    pub critical_ratio: f64,
    /// Penalty coefficient for debt above a lane's soft watermark in the
    /// selection gradient.
    pub soft_water_penalty: f64,
    /// Small linear age coefficient used as a soft bias before the hard
    /// starvation ceiling is reached.
    pub age_bias: f64,
    /// Initial exponential backoff delay (ticks) after a hard failure.
    pub backoff_base_ticks: u64,
    /// Upper bound on exponential backoff delay (ticks).
    pub max_backoff_ticks: u64,
    /// Consecutive hard failure threshold at which a lane is flagged `degraded`.
    pub degraded_threshold: u32,
}

impl MaintenanceConfig {
    /// Creates a uniform configuration with `num_lanes` identical lanes using
    /// default byte thresholds suitable for a multi-lane WAL.
    pub fn new_uniform(num_lanes: usize) -> Self {
        let lane_soft = 512 * 1024;
        let lane_hard = 2 * 1024 * 1024;
        let lanes = vec![LaneConfig::new(lane_soft, lane_hard); num_lanes];
        let global_soft = lane_soft.saturating_mul(num_lanes.max(1) as u64) / 2;
        let global_hard = lane_hard.saturating_mul(num_lanes.max(1) as u64) / 2;
        Self {
            lanes,
            global_soft_high_water_bytes: global_soft.max(lane_soft),
            global_hard_high_water_bytes: global_hard.max(lane_hard),
            base_tick_budget_bytes: 256 * 1024,
            max_tick_budget_bytes: 2 * 1024 * 1024,
            min_quantum_bytes: 16 * 1024,
            max_quantum_bytes: 512 * 1024,
            max_starvation_ticks: 8,
            critical_ratio: 0.90,
            soft_water_penalty: 2.0,
            age_bias: 0.25,
            backoff_base_ticks: 1,
            max_backoff_ticks: 64,
            degraded_threshold: 3,
        }
    }

    /// Validates all configuration bounds and relationships.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.lanes.is_empty() {
            return Err(ConfigError::EmptyLanes);
        }
        for (lane_id, lane) in self.lanes.iter().enumerate() {
            if !lane.weight.is_finite() || lane.weight <= 0.0 {
                return Err(ConfigError::InvalidWeight {
                    lane_id,
                    weight: lane.weight,
                });
            }
            if lane.hard_high_water_bytes == 0
                || lane.soft_high_water_bytes == 0
                || lane.soft_high_water_bytes > lane.hard_high_water_bytes
            {
                return Err(ConfigError::InvalidLaneWatermarks {
                    lane_id,
                    soft: lane.soft_high_water_bytes,
                    hard: lane.hard_high_water_bytes,
                });
            }
            if lane.max_in_flight_tickets == 0 {
                return Err(ConfigError::InvalidMaxInFlight { lane_id });
            }
        }
        if self.global_hard_high_water_bytes == 0
            || self.global_soft_high_water_bytes == 0
            || self.global_soft_high_water_bytes > self.global_hard_high_water_bytes
        {
            return Err(ConfigError::InvalidGlobalWatermarks {
                soft: self.global_soft_high_water_bytes,
                hard: self.global_hard_high_water_bytes,
            });
        }
        if self.base_tick_budget_bytes == 0
            || self.max_tick_budget_bytes < self.base_tick_budget_bytes
        {
            return Err(ConfigError::InvalidTickBudget {
                base: self.base_tick_budget_bytes,
                max: self.max_tick_budget_bytes,
            });
        }
        if self.min_quantum_bytes == 0
            || self.max_quantum_bytes < self.min_quantum_bytes
            || self.min_quantum_bytes > self.max_tick_budget_bytes
        {
            return Err(ConfigError::InvalidQuantum {
                min: self.min_quantum_bytes,
                max: self.max_quantum_bytes,
                max_tick_budget: self.max_tick_budget_bytes,
            });
        }
        if !self.critical_ratio.is_finite()
            || self.critical_ratio <= 0.0
            || self.critical_ratio > 1.0
        {
            return Err(ConfigError::InvalidRatio {
                name: "critical_ratio",
                value: self.critical_ratio,
            });
        }
        if !self.soft_water_penalty.is_finite() || self.soft_water_penalty < 0.0 {
            return Err(ConfigError::InvalidRatio {
                name: "soft_water_penalty",
                value: self.soft_water_penalty,
            });
        }
        if !self.age_bias.is_finite() || self.age_bias < 0.0 {
            return Err(ConfigError::InvalidRatio {
                name: "age_bias",
                value: self.age_bias,
            });
        }
        if self.backoff_base_ticks > self.max_backoff_ticks {
            return Err(ConfigError::InvalidBackoff {
                base: self.backoff_base_ticks,
                max: self.max_backoff_ticks,
            });
        }
        if self.degraded_threshold == 0 {
            return Err(ConfigError::InvalidDegradedThreshold);
        }
        Ok(())
    }
}

impl Default for MaintenanceConfig {
    fn default() -> Self {
        Self::new_uniform(4)
    }
}

/// Configuration validation error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConfigError {
    EmptyLanes,
    InvalidWeight { lane_id: usize, weight: f64 },
    InvalidLaneWatermarks { lane_id: usize, soft: u64, hard: u64 },
    InvalidMaxInFlight { lane_id: usize },
    InvalidGlobalWatermarks { soft: u64, hard: u64 },
    InvalidTickBudget { base: u64, max: u64 },
    InvalidQuantum { min: u64, max: u64, max_tick_budget: u64 },
    InvalidRatio { name: &'static str, value: f64 },
    InvalidBackoff { base: u64, max: u64 },
    InvalidDegradedThreshold,
    InvalidLane { lane_id: usize, num_lanes: usize },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyLanes => write!(f, "maintenance scheduler requires at least one lane"),
            Self::InvalidWeight { lane_id, weight } => {
                write!(f, "lane {lane_id} weight must be finite and > 0 (got {weight})")
            }
            Self::InvalidLaneWatermarks { lane_id, soft, hard } => {
                write!(
                    f,
                    "lane {lane_id} watermarks must satisfy 0 < soft ({soft}) <= hard ({hard})"
                )
            }
            Self::InvalidMaxInFlight { lane_id } => {
                write!(f, "lane {lane_id} max_in_flight_tickets must be > 0")
            }
            Self::InvalidGlobalWatermarks { soft, hard } => {
                write!(
                    f,
                    "global watermarks must satisfy 0 < soft ({soft}) <= hard ({hard})"
                )
            }
            Self::InvalidTickBudget { base, max } => {
                write!(f, "tick budget must satisfy 0 < base ({base}) <= max ({max})")
            }
            Self::InvalidQuantum {
                min,
                max,
                max_tick_budget,
            } => write!(
                f,
                "quantum must satisfy 0 < min ({min}) <= max ({max}) and min <= max_tick_budget ({max_tick_budget})"
            ),
            Self::InvalidRatio { name, value } => write!(f, "invalid {name}: {value}"),
            Self::InvalidBackoff { base, max } => {
                write!(f, "backoff must satisfy base ({base}) <= max ({max})")
            }
            Self::InvalidDegradedThreshold => write!(f, "degraded_threshold must be > 0"),
            Self::InvalidLane { lane_id, num_lanes } => {
                write!(f, "lane_id {lane_id} out of range 0..{num_lanes}")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// Result returned when [`MaintenanceScheduler::admit_write`] accepts dirty work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub lane_id: usize,
    pub accepted_bytes: u64,
    pub pressure: PressureLevel,
    pub lane_dirty_bytes: u64,
    pub global_dirty_bytes: u64,
}

/// Hard high-water backpressure error returned by [`MaintenanceScheduler::admit_write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackpressureError {
    InvalidLane {
        lane_id: usize,
        num_lanes: usize,
    },
    Overflow {
        lane_id: usize,
    },
    LaneHighWater {
        lane_id: usize,
        current: u64,
        requested: u64,
        limit: u64,
        retry_after_ticks: u64,
    },
    GlobalHighWater {
        current: u64,
        requested: u64,
        limit: u64,
        retry_after_ticks: u64,
    },
}

impl fmt::Display for BackpressureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLane { lane_id, num_lanes } => {
                write!(f, "lane_id {lane_id} out of range 0..{num_lanes}")
            }
            Self::Overflow { lane_id } => write!(f, "dirty debt overflow on lane {lane_id}"),
            Self::LaneHighWater {
                lane_id,
                current,
                requested,
                limit,
                retry_after_ticks,
            } => write!(
                f,
                "lane {lane_id} hard high-water reached: {current} + {requested} > {limit} (retry_after_ticks={retry_after_ticks})"
            ),
            Self::GlobalHighWater {
                current,
                requested,
                limit,
                retry_after_ticks,
            } => write!(
                f,
                "global hard high-water reached: {current} + {requested} > {limit} (retry_after_ticks={retry_after_ticks})"
            ),
        }
    }
}

impl std::error::Error for BackpressureError {}

/// Scheduler operation error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    InvalidLane { lane_id: usize, num_lanes: usize },
    Overflow { lane_id: usize },
    InvalidTicket { ticket_id: u64 },
    LaneNotEligible { lane_id: usize, backoff_until_tick: u64 },
    NoDirtyWork { lane_id: usize },
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLane { lane_id, num_lanes } => {
                write!(f, "lane_id {lane_id} out of range 0..{num_lanes}")
            }
            Self::Overflow { lane_id } => write!(f, "dirty debt overflow on lane {lane_id}"),
            Self::InvalidTicket { ticket_id } => {
                write!(f, "invalid, stale, or mismatched work ticket {ticket_id}")
            }
            Self::LaneNotEligible {
                lane_id,
                backoff_until_tick,
            } => write!(
                f,
                "lane {lane_id} is ineligible (in-flight cap or backoff until tick {backoff_until_tick})"
            ),
            Self::NoDirtyWork { lane_id } => {
                write!(f, "lane {lane_id} has no unclaimed dirty work")
            }
        }
    }
}

impl std::error::Error for SchedulerError {}

/// Accounted maintenance/flush lease issued for a single lane.
///
/// Must be finalized with [`MaintenanceScheduler::complete_success`],
/// [`MaintenanceScheduler::complete_failure`], or
/// [`MaintenanceScheduler::cancel_ticket`] (or recovered via
/// [`MaintenanceScheduler::abandon_ticket_by_id`] /
/// [`MaintenanceScheduler::reclaim_stale_tickets`]).
#[must_use = "a WorkTicket reserves in-flight dirty work and must be completed, failed, or cancelled"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkTicket {
    ticket_id: u64,
    lane_id: usize,
    accounted_bytes: u64,
    issued_tick: u64,
    reason: ScheduleReason,
    lyapunov_score: f64,
}

impl WorkTicket {
    #[inline]
    pub const fn ticket_id(&self) -> u64 {
        self.ticket_id
    }

    #[inline]
    pub const fn lane_id(&self) -> usize {
        self.lane_id
    }

    #[inline]
    pub const fn accounted_bytes(&self) -> u64 {
        self.accounted_bytes
    }

    #[inline]
    pub const fn issued_tick(&self) -> u64 {
        self.issued_tick
    }

    #[inline]
    pub const fn reason(&self) -> ScheduleReason {
        self.reason
    }

    #[inline]
    pub const fn lyapunov_score(&self) -> f64 {
        self.lyapunov_score
    }
}

/// Summary returned by [`MaintenanceScheduler::complete_success`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionReport {
    pub lane_id: usize,
    pub ticket_id: u64,
    /// Bytes actually retired from the ticket (`min(flushed_bytes, accounted_bytes)`).
    pub retired_bytes: u64,
    /// Accounted bytes not flushed by this attempt and returned to unclaimed debt.
    pub returned_bytes: u64,
    /// Bytes reported flushed beyond `ticket.accounted_bytes()`. Not retired
    /// automatically; call [`MaintenanceScheduler::retire_unclaimed`] explicitly
    /// if those extra bytes were durably flushed.
    pub excess_flushed_bytes: u64,
    pub remaining_lane_dirty_bytes: u64,
    pub remaining_global_dirty_bytes: u64,
}

/// Summary returned by failure, cancellation, or abandonment operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FailureReport {
    pub lane_id: usize,
    pub ticket_id: Option<u64>,
    /// Bytes released from `in_flight` back to `unclaimed` (always 0 bytes retired).
    pub restored_bytes: u64,
    pub consecutive_failures: u32,
    pub backoff_until_tick: u64,
    pub degraded: bool,
    pub remaining_lane_dirty_bytes: u64,
}

/// Point-in-time observability snapshot for a single lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneSnapshot {
    pub lane_id: usize,
    pub weight: f64,
    pub dirty_bytes: u64,
    pub in_flight_bytes: u64,
    pub unclaimed_bytes: u64,
    pub in_flight_tickets: usize,
    pub soft_high_water_bytes: u64,
    pub hard_high_water_bytes: u64,
    pub pressure: PressureLevel,
    pub lyapunov_term: f64,
    pub waiting_since_tick: Option<u64>,
    pub starvation_age_ticks: u64,
    pub last_service_tick: u64,
    pub last_failure_tick: Option<u64>,
    pub last_failure_kind: Option<FailureKind>,
    pub consecutive_failures: u32,
    pub backoff_until_tick: u64,
    pub degraded: bool,
    pub failure_counts: FailureCounts,
    pub zero_progress_completions: u64,
    pub backpressure_rejects: u64,
    pub over_limit_records: u64,
    pub bytes_admitted: u64,
    pub bytes_retired: u64,
    pub starvation_overrides: u64,
    pub peak_dirty_bytes: u64,
}

/// Point-in-time observability snapshot for the whole scheduler.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerSnapshot {
    pub current_tick: u64,
    pub tick_budget_limit: u64,
    pub tick_budget_spent: u64,
    pub global_dirty_bytes: u64,
    pub global_in_flight_bytes: u64,
    pub global_unclaimed_bytes: u64,
    pub global_pressure: PressureLevel,
    pub lyapunov_energy: f64,
    pub peak_lyapunov_energy: f64,
    pub peak_global_dirty_bytes: u64,
    pub active_tickets: usize,
    pub total_bytes_admitted: u64,
    pub total_bytes_retired: u64,
    pub total_backpressure_rejects: u64,
    pub total_tickets_issued: u64,
    pub total_tickets_succeeded: u64,
    pub total_tickets_failed: u64,
    pub total_tickets_cancelled: u64,
    pub total_tickets_abandoned: u64,
    pub total_starvation_overrides: u64,
    pub total_hard_failures: u64,
    pub total_zero_progress_completions: u64,
    pub lanes: Vec<LaneSnapshot>,
}

#[derive(Clone, Copy, Debug)]
struct ActiveTicket {
    lane_id: usize,
    accounted_bytes: u64,
    issued_tick: u64,
    prev_waiting_since_tick: Option<u64>,
}

#[derive(Clone, Debug)]
struct LaneState {
    config: LaneConfig,
    dirty_bytes: u64,
    in_flight_bytes: u64,
    in_flight_tickets: usize,
    waiting_since_tick: Option<u64>,
    last_service_tick: u64,
    last_failure_tick: Option<u64>,
    last_failure_kind: Option<FailureKind>,
    consecutive_failures: u32,
    backoff_until_tick: u64,
    degraded: bool,
    failure_counts: FailureCounts,
    zero_progress_completions: u64,
    backpressure_rejects: u64,
    over_limit_records: u64,
    bytes_admitted: u64,
    bytes_retired: u64,
    starvation_overrides: u64,
    starvation_serviced_tick: Option<u64>,
    peak_dirty_bytes: u64,
}

impl LaneState {
    fn new(config: LaneConfig) -> Self {
        Self {
            config,
            dirty_bytes: 0,
            in_flight_bytes: 0,
            in_flight_tickets: 0,
            waiting_since_tick: None,
            last_service_tick: 0,
            last_failure_tick: None,
            last_failure_kind: None,
            consecutive_failures: 0,
            backoff_until_tick: 0,
            degraded: false,
            failure_counts: FailureCounts::default(),
            zero_progress_completions: 0,
            backpressure_rejects: 0,
            over_limit_records: 0,
            bytes_admitted: 0,
            bytes_retired: 0,
            starvation_overrides: 0,
            starvation_serviced_tick: None,
            peak_dirty_bytes: 0,
        }
    }

    #[inline]
    const fn unclaimed_bytes(&self) -> u64 {
        self.dirty_bytes - self.in_flight_bytes
    }

    #[inline]
    fn normalized_unclaimed(&self) -> f64 {
        self.unclaimed_bytes() as f64 / self.config.soft_high_water_bytes.max(1) as f64
    }

    #[inline]
    fn normalized_dirty(&self) -> f64 {
        self.dirty_bytes as f64 / self.config.soft_high_water_bytes.max(1) as f64
    }

    #[inline]
    fn lyapunov_term(&self) -> f64 {
        let q = self.normalized_dirty();
        0.5 * self.config.weight * q * q
    }

    #[inline]
    fn pressure(&self, critical_ratio: f64) -> PressureLevel {
        let critical = (self.config.hard_high_water_bytes as f64 * critical_ratio).ceil() as u64;
        if self.dirty_bytes >= critical {
            PressureLevel::Critical
        } else if self.dirty_bytes >= self.config.soft_high_water_bytes {
            PressureLevel::Soft
        } else {
            PressureLevel::Normal
        }
    }

    #[inline]
    fn utilization_pressure(&self) -> f64 {
        if self.dirty_bytes <= self.config.soft_high_water_bytes {
            return 0.0;
        }
        let span = self
            .config
            .hard_high_water_bytes
            .saturating_sub(self.config.soft_high_water_bytes);
        if span == 0 {
            return 1.0;
        }
        ((self.dirty_bytes - self.config.soft_high_water_bytes) as f64 / span as f64).clamp(0.0, 1.0)
    }

    #[inline]
    fn is_eligible(&self, now_tick: u64) -> bool {
        self.unclaimed_bytes() > 0
            && self.in_flight_tickets < self.config.max_in_flight_tickets
            && now_tick >= self.backoff_until_tick
    }

    #[inline]
    fn starvation_age(&self, now_tick: u64) -> u64 {
        self.waiting_since_tick
            .map_or(0, |since| now_tick.saturating_sub(since))
    }

    #[inline]
    fn retry_after_ticks(&self, now_tick: u64) -> u64 {
        if self.backoff_until_tick > now_tick {
            self.backoff_until_tick - now_tick
        } else {
            1
        }
    }
}

/// Multi-lane bounded compaction and flush debt scheduler.
///
/// See module documentation and `docs/maintenance.md` for integration examples.
#[derive(Clone, Debug)]
pub struct MaintenanceScheduler {
    config: MaintenanceConfig,
    lanes: Vec<LaneState>,
    active_tickets: BTreeMap<u64, ActiveTicket>,
    next_ticket_id: u64,
    current_tick: u64,
    tick_budget_limit: u64,
    tick_budget_spent: u64,
    global_dirty_bytes: u64,
    global_in_flight_bytes: u64,
    peak_global_dirty_bytes: u64,
    peak_lyapunov_energy: f64,
    total_bytes_admitted: u64,
    total_bytes_retired: u64,
    total_backpressure_rejects: u64,
    total_tickets_issued: u64,
    total_tickets_succeeded: u64,
    total_tickets_failed: u64,
    total_tickets_cancelled: u64,
    total_tickets_abandoned: u64,
    total_starvation_overrides: u64,
    total_hard_failures: u64,
    total_zero_progress_completions: u64,
}

impl MaintenanceScheduler {
    /// Creates a new scheduler after validating `config`.
    pub fn new(config: MaintenanceConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let lanes = config.lanes.iter().copied().map(LaneState::new).collect();
        let initial_budget = config.base_tick_budget_bytes;
        Ok(Self {
            config,
            lanes,
            active_tickets: BTreeMap::new(),
            next_ticket_id: 1,
            current_tick: 0,
            tick_budget_limit: initial_budget,
            tick_budget_spent: 0,
            global_dirty_bytes: 0,
            global_in_flight_bytes: 0,
            peak_global_dirty_bytes: 0,
            peak_lyapunov_energy: 0.0,
            total_bytes_admitted: 0,
            total_bytes_retired: 0,
            total_backpressure_rejects: 0,
            total_tickets_issued: 0,
            total_tickets_succeeded: 0,
            total_tickets_failed: 0,
            total_tickets_cancelled: 0,
            total_tickets_abandoned: 0,
            total_starvation_overrides: 0,
            total_hard_failures: 0,
            total_zero_progress_completions: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &MaintenanceConfig {
        &self.config
    }

    #[inline]
    pub fn num_lanes(&self) -> usize {
        self.lanes.len()
    }

    #[inline]
    pub fn current_tick(&self) -> u64 {
        self.current_tick
    }

    #[inline]
    pub fn tick_budget_limit(&self) -> u64 {
        self.tick_budget_limit
    }

    #[inline]
    pub fn tick_budget_spent(&self) -> u64 {
        self.tick_budget_spent
    }

    #[inline]
    pub fn global_dirty_bytes(&self) -> u64 {
        self.global_dirty_bytes
    }

    #[inline]
    pub fn global_in_flight_bytes(&self) -> u64 {
        self.global_in_flight_bytes
    }

    #[inline]
    pub const fn global_unclaimed_bytes(&self) -> u64 {
        self.global_dirty_bytes - self.global_in_flight_bytes
    }

    /// Quadratic Lyapunov potential `L(Q) = 0.5 * sum_l w_l * (dirty_l / soft_l)^2`.
    pub fn lyapunov_energy(&self) -> f64 {
        self.lanes.iter().map(LaneState::lyapunov_term).sum()
    }

    /// Updates a lane's positive Lyapunov priority weight dynamically.
    pub fn set_lane_weight(&mut self, lane_id: usize, weight: f64) -> Result<(), ConfigError> {
        let num_lanes = self.lanes.len();
        let lane = self
            .lanes
            .get_mut(lane_id)
            .ok_or(ConfigError::InvalidLane { lane_id, num_lanes })?;
        if !weight.is_finite() || weight <= 0.0 {
            return Err(ConfigError::InvalidWeight { lane_id, weight });
        }
        lane.config.weight = weight;
        self.config.lanes[lane_id].weight = weight;
        self.record_peaks();
        Ok(())
    }

    /// Current global pressure level across all lanes.
    pub fn global_pressure_level(&self) -> PressureLevel {
        let critical =
            (self.config.global_hard_high_water_bytes as f64 * self.config.critical_ratio).ceil()
                as u64;
        if self.global_dirty_bytes >= critical {
            PressureLevel::Critical
        } else if self.global_dirty_bytes >= self.config.global_soft_high_water_bytes {
            PressureLevel::Soft
        } else {
            PressureLevel::Normal
        }
    }

    /// Effective pressure level for `lane_id`, taking the max of lane and global pressure.
    pub fn pressure_level(&self, lane_id: usize) -> Result<PressureLevel, SchedulerError> {
        let lane = self.lane(lane_id)?;
        Ok(lane
            .pressure(self.config.critical_ratio)
            .max(self.global_pressure_level()))
    }

    /// Returns `true` if admitting `pending_bytes` on `lane_id` would trip a hard cap.
    pub fn is_backpressured(&self, lane_id: usize, pending_bytes: u64) -> bool {
        let Some(lane) = self.lanes.get(lane_id) else {
            return true;
        };
        if pending_bytes == 0 {
            return false;
        }
        let lane_over = lane
            .dirty_bytes
            .checked_add(pending_bytes)
            .is_none_or(|v| v > lane.config.hard_high_water_bytes);
        let global_over = self
            .global_dirty_bytes
            .checked_add(pending_bytes)
            .is_none_or(|v| v > self.config.global_hard_high_water_bytes);
        lane_over || global_over
    }

    /// Returns `true` when lane or global debt is at or above soft high-water.
    pub fn should_throttle(&self, lane_id: usize) -> bool {
        self.pressure_level(lane_id)
            .is_ok_and(|p| p >= PressureLevel::Soft)
    }

    /// Admits `bytes` of new dirty work on `lane_id`, enforcing both per-lane
    /// and global hard high-water caps with zero state mutation on rejection.
    pub fn admit_write(
        &mut self,
        lane_id: usize,
        bytes: u64,
        now_tick: u64,
    ) -> Result<Admission, BackpressureError> {
        let now = self.advance_clock(now_tick);
        let num_lanes = self.lanes.len();
        if lane_id >= num_lanes {
            return Err(BackpressureError::InvalidLane { lane_id, num_lanes });
        }

        if bytes == 0 {
            let pressure = self.pressure_level(lane_id).unwrap_or(PressureLevel::Normal);
            return Ok(Admission {
                lane_id,
                accepted_bytes: 0,
                pressure,
                lane_dirty_bytes: self.lanes[lane_id].dirty_bytes,
                global_dirty_bytes: self.global_dirty_bytes,
            });
        }

        let Some(new_lane_dirty) = self.lanes[lane_id].dirty_bytes.checked_add(bytes) else {
            return Err(BackpressureError::Overflow { lane_id });
        };
        if new_lane_dirty > self.lanes[lane_id].config.hard_high_water_bytes {
            let retry_after_ticks = self.lanes[lane_id].retry_after_ticks(now);
            self.lanes[lane_id].backpressure_rejects =
                self.lanes[lane_id].backpressure_rejects.saturating_add(1);
            self.total_backpressure_rejects = self.total_backpressure_rejects.saturating_add(1);
            return Err(BackpressureError::LaneHighWater {
                lane_id,
                current: self.lanes[lane_id].dirty_bytes,
                requested: bytes,
                limit: self.lanes[lane_id].config.hard_high_water_bytes,
                retry_after_ticks,
            });
        }

        let Some(new_global_dirty) = self.global_dirty_bytes.checked_add(bytes) else {
            return Err(BackpressureError::Overflow { lane_id });
        };
        if new_global_dirty > self.config.global_hard_high_water_bytes {
            let retry_after_ticks = self.lanes[lane_id].retry_after_ticks(now);
            self.lanes[lane_id].backpressure_rejects =
                self.lanes[lane_id].backpressure_rejects.saturating_add(1);
            self.total_backpressure_rejects = self.total_backpressure_rejects.saturating_add(1);
            return Err(BackpressureError::GlobalHighWater {
                current: self.global_dirty_bytes,
                requested: bytes,
                limit: self.config.global_hard_high_water_bytes,
                retry_after_ticks,
            });
        }

        let lane = &mut self.lanes[lane_id];
        let was_unclaimed_empty = lane.unclaimed_bytes() == 0;
        lane.dirty_bytes = new_lane_dirty;
        lane.bytes_admitted = lane.bytes_admitted.saturating_add(bytes);
        if was_unclaimed_empty {
            lane.waiting_since_tick = Some(now);
        }
        self.global_dirty_bytes = new_global_dirty;
        self.total_bytes_admitted = self.total_bytes_admitted.saturating_add(bytes);

        // Allow budget to expand immediately if a mid-tick burst raises pressure.
        self.tick_budget_limit = self.tick_budget_limit.max(self.compute_tick_budget());
        self.record_peaks();

        let pressure = self.pressure_level(lane_id).unwrap_or(PressureLevel::Normal);
        Ok(Admission {
            lane_id,
            accepted_bytes: bytes,
            pressure,
            lane_dirty_bytes: new_lane_dirty,
            global_dirty_bytes: new_global_dirty,
        })
    }

    /// Records dirty work that has already been accepted outside the backpressure
    /// gate (for example, recovery replay or internal metadata writes).
    ///
    /// Still rejects arithmetic overflow, tracks `over_limit_records` if the
    /// lane or global cap is exceeded, and causes subsequent [`Self::admit_write`]
    /// calls to reject until flushes bring debt back below the cap.
    pub fn record_dirty_unbounded(
        &mut self,
        lane_id: usize,
        bytes: u64,
        now_tick: u64,
    ) -> Result<u64, SchedulerError> {
        let now = self.advance_clock(now_tick);
        let num_lanes = self.lanes.len();
        if lane_id >= num_lanes {
            return Err(SchedulerError::InvalidLane { lane_id, num_lanes });
        }
        if bytes == 0 {
            return Ok(self.lanes[lane_id].dirty_bytes);
        }
        let new_lane_dirty = self.lanes[lane_id]
            .dirty_bytes
            .checked_add(bytes)
            .ok_or(SchedulerError::Overflow { lane_id })?;
        let new_global_dirty = self
            .global_dirty_bytes
            .checked_add(bytes)
            .ok_or(SchedulerError::Overflow { lane_id })?;

        let lane = &mut self.lanes[lane_id];
        let was_unclaimed_empty = lane.unclaimed_bytes() == 0;
        lane.dirty_bytes = new_lane_dirty;
        lane.bytes_admitted = lane.bytes_admitted.saturating_add(bytes);
        if new_lane_dirty > lane.config.hard_high_water_bytes
            || new_global_dirty > self.config.global_hard_high_water_bytes
        {
            lane.over_limit_records = lane.over_limit_records.saturating_add(1);
        }
        if was_unclaimed_empty {
            lane.waiting_since_tick = Some(now);
        }
        self.global_dirty_bytes = new_global_dirty;
        self.total_bytes_admitted = self.total_bytes_admitted.saturating_add(bytes);
        self.tick_budget_limit = self.tick_budget_limit.max(self.compute_tick_budget());
        self.record_peaks();
        Ok(new_lane_dirty)
    }

    /// Selects the next lane to maintain and reserves a bounded [`WorkTicket`]
    /// from the remaining per-tick Lyapunov-weighted work budget.
    ///
    /// Returns `None` if no eligible lane has unclaimed dirty work or if the
    /// current tick's work budget is exhausted.
    pub fn schedule_next(&mut self, now_tick: u64) -> Option<WorkTicket> {
        let now = self.advance_clock(now_tick);
        let remaining_budget = self.tick_budget_limit.saturating_sub(self.tick_budget_spent);
        if remaining_budget == 0 {
            return None;
        }

        // Gather eligible lanes and their Lyapunov gradients in deterministic lane order.
        let mut eligible_count = 0usize;
        let mut total_gradient = 0.0f64;
        let mut any_critical_non_starved = false;

        let mut best_starved: Option<(usize, u64, f64)> = None; // (lane_id, age, grad)
        let mut best_lyapunov: Option<(usize, f64, u64, ScheduleReason)> = None; // (lane_id, score, age, reason)

        for (lane_id, lane) in self.lanes.iter().enumerate() {
            if !lane.is_eligible(now) {
                continue;
            }
            eligible_count += 1;
            let grad = self.lane_gradient(lane);
            total_gradient += grad;

            let age = lane.starvation_age(now);
            let is_starved = age >= self.config.max_starvation_ticks
                && lane.starvation_serviced_tick != Some(now);
            let is_critical = lane.pressure(self.config.critical_ratio) == PressureLevel::Critical;

            if is_starved {
                let better = match best_starved {
                    None => true,
                    Some((_, best_age, _)) => age > best_age,
                };
                if better {
                    best_starved = Some((lane_id, age, grad));
                }
            } else if is_critical {
                any_critical_non_starved = true;
            }

            let age_term = if self.config.max_starvation_ticks > 0 {
                self.config.age_bias * (age as f64 / self.config.max_starvation_ticks as f64)
            } else {
                0.0
            };
            let score = grad + age_term;
            let reason = if is_critical {
                ScheduleReason::HighWaterUrgent
            } else {
                ScheduleReason::LyapunovWeighted
            };

            let better = match best_lyapunov {
                None => true,
                Some((_, best_score, best_age, _)) => {
                    score > best_score + 1e-12
                        || ((score - best_score).abs() <= 1e-12 && age > best_age)
                }
            };
            if better {
                best_lyapunov = Some((lane_id, score, age, reason));
            }
        }

        if eligible_count == 0 {
            return None;
        }

        let (lane_id, reason, grad, score) = if let Some((id, _age, g)) = best_starved {
            (id, ScheduleReason::StarvationAvoidance, g, g)
        } else {
            let (id, sc, _age, r) = best_lyapunov?;
            let g = self.lane_gradient(&self.lanes[id]);
            (id, r, g, sc)
        };

        let unclaimed = self.lanes[lane_id].unclaimed_bytes();
        let quantum = if reason == ScheduleReason::StarvationAvoidance && any_critical_non_starved
        {
            // Rescue the starved lane with a guaranteed bounded slice while
            // leaving the bulk of this tick's budget for critical high-water lanes.
            self.config
                .min_quantum_bytes
                .min(unclaimed)
                .min(remaining_budget)
        } else if eligible_count == 1 {
            unclaimed
                .min(self.config.max_quantum_bytes)
                .min(remaining_budget)
        } else {
            let share = if total_gradient > 0.0 {
                (grad / total_gradient).clamp(0.0, 1.0)
            } else {
                1.0 / eligible_count as f64
            };
            let weighted = (self.tick_budget_limit as f64 * share).round() as u64;
            weighted
                .clamp(self.config.min_quantum_bytes, self.config.max_quantum_bytes)
                .min(unclaimed)
                .min(remaining_budget)
        };

        if quantum == 0 {
            return None;
        }

        if reason == ScheduleReason::StarvationAvoidance {
            self.lanes[lane_id].starvation_overrides =
                self.lanes[lane_id].starvation_overrides.saturating_add(1);
            self.lanes[lane_id].starvation_serviced_tick = Some(now);
            self.total_starvation_overrides = self.total_starvation_overrides.saturating_add(1);
        }

        self.tick_budget_spent = self.tick_budget_spent.saturating_add(quantum);
        Some(self.issue_ticket(lane_id, quantum, now, reason, score))
    }

    /// Directly reserves up to `max_bytes` of accounted dirty work on `lane_id`
    /// (for targeted flush callers). Respects per-lane in-flight concurrency
    /// limits and failure backoff, and charges the current tick budget.
    pub fn begin_lane_work(
        &mut self,
        lane_id: usize,
        max_bytes: u64,
        now_tick: u64,
    ) -> Result<WorkTicket, SchedulerError> {
        let now = self.advance_clock(now_tick);
        let lane = self.lane(lane_id)?;
        let unclaimed = lane.unclaimed_bytes();
        if unclaimed == 0 {
            return Err(SchedulerError::NoDirtyWork { lane_id });
        }
        if lane.in_flight_tickets >= lane.config.max_in_flight_tickets
            || now < lane.backoff_until_tick
        {
            return Err(SchedulerError::LaneNotEligible {
                lane_id,
                backoff_until_tick: lane.backoff_until_tick,
            });
        }
        let quantum = unclaimed.min(max_bytes).min(self.config.max_quantum_bytes);
        if quantum == 0 {
            return Err(SchedulerError::NoDirtyWork { lane_id });
        }
        let score = self.lane_gradient(&self.lanes[lane_id]);
        self.tick_budget_spent = self.tick_budget_spent.saturating_add(quantum);
        Ok(self.issue_ticket(
            lane_id,
            quantum,
            now,
            ScheduleReason::DirectRequest,
            score,
        ))
    }

    /// Finalizes a [`WorkTicket`] after a successful flush or compaction.
    ///
    /// Retires **at most** `min(flushed_bytes, ticket.accounted_bytes())`. Any
    /// unused portion of the ticket is returned to unclaimed debt. Any extra
    /// bytes reported beyond `ticket.accounted_bytes()` are **not** retired
    /// automatically; they are reported in
    /// [`CompletionReport::excess_flushed_bytes`].
    ///
    /// A zero-byte completion (`flushed_bytes == 0`) retires nothing and does
    /// **not** clear `consecutive_failures`, backoff, or starvation age.
    pub fn complete_success(
        &mut self,
        ticket: WorkTicket,
        flushed_bytes: u64,
        now_tick: u64,
    ) -> Result<CompletionReport, SchedulerError> {
        let now = self.advance_clock(now_tick);
        let active = self.take_validated_ticket(&ticket)?;

        let retired = flushed_bytes.min(active.accounted_bytes);
        let returned = active.accounted_bytes - retired;
        let excess = flushed_bytes.saturating_sub(active.accounted_bytes);

        let lane = &mut self.lanes[active.lane_id];
        lane.in_flight_bytes -= active.accounted_bytes;
        lane.in_flight_tickets -= 1;
        lane.dirty_bytes -= retired;
        lane.bytes_retired = lane.bytes_retired.saturating_add(retired);

        self.global_in_flight_bytes -= active.accounted_bytes;
        self.global_dirty_bytes -= retired;
        self.total_bytes_retired = self.total_bytes_retired.saturating_add(retired);
        self.total_tickets_succeeded = self.total_tickets_succeeded.saturating_add(1);

        if retired > 0 {
            lane.consecutive_failures = 0;
            lane.backoff_until_tick = 0;
            lane.degraded = false;
            lane.last_service_tick = now;
            if lane.unclaimed_bytes() == 0 {
                lane.waiting_since_tick = None;
            } else {
                lane.waiting_since_tick = Some(now);
            }
        } else {
            lane.zero_progress_completions = lane.zero_progress_completions.saturating_add(1);
            self.total_zero_progress_completions =
                self.total_zero_progress_completions.saturating_add(1);
            // Restore prior wait timestamp so zero-progress completions cannot mask starvation.
            if lane.unclaimed_bytes() > 0 {
                lane.waiting_since_tick = match (lane.waiting_since_tick, active.prev_waiting_since_tick) {
                    (Some(cur), Some(prev)) => Some(cur.min(prev)),
                    (Some(cur), None) => Some(cur),
                    (None, Some(prev)) => Some(prev),
                    (None, None) => Some(active.issued_tick),
                };
            }
        }

        let remaining_lane_dirty_bytes = lane.dirty_bytes;
        Ok(CompletionReport {
            lane_id: active.lane_id,
            ticket_id: ticket.ticket_id,
            retired_bytes: retired,
            returned_bytes: returned,
            excess_flushed_bytes: excess,
            remaining_lane_dirty_bytes,
            remaining_global_dirty_bytes: self.global_dirty_bytes,
        })
    }

    /// Finalizes a [`WorkTicket`] after a failed flush or compaction attempt.
    ///
    /// Retires **zero** bytes, restores `ticket.accounted_bytes()` to unclaimed
    /// debt, updates failure accounting, and schedules bounded exponential
    /// backoff (except for [`FailureKind::Cancelled`]).
    pub fn complete_failure(
        &mut self,
        ticket: WorkTicket,
        kind: FailureKind,
        now_tick: u64,
    ) -> Result<FailureReport, SchedulerError> {
        let now = self.advance_clock(now_tick);
        let active = self.take_validated_ticket(&ticket)?;
        Ok(self.release_failed_ticket(ticket.ticket_id, active, kind, now, false))
    }

    /// Cooperatively cancels an in-flight [`WorkTicket`], restoring its bytes
    /// to unclaimed debt with no backoff or failure-streak increment.
    pub fn cancel_ticket(
        &mut self,
        ticket: WorkTicket,
        now_tick: u64,
    ) -> Result<FailureReport, SchedulerError> {
        let now = self.advance_clock(now_tick);
        let active = self.take_validated_ticket(&ticket)?;
        Ok(self.release_failed_ticket(
            ticket.ticket_id,
            active,
            FailureKind::Cancelled,
            now,
            false,
        ))
    }

    /// Releases a lost/abandoned ticket by ID without retiring any debt.
    pub fn abandon_ticket_by_id(
        &mut self,
        ticket_id: u64,
        now_tick: u64,
    ) -> Result<FailureReport, SchedulerError> {
        let now = self.advance_clock(now_tick);
        let active = self
            .active_tickets
            .remove(&ticket_id)
            .ok_or(SchedulerError::InvalidTicket { ticket_id })?;
        Ok(self.release_failed_ticket(ticket_id, active, FailureKind::Cancelled, now, true))
    }

    /// Reclaims all active tickets whose age `now_tick - issued_tick` is at
    /// least `max_age_ticks`, restoring their accounted bytes to unclaimed debt.
    pub fn reclaim_stale_tickets(
        &mut self,
        max_age_ticks: u64,
        now_tick: u64,
    ) -> Vec<FailureReport> {
        let now = self.advance_clock(now_tick);
        let stale_ids: Vec<u64> = self
            .active_tickets
            .iter()
            .filter(|(_, t)| now.saturating_sub(t.issued_tick) >= max_age_ticks)
            .map(|(&id, _)| id)
            .collect();
        let mut reports = Vec::with_capacity(stale_ids.len());
        for ticket_id in stale_ids {
            if let Some(active) = self.active_tickets.remove(&ticket_id) {
                reports.push(self.release_failed_ticket(
                    ticket_id,
                    active,
                    FailureKind::Timeout,
                    now,
                    true,
                ));
            }
        }
        reports
    }

    /// Retires up to `flushed_bytes` of **unclaimed** dirty work on `lane_id`
    /// after an unticketed durable flush (for example, `wait_durable` or
    /// `sync_all`). Never touches bytes currently reserved by active tickets.
    pub fn retire_unclaimed(
        &mut self,
        lane_id: usize,
        flushed_bytes: u64,
        now_tick: u64,
    ) -> Result<u64, SchedulerError> {
        let now = self.advance_clock(now_tick);
        let lane = self.lane_mut(lane_id)?;
        let retired = flushed_bytes.min(lane.unclaimed_bytes());
        if retired == 0 {
            return Ok(0);
        }
        lane.dirty_bytes -= retired;
        lane.bytes_retired = lane.bytes_retired.saturating_add(retired);
        lane.consecutive_failures = 0;
        lane.backoff_until_tick = 0;
        lane.degraded = false;
        lane.last_service_tick = now;
        if lane.unclaimed_bytes() == 0 {
            lane.waiting_since_tick = None;
        } else {
            lane.waiting_since_tick = Some(now);
        }
        self.global_dirty_bytes -= retired;
        self.total_bytes_retired = self.total_bytes_retired.saturating_add(retired);
        Ok(retired)
    }

    /// Records a failure from an unticketed flush attempt on `lane_id`.
    /// Retires zero bytes.
    pub fn record_failure(
        &mut self,
        lane_id: usize,
        kind: FailureKind,
        now_tick: u64,
    ) -> Result<FailureReport, SchedulerError> {
        let now = self.advance_clock(now_tick);
        if lane_id >= self.lanes.len() {
            return Err(SchedulerError::InvalidLane {
                lane_id,
                num_lanes: self.lanes.len(),
            });
        }
        Ok(self.apply_failure(lane_id, None, 0, None, kind, now, false))
    }

    /// Returns a snapshot of `lane_id`.
    pub fn lane_snapshot(&self, lane_id: usize) -> Result<LaneSnapshot, SchedulerError> {
        let lane = self.lane(lane_id)?;
        Ok(self.build_lane_snapshot(lane_id, lane))
    }

    /// Returns a full snapshot of scheduler and per-lane state.
    pub fn snapshot(&self) -> SchedulerSnapshot {
        let lanes: Vec<LaneSnapshot> = self
            .lanes
            .iter()
            .enumerate()
            .map(|(id, lane)| self.build_lane_snapshot(id, lane))
            .collect();
        SchedulerSnapshot {
            current_tick: self.current_tick,
            tick_budget_limit: self.tick_budget_limit,
            tick_budget_spent: self.tick_budget_spent,
            global_dirty_bytes: self.global_dirty_bytes,
            global_in_flight_bytes: self.global_in_flight_bytes,
            global_unclaimed_bytes: self.global_unclaimed_bytes(),
            global_pressure: self.global_pressure_level(),
            lyapunov_energy: self.lyapunov_energy(),
            peak_lyapunov_energy: self.peak_lyapunov_energy,
            peak_global_dirty_bytes: self.peak_global_dirty_bytes,
            active_tickets: self.active_tickets.len(),
            total_bytes_admitted: self.total_bytes_admitted,
            total_bytes_retired: self.total_bytes_retired,
            total_backpressure_rejects: self.total_backpressure_rejects,
            total_tickets_issued: self.total_tickets_issued,
            total_tickets_succeeded: self.total_tickets_succeeded,
            total_tickets_failed: self.total_tickets_failed,
            total_tickets_cancelled: self.total_tickets_cancelled,
            total_tickets_abandoned: self.total_tickets_abandoned,
            total_starvation_overrides: self.total_starvation_overrides,
            total_hard_failures: self.total_hard_failures,
            total_zero_progress_completions: self.total_zero_progress_completions,
            lanes,
        }
    }

    /// Checks all internal conservation and accounting invariants.
    /// Intended for tests, deterministic simulations, and diagnostics.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut sum_dirty = 0u64;
        let mut sum_in_flight = 0u64;
        let mut sum_admitted = 0u64;
        let mut sum_retired = 0u64;
        let mut ticket_bytes_by_lane = vec![0u64; self.lanes.len()];
        let mut ticket_counts_by_lane = vec![0usize; self.lanes.len()];

        for (&id, t) in &self.active_tickets {
            if t.lane_id >= self.lanes.len() {
                return Err(format!("ticket {id} references invalid lane {}", t.lane_id));
            }
            if t.accounted_bytes == 0 {
                return Err(format!("ticket {id} has zero accounted bytes"));
            }
            ticket_bytes_by_lane[t.lane_id] = ticket_bytes_by_lane[t.lane_id]
                .checked_add(t.accounted_bytes)
                .ok_or_else(|| format!("ticket byte sum overflow on lane {}", t.lane_id))?;
            ticket_counts_by_lane[t.lane_id] += 1;
        }

        for (lane_id, lane) in self.lanes.iter().enumerate() {
            if lane.in_flight_bytes > lane.dirty_bytes {
                return Err(format!(
                    "lane {lane_id}: in_flight_bytes ({}) > dirty_bytes ({})",
                    lane.in_flight_bytes, lane.dirty_bytes
                ));
            }
            if lane.in_flight_bytes != ticket_bytes_by_lane[lane_id] {
                return Err(format!(
                    "lane {lane_id}: in_flight_bytes ({}) != sum(active_tickets) ({})",
                    lane.in_flight_bytes, ticket_bytes_by_lane[lane_id]
                ));
            }
            if lane.in_flight_tickets != ticket_counts_by_lane[lane_id] {
                return Err(format!(
                    "lane {lane_id}: in_flight_tickets ({}) != active ticket count ({})",
                    lane.in_flight_tickets, ticket_counts_by_lane[lane_id]
                ));
            }
            if lane.in_flight_tickets > lane.config.max_in_flight_tickets {
                return Err(format!(
                    "lane {lane_id}: in_flight_tickets ({}) > max_in_flight_tickets ({})",
                    lane.in_flight_tickets, lane.config.max_in_flight_tickets
                ));
            }
            if lane.unclaimed_bytes() > 0 && lane.waiting_since_tick.is_none() {
                return Err(format!(
                    "lane {lane_id}: unclaimed_bytes ({}) > 0 but waiting_since_tick is None",
                    lane.unclaimed_bytes()
                ));
            }
            if lane.unclaimed_bytes() == 0 && lane.waiting_since_tick.is_some() {
                return Err(format!(
                    "lane {lane_id}: unclaimed_bytes == 0 but waiting_since_tick is {:?}",
                    lane.waiting_since_tick
                ));
            }
            if lane.bytes_admitted != lane.bytes_retired.saturating_add(lane.dirty_bytes) {
                return Err(format!(
                    "lane {lane_id}: conservation violated: admitted ({}) != retired ({}) + dirty ({})",
                    lane.bytes_admitted, lane.bytes_retired, lane.dirty_bytes
                ));
            }
            sum_dirty = sum_dirty
                .checked_add(lane.dirty_bytes)
                .ok_or_else(|| "global dirty sum overflow".to_string())?;
            sum_in_flight = sum_in_flight
                .checked_add(lane.in_flight_bytes)
                .ok_or_else(|| "global in_flight sum overflow".to_string())?;
            sum_admitted = sum_admitted.saturating_add(lane.bytes_admitted);
            sum_retired = sum_retired.saturating_add(lane.bytes_retired);
        }

        if sum_dirty != self.global_dirty_bytes {
            return Err(format!(
                "global_dirty_bytes ({}) != sum(lanes) ({sum_dirty})",
                self.global_dirty_bytes
            ));
        }
        if sum_in_flight != self.global_in_flight_bytes {
            return Err(format!(
                "global_in_flight_bytes ({}) != sum(lanes) ({sum_in_flight})",
                self.global_in_flight_bytes
            ));
        }
        if self.global_in_flight_bytes > self.global_dirty_bytes {
            return Err("global_in_flight_bytes > global_dirty_bytes".to_string());
        }
        if sum_admitted != self.total_bytes_admitted || sum_retired != self.total_bytes_retired {
            return Err("global admitted/retired totals do not match lane sums".to_string());
        }
        if !self.lyapunov_energy().is_finite() {
            return Err("lyapunov_energy is not finite".to_string());
        }
        Ok(())
    }

    // --- internal helpers ---

    #[inline]
    fn lane(&self, lane_id: usize) -> Result<&LaneState, SchedulerError> {
        let num_lanes = self.lanes.len();
        self.lanes
            .get(lane_id)
            .ok_or(SchedulerError::InvalidLane { lane_id, num_lanes })
    }

    #[inline]
    fn lane_mut(&mut self, lane_id: usize) -> Result<&mut LaneState, SchedulerError> {
        let num_lanes = self.lanes.len();
        self.lanes
            .get_mut(lane_id)
            .ok_or(SchedulerError::InvalidLane { lane_id, num_lanes })
    }

    #[inline]
    fn advance_clock(&mut self, now_tick: u64) -> u64 {
        if now_tick > self.current_tick {
            self.current_tick = now_tick;
            self.tick_budget_spent = 0;
            self.tick_budget_limit = self.compute_tick_budget();
        }
        self.current_tick
    }

    fn compute_tick_budget(&self) -> u64 {
        let global_p = if self.global_dirty_bytes <= self.config.global_soft_high_water_bytes {
            0.0
        } else {
            let span = self
                .config
                .global_hard_high_water_bytes
                .saturating_sub(self.config.global_soft_high_water_bytes);
            if span == 0 {
                1.0
            } else {
                ((self.global_dirty_bytes - self.config.global_soft_high_water_bytes) as f64
                    / span as f64)
                    .clamp(0.0, 1.0)
            }
        };
        let lane_p = self
            .lanes
            .iter()
            .map(LaneState::utilization_pressure)
            .fold(0.0f64, f64::max);
        let p = global_p.max(lane_p);
        let span = self
            .config
            .max_tick_budget_bytes
            .saturating_sub(self.config.base_tick_budget_bytes);
        self.config
            .base_tick_budget_bytes
            .saturating_add((span as f64 * p).round() as u64)
    }

    #[inline]
    fn lane_gradient(&self, lane: &LaneState) -> f64 {
        let q = lane.normalized_unclaimed();
        let excess = (q - 1.0).max(0.0);
        lane.config.weight * q + self.config.soft_water_penalty * excess * excess
    }

    fn issue_ticket(
        &mut self,
        lane_id: usize,
        accounted_bytes: u64,
        issued_tick: u64,
        reason: ScheduleReason,
        lyapunov_score: f64,
    ) -> WorkTicket {
        let ticket_id = self.next_ticket_id;
        self.next_ticket_id = self.next_ticket_id.wrapping_add(1).max(1);
        let prev_waiting_since_tick = self.lanes[lane_id].waiting_since_tick;
        self.active_tickets.insert(
            ticket_id,
            ActiveTicket {
                lane_id,
                accounted_bytes,
                issued_tick,
                prev_waiting_since_tick,
            },
        );
        let lane = &mut self.lanes[lane_id];
        lane.in_flight_bytes = lane.in_flight_bytes.saturating_add(accounted_bytes);
        lane.in_flight_tickets += 1;
        if lane.unclaimed_bytes() == 0 {
            lane.waiting_since_tick = None;
        }
        self.global_in_flight_bytes = self.global_in_flight_bytes.saturating_add(accounted_bytes);
        self.total_tickets_issued = self.total_tickets_issued.saturating_add(1);

        WorkTicket {
            ticket_id,
            lane_id,
            accounted_bytes,
            issued_tick,
            reason,
            lyapunov_score,
        }
    }

    fn take_validated_ticket(&mut self, ticket: &WorkTicket) -> Result<ActiveTicket, SchedulerError> {
        let Some(&entry) = self.active_tickets.get(&ticket.ticket_id) else {
            return Err(SchedulerError::InvalidTicket {
                ticket_id: ticket.ticket_id,
            });
        };
        if entry.lane_id != ticket.lane_id
            || entry.accounted_bytes != ticket.accounted_bytes
            || entry.issued_tick != ticket.issued_tick
        {
            return Err(SchedulerError::InvalidTicket {
                ticket_id: ticket.ticket_id,
            });
        }
        Ok(self.active_tickets.remove(&ticket.ticket_id).unwrap())
    }

    fn release_failed_ticket(
        &mut self,
        ticket_id: u64,
        active: ActiveTicket,
        kind: FailureKind,
        now: u64,
        abandoned: bool,
    ) -> FailureReport {
        self.apply_failure(
            active.lane_id,
            Some(ticket_id),
            active.accounted_bytes,
            active.prev_waiting_since_tick,
            kind,
            now,
            abandoned,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_failure(
        &mut self,
        lane_id: usize,
        ticket_id: Option<u64>,
        restored_bytes: u64,
        prev_waiting_since_tick: Option<u64>,
        kind: FailureKind,
        now: u64,
        abandoned: bool,
    ) -> FailureReport {
        let backoff_base = self.config.backoff_base_ticks;
        let max_backoff = self.config.max_backoff_ticks;
        let degraded_threshold = self.config.degraded_threshold;

        let lane = &mut self.lanes[lane_id];
        if restored_bytes > 0 {
            lane.in_flight_bytes -= restored_bytes;
            lane.in_flight_tickets -= 1;
            self.global_in_flight_bytes -= restored_bytes;
            if lane.unclaimed_bytes() > 0 {
                // Preserve prior wait timestamp so failures/cancellations cannot mask starvation.
                lane.waiting_since_tick = match (lane.waiting_since_tick, prev_waiting_since_tick) {
                    (Some(cur), Some(prev)) => Some(cur.min(prev)),
                    (Some(cur), None) => Some(cur),
                    (None, Some(prev)) => Some(prev),
                    (None, None) => Some(now),
                };
            }
        }

        lane.failure_counts.record(kind);
        lane.last_failure_tick = Some(now);
        lane.last_failure_kind = Some(kind);

        if abandoned {
            self.total_tickets_abandoned = self.total_tickets_abandoned.saturating_add(1);
        }

        if kind == FailureKind::Cancelled {
            if ticket_id.is_some() && !abandoned {
                self.total_tickets_cancelled = self.total_tickets_cancelled.saturating_add(1);
            }
        } else {
            lane.consecutive_failures = lane.consecutive_failures.saturating_add(1);
            self.total_hard_failures = self.total_hard_failures.saturating_add(1);
            if ticket_id.is_some() {
                self.total_tickets_failed = self.total_tickets_failed.saturating_add(1);
            }
            let delay = Self::backoff_delay(backoff_base, max_backoff, lane.consecutive_failures);
            lane.backoff_until_tick = now.saturating_add(delay);
            if lane.consecutive_failures >= degraded_threshold {
                lane.degraded = true;
            }
        }

        FailureReport {
            lane_id,
            ticket_id,
            restored_bytes,
            consecutive_failures: lane.consecutive_failures,
            backoff_until_tick: lane.backoff_until_tick,
            degraded: lane.degraded,
            remaining_lane_dirty_bytes: lane.dirty_bytes,
        }
    }

    #[inline]
    const fn backoff_delay(base: u64, max_backoff: u64, consecutive_failures: u32) -> u64 {
        if base == 0 || consecutive_failures == 0 {
            return 0;
        }
        let raw = consecutive_failures - 1;
        let shift = if raw < 30 { raw } else { 30 };
        let scaled = base.saturating_mul(1u64 << shift);
        if scaled < max_backoff {
            scaled
        } else {
            max_backoff
        }
    }

    #[inline]
    fn record_peaks(&mut self) {
        for lane in &mut self.lanes {
            if lane.dirty_bytes > lane.peak_dirty_bytes {
                lane.peak_dirty_bytes = lane.dirty_bytes;
            }
        }
        if self.global_dirty_bytes > self.peak_global_dirty_bytes {
            self.peak_global_dirty_bytes = self.global_dirty_bytes;
        }
        let e = self.lyapunov_energy();
        if e > self.peak_lyapunov_energy {
            self.peak_lyapunov_energy = e;
        }
    }

    fn build_lane_snapshot(&self, lane_id: usize, lane: &LaneState) -> LaneSnapshot {
        LaneSnapshot {
            lane_id,
            weight: lane.config.weight,
            dirty_bytes: lane.dirty_bytes,
            in_flight_bytes: lane.in_flight_bytes,
            unclaimed_bytes: lane.unclaimed_bytes(),
            in_flight_tickets: lane.in_flight_tickets,
            soft_high_water_bytes: lane.config.soft_high_water_bytes,
            hard_high_water_bytes: lane.config.hard_high_water_bytes,
            pressure: lane.pressure(self.config.critical_ratio),
            lyapunov_term: lane.lyapunov_term(),
            waiting_since_tick: lane.waiting_since_tick,
            starvation_age_ticks: lane.starvation_age(self.current_tick),
            last_service_tick: lane.last_service_tick,
            last_failure_tick: lane.last_failure_tick,
            last_failure_kind: lane.last_failure_kind,
            consecutive_failures: lane.consecutive_failures,
            backoff_until_tick: lane.backoff_until_tick,
            degraded: lane.degraded,
            failure_counts: lane.failure_counts,
            zero_progress_completions: lane.zero_progress_completions,
            backpressure_rejects: lane.backpressure_rejects,
            over_limit_records: lane.over_limit_records,
            bytes_admitted: lane.bytes_admitted,
            bytes_retired: lane.bytes_retired,
            starvation_overrides: lane.starvation_overrides,
            peak_dirty_bytes: lane.peak_dirty_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* PRNG matching `src/sim/tests.rs`.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(1).max(1))
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn range(&mut self, lo: u64, hi_excl: u64) -> u64 {
            if hi_excl <= lo {
                return lo;
            }
            lo + (self.next_u64() % (hi_excl - lo))
        }

        fn chance(&mut self, num: u64, den: u64) -> bool {
            (self.next_u64() % den) < num
        }
    }

    fn small_config(num_lanes: usize) -> MaintenanceConfig {
        MaintenanceConfig {
            lanes: vec![LaneConfig::new(100, 400); num_lanes],
            global_soft_high_water_bytes: 200,
            global_hard_high_water_bytes: 800,
            base_tick_budget_bytes: 80,
            max_tick_budget_bytes: 240,
            min_quantum_bytes: 20,
            max_quantum_bytes: 120,
            max_starvation_ticks: 4,
            critical_ratio: 0.90,
            soft_water_penalty: 2.0,
            age_bias: 0.25,
            backoff_base_ticks: 1,
            max_backoff_ticks: 16,
            degraded_threshold: 3,
        }
    }

    #[test]
    fn config_validation_rejects_invalid_parameters() {
        let mut cfg = small_config(0);
        assert_eq!(cfg.validate(), Err(ConfigError::EmptyLanes));

        cfg = small_config(2);
        cfg.lanes[0].weight = 0.0;
        assert!(matches!(cfg.validate(), Err(ConfigError::InvalidWeight { .. })));

        cfg = small_config(2);
        cfg.lanes[1].weight = f64::NAN;
        assert!(matches!(cfg.validate(), Err(ConfigError::InvalidWeight { .. })));

        cfg = small_config(2);
        cfg.lanes[0].soft_high_water_bytes = 500;
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::InvalidLaneWatermarks { .. })
        ));

        cfg = small_config(2);
        cfg.lanes[0].max_in_flight_tickets = 0;
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::InvalidMaxInFlight { .. })
        ));

        cfg = small_config(2);
        cfg.global_soft_high_water_bytes = 900;
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::InvalidGlobalWatermarks { .. })
        ));

        cfg = small_config(2);
        cfg.max_tick_budget_bytes = 40;
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::InvalidTickBudget { .. })
        ));

        cfg = small_config(2);
        cfg.min_quantum_bytes = 200;
        assert!(matches!(cfg.validate(), Err(ConfigError::InvalidQuantum { .. })));

        cfg = small_config(2);
        cfg.critical_ratio = 1.5;
        assert!(matches!(cfg.validate(), Err(ConfigError::InvalidRatio { .. })));

        cfg = small_config(2);
        cfg.backoff_base_ticks = 32;
        assert!(matches!(cfg.validate(), Err(ConfigError::InvalidBackoff { .. })));

        cfg = small_config(2);
        cfg.degraded_threshold = 0;
        assert_eq!(cfg.validate(), Err(ConfigError::InvalidDegradedThreshold));
    }

    #[test]
    fn exact_accounting_partial_excess_zero_progress_and_forged_tickets() {
        let mut sched = MaintenanceScheduler::new(small_config(2)).unwrap();
        sched.admit_write(0, 200, 1).unwrap();
        sched.admit_write(1, 50, 1).unwrap();

        let t0 = sched.schedule_next(1).unwrap();
        assert_eq!(t0.lane_id(), 0);
        let accounted = t0.accounted_bytes();
        assert!(accounted > 0 && accounted <= 120);

        // Forged ticket with mismatched bytes must fail without destroying `t0`.
        let mut forged = t0;
        forged.accounted_bytes += 1;
        assert!(matches!(
            sched.complete_success(forged, 1, 1),
            Err(SchedulerError::InvalidTicket { .. })
        ));
        assert_eq!(sched.global_in_flight_bytes(), accounted);

        // Partial flush retires only flushed bytes; remainder returns to unclaimed.
        let flushed = accounted / 2;
        let report = sched.complete_success(t0, flushed, 1).unwrap();
        assert_eq!(report.retired_bytes, flushed);
        assert_eq!(report.returned_bytes, accounted - flushed);
        assert_eq!(report.excess_flushed_bytes, 0);
        assert_eq!(report.remaining_lane_dirty_bytes, 200 - flushed);

        // Double-complete fails cleanly.
        assert!(matches!(
            sched.complete_success(t0, 10, 1),
            Err(SchedulerError::InvalidTicket { .. })
        ));

        // Over-flushed bytes are reported explicitly and never silently retired.
        let t1 = sched.begin_lane_work(0, 40, 2).unwrap();
        let over = sched.complete_success(t1, 100, 2).unwrap();
        assert_eq!(over.retired_bytes, 40);
        assert_eq!(over.returned_bytes, 0);
        assert_eq!(over.excess_flushed_bytes, 60);
        assert_eq!(
            sched.lane_snapshot(0).unwrap().dirty_bytes,
            200 - flushed - 40
        );

        // Caller explicitly retires the excess that was actually flushed.
        let extra_retired = sched.retire_unclaimed(0, over.excess_flushed_bytes, 2).unwrap();
        assert_eq!(extra_retired, 60);

        // Ok(0) completion does not clear failure streak or starvation age.
        sched.record_failure(1, FailureKind::IoError, 3).unwrap();
        assert_eq!(sched.lane_snapshot(1).unwrap().consecutive_failures, 1);
        let t2 = sched.begin_lane_work(1, 50, 4).unwrap();
        let zero = sched.complete_success(t2, 0, 4).unwrap();
        assert_eq!(zero.retired_bytes, 0);
        assert_eq!(zero.returned_bytes, 50);
        let snap1 = sched.lane_snapshot(1).unwrap();
        assert_eq!(snap1.consecutive_failures, 1);
        assert_eq!(snap1.zero_progress_completions, 1);
        assert_eq!(snap1.dirty_bytes, 50);

        // Concurrent ticket protects in-flight bytes from `retire_unclaimed`.
        let t3 = sched.begin_lane_work(1, 30, 5).unwrap();
        let retired_unclaimed = sched.retire_unclaimed(1, 1000, 5).unwrap();
        assert_eq!(retired_unclaimed, 20);
        assert_eq!(sched.lane_snapshot(1).unwrap().in_flight_bytes, 30);
        assert_eq!(sched.lane_snapshot(1).unwrap().dirty_bytes, 30);
        sched.complete_success(t3, 30, 5).unwrap();

        sched.check_invariants().unwrap();
    }

    #[test]
    fn lyapunov_energy_decreases_monotonically_on_drain_and_respects_weights() {
        let mut cfg = small_config(2);
        cfg.lanes[0].weight = 4.0;
        cfg.lanes[1].weight = 1.0;
        cfg.global_hard_high_water_bytes = 2000;
        cfg.global_soft_high_water_bytes = 500;
        cfg.lanes[0].hard_high_water_bytes = 1000;
        cfg.lanes[1].hard_high_water_bytes = 1000;
        cfg.base_tick_budget_bytes = 100;
        cfg.max_tick_budget_bytes = 400;
        cfg.max_starvation_ticks = 100;

        // Feed congested equal load (120 B/tick each = 240 B/tick vs max budget 180 B/tick)
        // so queues build up and weighted Lyapunov share differentiates lanes 0 and 1.
        cfg.base_tick_budget_bytes = 120;
        cfg.max_tick_budget_bytes = 180;
        cfg.lanes[0].hard_high_water_bytes = 5_000;
        cfg.lanes[1].hard_high_water_bytes = 5_000;
        cfg.global_hard_high_water_bytes = 10_000;
        cfg.global_soft_high_water_bytes = 1_000;
        let mut sched = MaintenanceScheduler::new(cfg).unwrap();

        for tick in 1..=25u64 {
            sched.admit_write(0, 120, tick).unwrap();
            sched.admit_write(1, 120, tick).unwrap();
            while let Some(ticket) = sched.schedule_next(tick) {
                let bytes = ticket.accounted_bytes();
                sched.complete_success(ticket, bytes, tick).unwrap();
            }
            sched.check_invariants().unwrap();
        }
        let s0 = sched.lane_snapshot(0).unwrap();
        let s1 = sched.lane_snapshot(1).unwrap();
        assert!(
            s0.bytes_retired > s1.bytes_retired,
            "higher weight lane 0 ({}) should retire more than lane 1 ({})",
            s0.bytes_retired,
            s1.bytes_retired
        );
        assert!(
            s0.dirty_bytes < s1.dirty_bytes,
            "higher weight lane 0 dirty ({}) should be < lane 1 dirty ({})",
            s0.dirty_bytes,
            s1.dirty_bytes
        );

        // Now drain with zero arrivals: Lyapunov energy must strictly decrease to 0.
        let mut prev_energy = sched.lyapunov_energy();
        assert!(prev_energy > 0.0);
        for tick in 26..=120u64 {
            if sched.global_dirty_bytes() == 0 {
                break;
            }
            while let Some(ticket) = sched.schedule_next(tick) {
                let bytes = ticket.accounted_bytes();
                sched.complete_success(ticket, bytes, tick).unwrap();
            }
            let e = sched.lyapunov_energy();
            assert!(e < prev_energy, "energy did not decrease: {e} >= {prev_energy}");
            prev_energy = e;
        }
        assert_eq!(sched.global_dirty_bytes(), 0);
        assert_eq!(sched.lyapunov_energy(), 0.0);
    }

    #[test]
    fn tick_budget_scales_from_base_to_max_with_pressure() {
        let mut sched = MaintenanceScheduler::new(small_config(2)).unwrap();
        sched.admit_write(0, 50, 1).unwrap();
        assert_eq!(sched.tick_budget_limit(), 80);

        // Push global dirty to hard high-water (800 -> pressure == 1.0).
        sched.admit_write(0, 350, 2).unwrap();
        sched.admit_write(1, 400, 2).unwrap();
        assert_eq!(sched.global_dirty_bytes(), 800);
        assert_eq!(sched.tick_budget_limit(), 240);

        let mut spent = 0u64;
        while let Some(t) = sched.schedule_next(2) {
            let b = t.accounted_bytes();
            spent += b;
            sched.complete_success(t, b, 2).unwrap();
        }
        assert!(spent <= 240);
        assert!(spent > 80);
    }

    #[test]
    fn starvation_avoidance_rescues_small_lane_under_flood() {
        let mut cfg = small_config(3);
        cfg.lanes[0].hard_high_water_bytes = 2000;
        cfg.lanes[0].soft_high_water_bytes = 400;
        cfg.global_hard_high_water_bytes = 3000;
        cfg.global_soft_high_water_bytes = 600;
        cfg.max_starvation_ticks = 4;
        cfg.min_quantum_bytes = 16;
        cfg.base_tick_budget_bytes = 100;
        cfg.max_tick_budget_bytes = 200;

        let mut sched = MaintenanceScheduler::new(cfg).unwrap();
        // Tiny write on lane 1 at tick 0.
        sched.admit_write(1, 16, 0).unwrap();

        let mut lane1_serviced_tick = None;
        for tick in 0..=10u64 {
            // Flood lane 0 continuously.
            let room = 2000u64.saturating_sub(sched.lane_snapshot(0).unwrap().dirty_bytes);
            if room > 0 {
                sched.admit_write(0, room.min(300), tick).unwrap();
            }
            while let Some(t) = sched.schedule_next(tick) {
                if t.lane_id() == 1 {
                    assert_eq!(t.reason(), ScheduleReason::StarvationAvoidance);
                    lane1_serviced_tick = Some(tick);
                }
                let b = t.accounted_bytes();
                sched.complete_success(t, b, tick).unwrap();
            }
            if lane1_serviced_tick.is_some() {
                break;
            }
        }
        let serviced = lane1_serviced_tick.expect("lane 1 starved past ceiling");
        assert!(serviced <= 4, "lane 1 waited too long: serviced at tick {serviced}");
        assert_eq!(sched.lane_snapshot(1).unwrap().dirty_bytes, 0);
        assert!(sched.lane_snapshot(0).unwrap().bytes_retired > 0);
    }

    #[test]
    fn hard_high_water_backpressure_and_overflow_never_mutate_state() {
        let mut sched = MaintenanceScheduler::new(small_config(3)).unwrap();
        // Lane 0 hard cap = 400.
        let adm = sched.admit_write(0, 380, 1).unwrap();
        assert_eq!(adm.pressure, PressureLevel::Critical);
        assert!(sched.is_backpressured(0, 21));
        assert!(!sched.is_backpressured(0, 20));

        let err = sched.admit_write(0, 21, 1).unwrap_err();
        assert!(matches!(err, BackpressureError::LaneHighWater { lane_id: 0, .. }));
        assert_eq!(sched.lane_snapshot(0).unwrap().dirty_bytes, 380);
        assert_eq!(sched.lane_snapshot(0).unwrap().backpressure_rejects, 1);

        // Global hard cap = 800. Lane 1 can fit 400, lane 2 only 20.
        sched.admit_write(1, 400, 1).unwrap();
        let err = sched.admit_write(2, 21, 1).unwrap_err();
        assert!(matches!(err, BackpressureError::GlobalHighWater { .. }));
        assert_eq!(sched.lane_snapshot(2).unwrap().dirty_bytes, 0);
        assert_eq!(sched.global_dirty_bytes(), 780);

        // Overflow rejection: global_dirty is already 780, so adding u64::MAX overflows globally.
        assert!(matches!(
            sched.record_dirty_unbounded(2, u64::MAX, 1),
            Err(SchedulerError::Overflow { lane_id: 2 })
        ));
        assert_eq!(sched.lane_snapshot(2).unwrap().dirty_bytes, 0);

        // Fresh scheduler: push lane 2 to u64::MAX via unbounded record, then +1 overflows both paths.
        let mut sched2 = MaintenanceScheduler::new(small_config(3)).unwrap();
        assert_eq!(sched2.record_dirty_unbounded(2, u64::MAX, 1).unwrap(), u64::MAX);
        assert_eq!(sched2.lane_snapshot(2).unwrap().over_limit_records, 1);
        assert!(matches!(
            sched2.admit_write(2, 1, 1),
            Err(BackpressureError::Overflow { lane_id: 2 })
        ));
        assert!(matches!(
            sched2.record_dirty_unbounded(2, 1, 1),
            Err(SchedulerError::Overflow { lane_id: 2 })
        ));
        sched2.check_invariants().unwrap();

        // Global hard high-water rejection when lane has room but global cap is exceeded.
        let mut sched3 = MaintenanceScheduler::new(small_config(3)).unwrap();
        sched3.admit_write(0, 380, 1).unwrap();
        sched3.admit_write(1, 400, 1).unwrap();
        sched3.record_dirty_unbounded(2, 50, 2).unwrap();
        assert_eq!(sched3.lane_snapshot(2).unwrap().over_limit_records, 1);
        assert!(matches!(
            sched3.admit_write(2, 1, 2),
            Err(BackpressureError::GlobalHighWater { .. })
        ));
        sched3.check_invariants().unwrap();

        sched.check_invariants().unwrap();
    }

    #[test]
    fn failure_accounting_backoff_cancellation_and_recovery() {
        let mut cfg = small_config(2);
        cfg.backoff_base_ticks = 2;
        cfg.max_backoff_ticks = 8;
        cfg.degraded_threshold = 3;
        let mut sched = MaintenanceScheduler::new(cfg).unwrap();

        sched.admit_write(0, 100, 0).unwrap();
        sched.admit_write(1, 100, 0).unwrap();

        // Failure 1 -> backoff 2 (until tick 2).
        let t = sched.begin_lane_work(0, 50, 0).unwrap();
        let r1 = sched.complete_failure(t, FailureKind::IoError, 0).unwrap();
        assert_eq!(r1.consecutive_failures, 1);
        assert_eq!(r1.backoff_until_tick, 2);
        assert!(!r1.degraded);
        assert_eq!(r1.restored_bytes, 50);
        assert_eq!(sched.lane_snapshot(0).unwrap().dirty_bytes, 100);

        // Lane 0 is skipped while backed off, lane 1 proceeds normally.
        let next = sched.schedule_next(1).unwrap();
        assert_eq!(next.lane_id(), 1);
        sched.complete_success(next, 50, 1).unwrap();

        // Cancellation does not increment consecutive_failures or backoff.
        let tc = sched.begin_lane_work(0, 40, 2).unwrap();
        let rc = sched.cancel_ticket(tc, 2).unwrap();
        assert_eq!(rc.consecutive_failures, 1);
        assert_eq!(rc.backoff_until_tick, 2);

        // Failure 2 -> backoff 4 (until tick 6).
        let t2 = sched.begin_lane_work(0, 40, 2).unwrap();
        let r2 = sched.complete_failure(t2, FailureKind::Timeout, 2).unwrap();
        assert_eq!(r2.consecutive_failures, 2);
        assert_eq!(r2.backoff_until_tick, 6);
        assert!(!r2.degraded);

        // Failure 3 -> backoff capped at 8 (until tick 14), lane marked degraded.
        let t3 = sched.begin_lane_work(0, 40, 6).unwrap();
        let r3 = sched.complete_failure(t3, FailureKind::Full, 6).unwrap();
        assert_eq!(r3.consecutive_failures, 3);
        assert_eq!(r3.backoff_until_tick, 14);
        assert!(r3.degraded);

        // Failure 4 -> still capped at max_backoff_ticks = 8.
        let t4 = sched.begin_lane_work(0, 40, 14).unwrap();
        let r4 = sched.complete_failure(t4, FailureKind::Corruption, 14).unwrap();
        assert_eq!(r4.consecutive_failures, 4);
        assert_eq!(r4.backoff_until_tick, 22);

        // Stale ticket reclamation restores bytes without retiring debt.
        let t5 = sched.begin_lane_work(0, 60, 22).unwrap();
        let reclaimed = sched.reclaim_stale_tickets(5, 27);
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].ticket_id, Some(t5.ticket_id()));
        assert_eq!(reclaimed[0].restored_bytes, 60);
        assert_eq!(sched.lane_snapshot(0).unwrap().dirty_bytes, 100);

        // Once backend recovers, first non-zero success clears degraded & streak.
        let t6 = sched.begin_lane_work(0, 100, 35).unwrap();
        sched.complete_success(t6, 100, 35).unwrap();
        let s0 = sched.lane_snapshot(0).unwrap();
        assert_eq!(s0.dirty_bytes, 0);
        assert_eq!(s0.consecutive_failures, 0);
        assert!(!s0.degraded);
        assert_eq!(s0.failure_counts.io_error, 1);
        assert_eq!(s0.failure_counts.full, 1);
        assert_eq!(s0.failure_counts.timeout, 2); // 1 explicit + 1 stale reclaim
        assert_eq!(s0.failure_counts.corruption, 1);
        assert_eq!(s0.failure_counts.cancelled, 1);

        sched.check_invariants().unwrap();
    }

    #[test]
    fn permanent_failure_storm_bounds_debt_strictly_at_high_water() {
        let mut sched = MaintenanceScheduler::new(small_config(2)).unwrap();
        let mut rejected = 0u64;
        for tick in 0..500u64 {
            if sched.admit_write(0, 37, tick).is_err() {
                rejected += 1;
            }
            if sched.admit_write(1, 53, tick).is_err() {
                rejected += 1;
            }
            while let Some(ticket) = sched.schedule_next(tick) {
                sched
                    .complete_failure(ticket, FailureKind::IoError, tick)
                    .unwrap();
            }
            assert!(sched.lane_snapshot(0).unwrap().dirty_bytes <= 400);
            assert!(sched.lane_snapshot(1).unwrap().dirty_bytes <= 400);
            assert!(sched.global_dirty_bytes() <= 800);
            sched.check_invariants().unwrap();
        }
        assert!(rejected > 800);
        assert_eq!(sched.snapshot().total_bytes_retired, 0);
        assert_eq!(sched.global_dirty_bytes(), sched.snapshot().total_bytes_admitted);
    }

    #[test]
    fn non_monotonic_clock_never_panics_or_underflows() {
        let mut sched = MaintenanceScheduler::new(small_config(2)).unwrap();
        sched.admit_write(0, 50, 100).unwrap();
        let t = sched.schedule_next(50).unwrap();
        assert_eq!(t.issued_tick(), 100);
        sched.complete_success(t, 50, 10).unwrap();
        assert_eq!(sched.current_tick(), 100);
        sched.check_invariants().unwrap();
    }

    #[test]
    fn deterministic_adversarial_simulation_64_seeds() {
        fn run_seed(seed: u64) -> SchedulerSnapshot {
            let mut rng = Rng::new(seed ^ 0xD3B7_5C4E);
            let num_lanes = 5;
            let cfg = MaintenanceConfig {
                lanes: vec![
                    LaneConfig {
                        weight: 4.0,
                        soft_high_water_bytes: 200,
                        hard_high_water_bytes: 800,
                        max_in_flight_tickets: 1,
                    },
                    LaneConfig {
                        weight: 2.0,
                        soft_high_water_bytes: 150,
                        hard_high_water_bytes: 600,
                        max_in_flight_tickets: 2,
                    },
                    LaneConfig {
                        weight: 1.0,
                        soft_high_water_bytes: 100,
                        hard_high_water_bytes: 500,
                        max_in_flight_tickets: 1,
                    },
                    LaneConfig {
                        weight: 0.5,
                        soft_high_water_bytes: 300,
                        hard_high_water_bytes: 1200,
                        max_in_flight_tickets: 1,
                    },
                    LaneConfig {
                        weight: 1.5,
                        soft_high_water_bytes: 80,
                        hard_high_water_bytes: 320,
                        max_in_flight_tickets: 1,
                    },
                ],
                global_soft_high_water_bytes: 600,
                global_hard_high_water_bytes: 2200,
                base_tick_budget_bytes: 120,
                max_tick_budget_bytes: 480,
                min_quantum_bytes: 16,
                max_quantum_bytes: 180,
                max_starvation_ticks: 6,
                critical_ratio: 0.90,
                soft_water_penalty: 2.5,
                age_bias: 0.30,
                backoff_base_ticks: 1,
                max_backoff_ticks: 12,
                degraded_threshold: 3,
            };

            let mut sched = MaintenanceScheduler::new(cfg.clone()).unwrap();
            let mut ref_dirty = vec![0u64; num_lanes];
            let mut ref_admitted = 0u64;
            let mut ref_retired = 0u64;
            let mut in_flight: Vec<WorkTicket> = Vec::new();
            let kinds = [
                FailureKind::IoError,
                FailureKind::Full,
                FailureKind::Timeout,
                FailureKind::Corruption,
                FailureKind::Cancelled,
                FailureKind::Other,
            ];

            let mut tick = 0u64;
            for step in 0..800u64 {
                tick += rng.range(1, 3);
                let clock_arg = if rng.chance(1, 20) {
                    tick.saturating_sub(rng.range(1, 5))
                } else {
                    tick
                };

                // Dynamic weight perturbation.
                if step % 150 == 75 {
                    let l = rng.range(0, num_lanes as u64) as usize;
                    let w = 0.5 + (rng.range(0, 8) as f64) * 0.5;
                    sched.set_lane_weight(l, w).unwrap();
                }

                // Adversarial burst writes including lane 0 flood + occasional tiny lane 4 writes.
                let writes = rng.range(1, 6);
                for _ in 0..writes {
                    let lane = if rng.chance(2, 5) {
                        0
                    } else {
                        rng.range(0, num_lanes as u64) as usize
                    };
                    let bytes = if lane == 4 && rng.chance(1, 2) {
                        rng.range(1, 24)
                    } else if rng.chance(1, 8) {
                        rng.range(120, 350)
                    } else {
                        rng.range(1, 90)
                    };
                    match sched.admit_write(lane, bytes, clock_arg) {
                        Ok(adm) => {
                            ref_dirty[lane] += adm.accepted_bytes;
                            ref_admitted += adm.accepted_bytes;
                        }
                        Err(_) => {
                            assert!(sched.is_backpressured(lane, bytes));
                        }
                    }
                }

                // Simulate intermittent lane blackout on one rotating lane.
                let blackout_lane = if (step / 40) % 5 == 2 {
                    Some(((step / 200) % num_lanes as u64) as usize)
                } else {
                    None
                };

                // Issue tickets up to tick budget.
                let mut issued_this_tick = 0u64;
                while let Some(ticket) = sched.schedule_next(tick) {
                    issued_this_tick += ticket.accounted_bytes();
                    assert!(issued_this_tick <= sched.tick_budget_limit());
                    in_flight.push(ticket);
                }

                // Complete a random subset of in-flight tickets (simulating out-of-order async I/O).
                let mut still_in_flight = Vec::new();
                for ticket in in_flight.drain(..) {
                    if rng.chance(1, 5) {
                        still_in_flight.push(ticket);
                        continue;
                    }
                    let lane = ticket.lane_id();
                    if blackout_lane == Some(lane) || rng.chance(1, 7) {
                        let kind = kinds[rng.range(0, kinds.len() as u64) as usize];
                        sched.complete_failure(ticket, kind, tick).unwrap();
                    } else if rng.chance(1, 16) {
                        // Simulated stalled Ok(0).
                        let rep = sched.complete_success(ticket, 0, tick).unwrap();
                        assert_eq!(rep.retired_bytes, 0);
                    } else if rng.chance(1, 10) {
                        // Simulated partial flush.
                        let flushed = rng.range(1, ticket.accounted_bytes().max(2));
                        let rep = sched.complete_success(ticket, flushed, tick).unwrap();
                        ref_dirty[lane] -= rep.retired_bytes;
                        ref_retired += rep.retired_bytes;
                    } else if rng.chance(1, 12) {
                        // Simulated over-flush (excess must be retired explicitly).
                        let extra = rng.range(1, 40);
                        let rep = sched
                            .complete_success(ticket, ticket.accounted_bytes() + extra, tick)
                            .unwrap();
                        ref_dirty[lane] -= rep.retired_bytes;
                        ref_retired += rep.retired_bytes;
                        assert_eq!(rep.excess_flushed_bytes, extra);
                        let extra_retired = sched.retire_unclaimed(lane, extra, tick).unwrap();
                        ref_dirty[lane] -= extra_retired;
                        ref_retired += extra_retired;
                    } else {
                        let rep = sched
                            .complete_success(ticket, ticket.accounted_bytes(), tick)
                            .unwrap();
                        ref_dirty[lane] -= rep.retired_bytes;
                        ref_retired += rep.retired_bytes;
                    }
                }
                in_flight = still_in_flight;

                // Reclaim stale tickets periodically.
                if step % 25 == 0 {
                    let reclaimed = sched.reclaim_stale_tickets(6, tick);
                    let reclaimed_ids: Vec<u64> =
                        reclaimed.iter().filter_map(|r| r.ticket_id).collect();
                    in_flight.retain(|t| !reclaimed_ids.contains(&t.ticket_id()));
                }

                // Exact reference model & hard cap checks every single tick.
                let snap = sched.snapshot();
                for lane in 0..num_lanes {
                    assert_eq!(snap.lanes[lane].dirty_bytes, ref_dirty[lane]);
                    assert!(ref_dirty[lane] <= cfg.lanes[lane].hard_high_water_bytes);
                }
                assert_eq!(snap.global_dirty_bytes, ref_dirty.iter().sum::<u64>());
                assert!(snap.global_dirty_bytes <= cfg.global_hard_high_water_bytes);
                assert_eq!(snap.total_bytes_admitted, ref_admitted);
                assert_eq!(snap.total_bytes_retired, ref_retired);
                assert_eq!(ref_admitted, ref_retired + snap.global_dirty_bytes);
                sched.check_invariants().unwrap();
            }

            // Finish all remaining in-flight tickets and run fault-free drain to zero.
            for ticket in in_flight.drain(..) {
                let rep = sched
                    .complete_success(ticket, ticket.accounted_bytes(), tick)
                    .unwrap();
                ref_dirty[ticket.lane_id()] -= rep.retired_bytes;
                ref_retired += rep.retired_bytes;
            }
            for _ in 0..500 {
                tick += 1;
                if sched.global_dirty_bytes() == 0 {
                    break;
                }
                while let Some(ticket) = sched.schedule_next(tick) {
                    let b = ticket.accounted_bytes();
                    let rep = sched.complete_success(ticket, b, tick).unwrap();
                    ref_dirty[ticket.lane_id()] -= rep.retired_bytes;
                    ref_retired += rep.retired_bytes;
                }
            }
            let final_snap = sched.snapshot();
            assert_eq!(final_snap.global_dirty_bytes, 0);
            assert_eq!(final_snap.global_in_flight_bytes, 0);
            assert_eq!(final_snap.lyapunov_energy, 0.0);
            assert_eq!(final_snap.total_bytes_admitted, ref_admitted);
            assert_eq!(final_snap.total_bytes_retired, ref_admitted);
            assert_eq!(ref_retired, ref_admitted);
            assert!(final_snap.lanes.iter().all(|l| !l.degraded && l.dirty_bytes == 0));
            sched.check_invariants().unwrap();
            final_snap
        }

        // Verify 64 distinct adversarial seeds.
        for seed in 0..64u64 {
            let snap = run_seed(seed);
            assert!(snap.total_bytes_admitted > 0);
        }

        // Verify exact bit-for-bit determinism on repeated seed replay.
        let a = run_seed(0xCAFE_BABE);
        let b = run_seed(0xCAFE_BABE);
        assert_eq!(a, b);
    }

    #[test]
    fn lyapunov_stability_under_sustained_admissible_load() {
        let mut cfg = small_config(4);
        cfg.global_hard_high_water_bytes = 4000;
        cfg.global_soft_high_water_bytes = 800;
        for lane in &mut cfg.lanes {
            lane.soft_high_water_bytes = 250;
            lane.hard_high_water_bytes = 1000;
        }
        cfg.base_tick_budget_bytes = 160;
        cfg.max_tick_budget_bytes = 640;
        cfg.min_quantum_bytes = 20;
        cfg.max_quantum_bytes = 200;

        let mut sched = MaintenanceScheduler::new(cfg).unwrap();
        let mut rng = Rng::new(0x57AB_1117);
        let mut max_energy = 0.0f64;
        let mut energy_sum = 0.0f64;
        let ticks = 2_000u64;

        for tick in 1..=ticks {
            // Admissible arrival rate (~280 B/tick avg < 640 B/tick max budget) with bursts.
            for lane in 0..4usize {
                let burst = if rng.chance(1, 20) {
                    rng.range(80, 180)
                } else {
                    rng.range(20, 100)
                };
                sched.admit_write(lane, burst, tick).unwrap();
            }
            while let Some(ticket) = sched.schedule_next(tick) {
                let b = ticket.accounted_bytes();
                sched.complete_success(ticket, b, tick).unwrap();
            }
            let e = sched.lyapunov_energy();
            max_energy = max_energy.max(e);
            energy_sum += e;
            sched.check_invariants().unwrap();
        }

        let mean_energy = energy_sum / ticks as f64;
        // Hard-cap energy would be 4 * 0.5 * (1000 / 250)^2 = 32.0.
        assert!(
            mean_energy < 4.5,
            "expected bounded mean Lyapunov energy < 4.5 under admissible load, got {mean_energy:.3}"
        );
        assert!(
            max_energy < 10.0,
            "expected bounded peak Lyapunov energy < 10.0, got {max_energy:.3}"
        );
    }

    #[test]
    fn zero_progress_and_cancel_preserve_starvation_age_and_normalized_capacity_priority() {
        let mut cfg = small_config(2);
        cfg.lanes[0] = LaneConfig::new(1000, 2000); // large lane
        cfg.lanes[1] = LaneConfig::new(100, 200); // small lane
        cfg.global_soft_high_water_bytes = 1000;
        cfg.global_hard_high_water_bytes = 2200;
        cfg.max_starvation_ticks = 3;
        cfg.base_tick_budget_bytes = 100;
        cfg.max_tick_budget_bytes = 300;
        cfg.min_quantum_bytes = 20;
        cfg.max_quantum_bytes = 100;

        let mut sched = MaintenanceScheduler::new(cfg).unwrap();
        // Large lane has 400 bytes (40% of soft), small lane has 90 bytes (90% of soft).
        sched.admit_write(0, 400, 1).unwrap();
        sched.admit_write(1, 90, 1).unwrap();

        // Normalized Lyapunov gradient favors small lane (0.9 > 0.4), giving it
        // round(100 * 0.9 / (0.9 + 0.4)) = 69 bytes out of the 100-byte tick budget.
        let t1 = sched.schedule_next(1).unwrap();
        assert_eq!(t1.lane_id(), 1);
        assert_eq!(t1.accounted_bytes(), 69);
        // Zero-progress completion at tick 4 must restore waiting_since_tick = Some(1).
        sched.complete_success(t1, 0, 4).unwrap();
        let snap1 = sched.lane_snapshot(1).unwrap();
        assert_eq!(snap1.waiting_since_tick, Some(1));
        assert_eq!(snap1.starvation_age_ticks, 3);
        assert_eq!(snap1.dirty_bytes, 90);

        // Both lanes share age == 3 at tick 4; lane 0 breaks the tie, and then
        // starvation rotation immediately selects lane 1 with StarvationAvoidance.
        let t_rot = sched.schedule_next(4).unwrap();
        assert_eq!(t_rot.lane_id(), 0);
        assert_eq!(t_rot.reason(), ScheduleReason::StarvationAvoidance);
        let t2 = sched.schedule_next(4).unwrap();
        assert_eq!(t2.lane_id(), 1);
        assert_eq!(t2.reason(), ScheduleReason::StarvationAvoidance);
        // Cancelling also preserves waiting_since_tick = Some(1).
        sched.cancel_ticket(t2, 5).unwrap();
        sched.cancel_ticket(t_rot, 5).unwrap();
        let snap1_after = sched.lane_snapshot(1).unwrap();
        assert_eq!(snap1_after.waiting_since_tick, Some(1));
        assert_eq!(snap1_after.starvation_age_ticks, 4);

        sched.check_invariants().unwrap();
    }
}

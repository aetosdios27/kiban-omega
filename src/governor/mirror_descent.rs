//! Layer F — Entropic Mirror-Descent Governor on the RUM Resource Simplex.
//!
//! Dynamically allocates the engine's memory/CPU budget across
//! `[read_cache, write_buffer, compaction_io]` using multiplicative-weights
//! updates `x_{t+1, i} ∝ x_{t, i} · exp(-η · g_{t, i})`, adapting automatically
//! to workload phase shifts (write burst -> point-read storm -> crystal/range storm).

/// 3-way RUM resource simplex allocation (`sum == 1.0`, each `>= min_floor`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RumAllocation {
    pub read_cache: f64,
    pub write_buffer: f64,
    pub compaction_io: f64,
}

/// Entropic Mirror-Descent Governor (multiplicative weights on the 3-simplex).
#[derive(Clone, Debug)]
pub struct MirrorDescentGovernor {
    weights: [f64; 3],
    eta: f64,
    min_floor: f64,
}

impl MirrorDescentGovernor {
    /// Creates a governor starting at uniform `(1/3, 1/3, 1/3)` with step size `eta`
    /// and minimum floor per resource `min_floor` (e.g. `0.05`).
    pub fn new(eta: f64, min_floor: f64) -> Self {
        assert!(eta > 0.0 && min_floor >= 0.0 && min_floor * 3.0 < 1.0);
        Self {
            weights: [1.0 / 3.0; 3],
            eta,
            min_floor,
        }
    }

    #[inline]
    pub fn allocation(&self) -> RumAllocation {
        RumAllocation {
            read_cache: self.weights[0],
            write_buffer: self.weights[1],
            compaction_io: self.weights[2],
        }
    }

    /// Applies one Entropic Mirror-Descent step given observed loss gradients
    /// `grad = [∂J/∂read_cache, ∂J/∂write_buffer, ∂J/∂compaction_io]`
    /// (negative gradient indicates a starving subsystem that should receive MORE budget).
    pub fn step(&mut self, grad: [f64; 3]) -> RumAllocation {
        // Normalize gradient by L-inf norm (capped at 1.0) so large 1/x^2 spikes
        // never cause simplex oscillation.
        let max_g = grad[0].abs().max(grad[1].abs()).max(grad[2].abs()).max(1.0);
        let exps = [
            -self.eta * (grad[0] / max_g),
            -self.eta * (grad[1] / max_g),
            -self.eta * (grad[2] / max_g),
        ];
        let max_e = exps[0].max(exps[1]).max(exps[2]);
        let mut unnorm = [0.0f64; 3];
        let mut sum = 0.0f64;
        for i in 0..3 {
            unnorm[i] = self.weights[i] * (exps[i] - max_e).exp();
            sum += unnorm[i];
        }
        // Normalize & project onto simplex with `min_floor` safety bound.
        let free_mass = 1.0 - 3.0 * self.min_floor;
        for i in 0..3 {
            self.weights[i] = self.min_floor + free_mass * (unnorm[i] / sum);
        }
        self.allocation()
    }
}

#[cfg(test)]
mod tests {
    use super::MirrorDescentGovernor;

    #[test]
    fn mirror_descent_adapts_across_3_phase_workload_shift() {
        let mut gov = MirrorDescentGovernor::new(0.4, 0.05);
        // Simulate loss J(x) = demand_r / x_r + demand_w / x_w + demand_c / x_c
        // Gradient ∂J/∂x_i = -demand_i / x_i^2.
        let phases = [
            ([0.1, 0.7, 0.2], "write_burst"),
            ([0.75, 0.15, 0.10], "point_read_storm"),
            ([0.2, 0.1, 0.7], "compaction_range_storm"),
        ];

        let mut static_loss = 0.0f64;
        let mut gov_loss = 0.0f64;
        let static_w = [1.0 / 3.0; 3];

        for &(demand, label) in &phases {
            for _ in 0..40 {
                let a = gov.allocation();
                let x = [a.read_cache, a.write_buffer, a.compaction_io];
                static_loss += demand[0] / static_w[0] + demand[1] / static_w[1] + demand[2] / static_w[2];
                gov_loss += demand[0] / x[0] + demand[1] / x[1] + demand[2] / x[2];

                let grad = [
                    -demand[0] / (x[0] * x[0]),
                    -demand[1] / (x[1] * x[1]),
                    -demand[2] / (x[2] * x[2]),
                ];
                gov.step(grad);
            }
            let a = gov.allocation();
            match label {
                "write_burst" => assert!(a.write_buffer > a.read_cache && a.write_buffer > a.compaction_io),
                "point_read_storm" => assert!(a.read_cache > a.write_buffer && a.read_cache > a.compaction_io),
                _ => assert!(a.compaction_io > a.read_cache && a.compaction_io > a.write_buffer),
            }
        }
        assert!(
            gov_loss < static_loss * 0.90,
            "expected governor loss ({gov_loss:.1}) < 90% of static ({static_loss:.1})"
        );
    }
}

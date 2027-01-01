//! Post-hoc **`EDM2` Power-Law EMA** (`arXiv:2312.02696`) and `TailEma` trackers over flat
//! parameter vectors, matching `prism_optimizer_training_spec.md` (v3):
//! - `EDM2_GAMMA_SHARP = 16.972_198_6` (`sigma_rel = 0.05`)
//! - `EDM2_GAMMA_SMOOTH = 5.253_765_0` (`sigma_rel = 0.12`)
//! - Step update: `beta_t = (1 - 1/t)^(gamma + 1)` (`t >= 1`), `theta_ema <- beta_t * theta_ema + (1 - beta_t) * theta_t`.

/// Exact cubic root `gamma_1` for `EDM2` relative width `sigma_rel = 0.05`.
pub const EDM2_GAMMA_SHARP: f64 = 16.972_198_6;
/// Exact cubic root `gamma_2` for `EDM2` relative width `sigma_rel = 0.12`.
pub const EDM2_GAMMA_SMOOTH: f64 = 5.253_765_0;

/// Compute the exact `EDM2` power-law decay factor `beta_t = (1 - 1/t)^(gamma + 1)` for step `t >= 1`.
#[inline]
#[must_use]
pub fn edm2_beta(step: usize, gamma: f64) -> f64 {
    if step <= 1 {
        return 0.0;
    }
    let t = step as f64;
    (1.0 - 1.0 / t).powf(gamma + 1.0)
}

/// Power-law EMA tracker over a flat `f64` parameter snapshot.
#[derive(Clone, Debug)]
pub struct PowerLawEma {
    gamma: f64,
    step: usize,
    shadow: Vec<f64>,
}

impl PowerLawEma {
    /// Create a new `EDM2` power-law EMA tracker with exponent `gamma > 0`.
    #[must_use]
    pub fn new(gamma: f64, init_params: &[f64]) -> Self {
        assert!(gamma.is_finite() && gamma > 0.0, "gamma must be finite > 0");
        Self {
            gamma,
            step: 0,
            shadow: init_params.to_vec(),
        }
    }

    /// Update shadow weights with the current step's parameter snapshot.
    pub fn update(&mut self, params: &[f64]) {
        assert_eq!(params.len(), self.shadow.len());
        self.step += 1;
        let beta = edm2_beta(self.step, self.gamma);
        let one_m_beta = 1.0 - beta;
        for (s, &p) in self.shadow.iter_mut().zip(params.iter()) {
            *s = beta * (*s) + one_m_beta * p;
        }
    }

    /// Current shadow parameter slice.
    #[must_use]
    pub fn shadow(&self) -> &[f64] {
        &self.shadow
    }

    /// Number of updates applied.
    #[must_use]
    pub const fn step(&self) -> usize {
        self.step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edm2_power_law_ema_step1_resets_and_tracks_converging_iterate() {
        assert!((edm2_beta(1, EDM2_GAMMA_SHARP) - 0.0).abs() < 1e-12);
        let b100 = edm2_beta(100, EDM2_GAMMA_SHARP);
        assert!(b100 > 0.8 && b100 < 0.9, "unexpected beta_100={b100}");
        let mut ema = PowerLawEma::new(EDM2_GAMMA_SMOOTH, &[10.0, -10.0]);
        for t in 1..=200 {
            let noise = if t % 2 == 0 { 0.5 } else { -0.5 };
            ema.update(&[1.0 + noise, -2.0 - noise]);
        }
        assert!((ema.shadow()[0] - 1.0).abs() < 0.05);
        assert!((ema.shadow()[1] + 2.0).abs() < 0.05);
    }
}

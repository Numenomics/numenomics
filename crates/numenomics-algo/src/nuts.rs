//! Multinomial No-U-Turn Sampler (NUTS) with dual-averaging step-size adaptation,
//! Welford diagonal mass-matrix adaptation, and `Philox-4x32-10` substreams.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{
    ExecutionDevice, InferencePlan, NutsExecutionToken, NutsPlan, PreparedParallelRun, PreparedRun,
};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload,
};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{log_add_exp, make_provenance};

/// Diagonal mass-matrix adaptation estimator used during NUTS warmup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetricAdaptation {
    /// Classic Stan Welford position-variance estimator.
    #[default]
    WelfordPosition,
    /// Expanding-window geometric mean of position variance and inverse score variance
    /// (`nutpie` / Fisher adaptation), regularized in log-space.
    FisherGeometricMean,
}

fn default_walnuts_delta_h() -> f64 {
    0.5
}

fn default_walnuts_max_halvings() -> u8 {
    4
}

/// Configuration parameters for Multinomial NUTS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NutsConfig {
    /// Target Metropolis acceptance statistic for dual averaging (default `0.8`).
    pub target_accept: f64,
    /// Maximum binary tree depth `D` (at most `2^D - 1` leapfrog steps; default `10`).
    pub max_tree_depth: usize,
    /// Energy error threshold above which a transition is flagged divergent (default `1000.0`).
    pub max_delta_h: f64,
    /// Optional fixed initial step size; if `None`, found via Hoffman–Gelman Algorithm 4.
    pub initial_step_size: Option<f64>,
    /// Whether to adapt a diagonal inverse mass matrix during warmup (default `true`).
    pub adapt_mass_matrix: bool,
    /// Diagonal metric adaptation estimator (default `WelfordPosition` for backward compatibility;
    /// Cascade uses `FisherGeometricMean`).
    #[serde(default)]
    pub metric_adaptation: MetricAdaptation,
    /// Enable WALNUTS within-orbit dyadic micro-stepping with exact time-reversibility check
    /// (default `false` in `NutsConfig::default()`, `true` in `CascadeConfig::default()`).
    #[serde(default)]
    pub enable_walnuts_microstep: bool,
    /// Local Hamiltonian energy-error tolerance for WALNUTS micro-stepping (default `0.5`).
    #[serde(default = "default_walnuts_delta_h")]
    pub walnuts_delta_h: f64,
    /// Maximum dyadic halvings `k_max` (`2^k` micro-steps) for WALNUTS (default `4`).
    #[serde(default = "default_walnuts_max_halvings")]
    pub walnuts_max_halvings: u8,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            target_accept: 0.8,
            max_tree_depth: 10,
            max_delta_h: 1000.0,
            initial_step_size: None,
            adapt_mass_matrix: true,
            metric_adaptation: MetricAdaptation::WelfordPosition,
            enable_walnuts_microstep: false,
            walnuts_delta_h: default_walnuts_delta_h(),
            walnuts_max_halvings: default_walnuts_max_halvings(),
        }
    }
}

/// Output of a single NUTS chain execution.
///
/// Designed so `numenomics-engine` (Layer 3) can invoke [`run_nuts_chain`] concurrently
/// over a `PreparedParallelRun` and then assemble the final [`InferenceResult`] via
/// [`assemble_nuts_result`].
#[derive(Clone, Debug, PartialEq)]
pub struct NutsChainOutput {
    /// Post-warmup draws in row-major `[n_draws, dim]` order.
    pub draws: Vec<f64>,
    /// Hamiltonian energies `H(q, p)` recorded at each post-warmup draw (for E-BFMI).
    pub energies: Vec<f64>,
    /// Count of divergent transitions during post-warmup sampling.
    pub n_divergent: u64,
    /// Adapted step size used during production sampling.
    pub final_step_size: f64,
    /// Adapted diagonal inverse mass matrix `M^{-1}`.
    pub inv_mass_diag: Vec<f64>,
}

/// Dual-averaging step-size adapter (Hoffman & Gelman 2014).
#[derive(Clone, Debug)]
struct DualAveraging {
    mu: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    log_eps: f64,
    log_eps_bar: f64,
    h_bar: f64,
    m: u64,
}

impl DualAveraging {
    fn new(initial_eps: f64, target_accept: f64) -> Self {
        let eps = initial_eps.clamp(1e-7, 10.0);
        Self {
            mu: (10.0 * eps).ln(),
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            log_eps: eps.ln(),
            log_eps_bar: eps.ln(),
            h_bar: 0.0,
            m: 0,
        }
    }

    fn reset(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-7, 10.0);
        self.mu = (10.0 * clamped).ln();
        self.log_eps = clamped.ln();
        self.log_eps_bar = clamped.ln();
        self.h_bar = 0.0;
        self.m = 0;
    }

    #[allow(clippy::cast_precision_loss)]
    fn update(&mut self, accept_stat: f64) -> f64 {
        self.m += 1;
        let m_f = self.m as f64;
        let stat = if accept_stat.is_finite() {
            accept_stat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w = 1.0 / (m_f + self.t0);
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target_accept - stat);
        self.log_eps = (self.mu - (m_f.sqrt() / self.gamma) * self.h_bar).clamp(-16.0, 4.0);
        let eta = m_f.powf(-self.kappa);
        self.log_eps_bar = eta * self.log_eps + (1.0 - eta) * self.log_eps_bar;
        self.log_eps.exp()
    }

    fn final_step_size(&self) -> f64 {
        if self.m == 0 {
            self.log_eps.exp()
        } else {
            self.log_eps_bar.exp()
        }
    }
}

/// Online Welford variance estimator for diagonal mass-matrix adaptation.
#[derive(Clone, Debug)]
struct WelfordDiag {
    n: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl WelfordDiag {
    fn new(dim: usize) -> Self {
        Self {
            n: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    fn reset(&mut self) {
        self.n = 0;
        self.mean.fill(0.0);
        self.m2.fill(0.0);
    }

    #[allow(clippy::cast_precision_loss)]
    fn push(&mut self, x: &[f64]) {
        self.n += 1;
        let n_f = self.n as f64;
        for (i, &xi) in x.iter().enumerate() {
            let delta = xi - self.mean[i];
            self.mean[i] += delta / n_f;
            let delta2 = xi - self.mean[i];
            self.m2[i] += delta * delta2;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn write_regularized_variance(&self, out: &mut [f64]) {
        if self.n < 3 {
            out.fill(1.0);
            return;
        }
        let n_f = self.n as f64;
        // Stan-style shrinkage toward 1e-3 with weight 5 / (n + 5).
        let w = n_f / (n_f + 5.0);
        let shrink = (5.0 / (n_f + 5.0)) * 1e-3;
        for (dst, &m2i) in out.iter_mut().zip(self.m2.iter()) {
            let sample_var = m2i / (n_f - 1.0);
            *dst = (w * sample_var + shrink).clamp(1e-6, 1e6);
        }
    }
}

/// Paired `(z, grad)` diagonal metric accumulator for Fisher geometric-mean
/// (`sqrt(v_z / v_g)`) adaptation with log-space shrinkage.
#[derive(Clone, Debug)]
struct PairedMetricAdapter {
    pos: WelfordDiag,
    score: WelfordDiag,
    n_distinct: usize,
    last_pos: Vec<f64>,
    has_last: bool,
}

impl PairedMetricAdapter {
    fn new(dim: usize) -> Self {
        Self {
            pos: WelfordDiag::new(dim),
            score: WelfordDiag::new(dim),
            n_distinct: 0,
            last_pos: vec![0.0; dim],
            has_last: false,
        }
    }

    fn reset(&mut self) {
        self.pos.reset();
        self.score.reset();
        self.n_distinct = 0;
        self.has_last = false;
    }

    /// Accumulate a paired `(z, grad)` sample strictly on non-divergent steps with all-finite
    /// position and gradient vectors.
    fn push(&mut self, z: &[f64], grad: &[f64], divergent: bool) {
        if divergent || !z.iter().all(|v| v.is_finite()) || !grad.iter().all(|g| g.is_finite()) {
            return;
        }
        let is_distinct = if self.has_last {
            self.last_pos
                .iter()
                .zip(z.iter())
                .any(|(&a, &b)| (a - b).abs() > 0.0)
        } else {
            true
        };
        if is_distinct {
            self.n_distinct += 1;
            self.last_pos.copy_from_slice(z);
            self.has_last = true;
        }
        self.pos.push(z);
        self.score.push(grad);
    }

    /// Update diagonal inverse mass matrix `M^{-1}` in-place via Fisher geometric mean
    /// (`sqrt(v_z / v_g)`), shrinking in log-space (`w = n / (n + 5)` toward `0`, regularizing
    /// `v_z, v_g` toward `1.0`), clamping `log(m_j^{-1}) in [-ln(10^3), +ln(10^3)]`, and retaining
    /// `inv_mass[j]` on any failure.
    #[allow(clippy::cast_precision_loss)]
    fn write_fisher_inv_mass(&self, inv_mass: &mut [f64]) {
        if self.n_distinct < 10 || self.pos.n < 10 {
            return;
        }
        let n_f = self.pos.n as f64;
        let denom = n_f - 1.0;
        let w = n_f / (n_f + 5.0);
        let max_log = 1_000.0_f64.ln();

        for (j, slot) in inv_mass.iter_mut().enumerate() {
            let v_z = self.pos.m2[j] / denom;
            let v_g = self.score.m2[j] / denom;
            if v_z.is_finite() && v_z > 0.0 && v_g.is_finite() && v_g > 0.0 {
                let log_var_pos = w * v_z.ln();
                let log_var_score = w * v_g.ln();
                let log_inv_m = (0.5 * (log_var_pos - log_var_score)).clamp(-max_log, max_log);
                let val = log_inv_m.exp();
                if val.is_finite() && val > 0.0 {
                    *slot = val;
                }
            }
        }
    }
}

/// Schedule action at the end of a warmup step `step` (0-indexed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlowWindowAction {
    /// Continue accumulating without installing.
    None,
    /// Install an intermediate metric refresh (every `<= 100` draws) without clearing accumulator.
    RefreshKeep,
    /// Install metric at window boundary and reset accumulator for the next expanding window.
    InstallAndReset,
}

/// Build Stan/`nutpie`-style expanding slow adaptation schedule (25-50-100-200 draws,
/// refreshing every `<= 100` draws, discarding initial fast transient, ending with a
/// terminal step-size-only freeze window).
fn build_warmup_schedule(
    n_warmup: usize,
    adapt_mass: bool,
) -> (usize, usize, Vec<SlowWindowAction>) {
    let mut actions = vec![SlowWindowAction::None; n_warmup];
    if !adapt_mass || n_warmup < 40 {
        return (n_warmup, n_warmup, actions);
    }
    let init_fast = ((n_warmup * 15) / 100).clamp(15, 75);
    let term_fast = ((n_warmup * 15) / 100).clamp(15, 50);
    if init_fast + term_fast + 20 > n_warmup {
        let slow_start = (n_warmup * 15) / 100;
        let slow_end = (n_warmup * 85) / 100;
        if slow_end > slow_start + 10 {
            actions[slow_end - 1] = SlowWindowAction::InstallAndReset;
            return (slow_start, slow_end, actions);
        }
        return (n_warmup, n_warmup, actions);
    }

    let slow_start = init_fast;
    let slow_end = n_warmup - term_fast;
    let mut cursor = slow_start;
    let mut win_len = 25_usize;

    while cursor < slow_end {
        let remaining = slow_end - cursor;
        let actual_len = if remaining < win_len + 25 {
            remaining
        } else {
            win_len
        };
        let end = cursor + actual_len;
        // Refresh every <= 100 draws inside long windows.
        let mut refresh = cursor + 100;
        while refresh < end {
            actions[refresh - 1] = SlowWindowAction::RefreshKeep;
            refresh += 100;
        }
        actions[end - 1] = SlowWindowAction::InstallAndReset;
        cursor = end;
        win_len = (win_len * 2).min(200);
    }

    (slow_start, slow_end, actions)
}

/// Kinetic energy `0.5 * sum_i inv_mass[i] * p[i]^2`.
#[inline]
fn kinetic_energy(p: &[f64], inv_mass: &[f64]) -> f64 {
    0.5 * p
        .iter()
        .zip(inv_mass.iter())
        .map(|(&pi, &mi)| mi * pi * pi)
        .sum::<f64>()
}

/// Generalized U-turn criterion (Betancourt 2017):
/// `(q_plus - q_minus) . (M^{-1} p_minus) >= 0 && (q_plus - q_minus) . (M^{-1} p_plus) >= 0`.
#[inline]
fn no_u_turn(
    q_minus: &[f64],
    q_plus: &[f64],
    p_minus: &[f64],
    p_plus: &[f64],
    inv_mass: &[f64],
) -> bool {
    let mut dot_minus = 0.0;
    let mut dot_plus = 0.0;
    for i in 0..q_minus.len() {
        let dq = q_plus[i] - q_minus[i];
        let v_minus = inv_mass[i] * p_minus[i];
        let v_plus = inv_mass[i] * p_plus[i];
        dot_minus += dq * v_minus;
        dot_plus += dq * v_plus;
    }
    dot_minus >= 0.0 && dot_plus >= 0.0
}

/// Subtree buffers for recursive multinomial NUTS tree construction (reused across steps).
struct SubTree {
    theta_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    lp_minus: f64,
    theta_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    lp_plus: f64,
    theta_prop: Vec<f64>,
    lp_prop: f64,
    grad_prop: Vec<f64>,
    energy_prop: f64,
    log_sum_weight: f64,
    valid: bool,
    divergent: bool,
    sum_alpha: f64,
    n_alpha: usize,
}

impl SubTree {
    fn new(dim: usize) -> Self {
        Self {
            theta_minus: vec![0.0; dim],
            p_minus: vec![0.0; dim],
            grad_minus: vec![0.0; dim],
            lp_minus: f64::NEG_INFINITY,
            theta_plus: vec![0.0; dim],
            p_plus: vec![0.0; dim],
            grad_plus: vec![0.0; dim],
            lp_plus: f64::NEG_INFINITY,
            theta_prop: vec![0.0; dim],
            lp_prop: f64::NEG_INFINITY,
            grad_prop: vec![0.0; dim],
            energy_prop: f64::INFINITY,
            log_sum_weight: f64::NEG_INFINITY,
            valid: false,
            divergent: false,
            sum_alpha: 0.0,
            n_alpha: 0,
        }
    }
}

/// Reusable per-chain NUTS scratch buffers eliminating per-leapfrog and per-draw heap allocations.
struct NutsWorkspace {
    p0: Vec<f64>,
    p_half: Vec<f64>,
    theta_new: Vec<f64>,
    grad_new: Vec<f64>,
    p_new: Vec<f64>,
    walnuts_q: Vec<f64>,
    walnuts_p: Vec<f64>,
    walnuts_g: Vec<f64>,
    walnuts_q_next: Vec<f64>,
    walnuts_p_next: Vec<f64>,
    walnuts_g_next: Vec<f64>,
    sqrt_mass: Vec<f64>,
    theta_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    lp_minus: f64,
    theta_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    lp_plus: f64,
    start_theta: Vec<f64>,
    start_p: Vec<f64>,
    start_grad: Vec<f64>,
    start_lp: f64,
    cur_sub: SubTree,
    first_stack: Vec<SubTree>,
}

impl NutsWorkspace {
    fn new(dim: usize, max_tree_depth: usize) -> Self {
        Self {
            p0: vec![0.0; dim],
            p_half: vec![0.0; dim],
            theta_new: vec![0.0; dim],
            grad_new: vec![0.0; dim],
            p_new: vec![0.0; dim],
            walnuts_q: vec![0.0; dim],
            walnuts_p: vec![0.0; dim],
            walnuts_g: vec![0.0; dim],
            walnuts_q_next: vec![0.0; dim],
            walnuts_p_next: vec![0.0; dim],
            walnuts_g_next: vec![0.0; dim],
            sqrt_mass: vec![1.0; dim],
            theta_minus: vec![0.0; dim],
            p_minus: vec![0.0; dim],
            grad_minus: vec![0.0; dim],
            lp_minus: f64::NEG_INFINITY,
            theta_plus: vec![0.0; dim],
            p_plus: vec![0.0; dim],
            grad_plus: vec![0.0; dim],
            lp_plus: f64::NEG_INFINITY,
            start_theta: vec![0.0; dim],
            start_p: vec![0.0; dim],
            start_grad: vec![0.0; dim],
            start_lp: f64::NEG_INFINITY,
            cur_sub: SubTree::new(dim),
            first_stack: (0..max_tree_depth).map(|_| SubTree::new(dim)).collect(),
        }
    }

    fn update_inv_mass(&mut self, inv_mass: &[f64]) {
        for (dst, &mi) in self.sqrt_mass.iter_mut().zip(inv_mass.iter()) {
            *dst = mi.sqrt().recip();
        }
    }
}

/// Execute one symplectic leapfrog step in-place with step size `eps` (signed by direction `dir`).
///
/// Returns `Ok(Some(lp_new))` on a finite step, or `Ok(None)` on divergence/outside-support.
#[allow(clippy::too_many_arguments)]
fn leapfrog_step_in_place<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    inv_mass: &[f64],
    eps: f64,
    p_half: &mut [f64],
    theta_new: &mut [f64],
    grad_new: &mut [f64],
    p_new: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    let dim = theta.len();
    let half_eps = 0.5 * eps;
    let mut ok = true;
    for i in 0..dim {
        let ph = p[i] + half_eps * grad[i];
        let tn = theta[i] + eps * inv_mass[i] * ph;
        p_half[i] = ph;
        theta_new[i] = tn;
        ok &= ph.is_finite() & tn.is_finite();
    }
    if !ok {
        return Ok(None);
    }

    match eval.log_density_grad(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_new)) => {
            if !lp_new.is_finite() {
                return Ok(None);
            }
            let mut ok_p = true;
            for i in 0..dim {
                let gi = grad_new[i];
                let pn = p_half[i] + half_eps * gi;
                p_new[i] = pn;
                ok_p &= gi.is_finite() & pn.is_finite();
            }
            if !ok_p {
                return Ok(None);
            }
            Ok(Some(lp_new))
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => Ok(None),
        Err(fatal) => Err(fatal),
    }
}

/// Heuristic initial step-size search (Hoffman & Gelman 2014, Algorithm 4).
fn find_reasonable_step_size<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    lp: f64,
    grad: &[f64],
    inv_mass: &[f64],
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<f64, OracleError> {
    for (p_slot, &sqrt_m) in ws.p0.iter_mut().zip(ws.sqrt_mass.iter()) {
        *p_slot = rng.normal_f64() * sqrt_m;
    }
    let h0 = -lp + kinetic_energy(&ws.p0, inv_mass);

    let mut eps = 1.0_f64;
    let first_log_accept = match leapfrog_step_in_place(
        eval,
        theta,
        &ws.p0,
        grad,
        inv_mass,
        eps,
        &mut ws.p_half,
        &mut ws.theta_new,
        &mut ws.grad_new,
        &mut ws.p_new,
    )? {
        Some(lp1) => {
            let h1 = -lp1 + kinetic_energy(&ws.p_new, inv_mass);
            h0 - h1
        }
        None => f64::NEG_INFINITY,
    };

    let target = -(2.0_f64.ln());
    let direction: f64 = if first_log_accept > target { 1.0 } else { -1.0 };

    for _ in 0..30 {
        let next_eps = if direction > 0.0 {
            eps * 2.0
        } else {
            eps * 0.5
        };
        if !(1e-6..=10.0).contains(&next_eps) {
            break;
        }
        eps = next_eps;
        let log_accept = match leapfrog_step_in_place(
            eval,
            theta,
            &ws.p0,
            grad,
            inv_mass,
            eps,
            &mut ws.p_half,
            &mut ws.theta_new,
            &mut ws.grad_new,
            &mut ws.p_new,
        )? {
            Some(lp1) => {
                let h1 = -lp1 + kinetic_energy(&ws.p_new, inv_mass);
                h0 - h1
            }
            None => f64::NEG_INFINITY,
        };
        if (direction > 0.0 && log_accept <= target) || (direction < 0.0 && log_accept >= target) {
            break;
        }
    }
    Ok(eps.clamp(1e-5, 2.0))
}

/// Outcome of a single (optionally WALNUTS dyadic micro-stepped) leapfrog macro-step.
enum WalnutsStepOutcome {
    /// Accepted finite, time-reversible step with resulting `log_density`, selected
    /// dyadic halving level `halvings` (`2^halvings` micro-steps), and optional
    /// `k = 0` macro-step acceptance statistic (used for warmup dual averaging so `eps`
    /// adapts to the macro step size rather than blowing up when micro-stepping activates).
    Accepted {
        lp: f64,
        halvings: u8,
        macro_alpha: Option<f64>,
    },
    /// Rejected by the WALNUTS backward coarser-level reversibility check:
    /// terminates subtree with zero weight (`valid = false`) for exact detailed balance,
    /// without counting as a numerical Hamiltonian divergence.
    ReversibilityRejected,
    /// Numerical divergence (non-finite state/gradient or outside support).
    Divergent,
}

/// Public diagnostic outcome for [`walnuts_step_probe`] (exact single-step involution testing).
#[derive(Clone, Debug, PartialEq)]
pub enum WalnutsProbeOutcome {
    /// Step accepted at dyadic halving level `halvings` (`2^halvings` micro-steps).
    Accepted {
        /// Resulting position `q'`.
        theta: Vec<f64>,
        /// Resulting momentum `p'`.
        p: Vec<f64>,
        /// Resulting log-density `log p(q')`.
        lp: f64,
        /// Selected dyadic halving level `k`.
        halvings: u8,
    },
    /// Step rejected by the exact backward coarser-level reversibility check (`j in 0..k`).
    ReversibilityRejected,
    /// Step diverged (non-finite state/gradient or outside support).
    Divergent,
}

/// Execute a single WALNUTS leapfrog macro-step from `(theta, p)` with step size `h`,
/// returning the exact [`WalnutsProbeOutcome`] (used to verify exact involution/reversibility).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn walnuts_step_probe<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    inv_mass: &[f64],
    h: f64,
    config: &NutsConfig,
) -> Result<WalnutsProbeOutcome, OracleError> {
    let dim = theta.len();
    let mut ws = NutsWorkspace::new(dim, 1);
    ws.start_theta.copy_from_slice(theta);
    ws.start_p.copy_from_slice(p);
    match eval.log_density_grad(&ws.start_theta, &mut ws.start_grad)? {
        EvalOutcome::Finite(lp0)
            if lp0.is_finite() && ws.start_grad.iter().all(|g| g.is_finite()) =>
        {
            ws.start_lp = lp0;
        }
        _ => return Ok(WalnutsProbeOutcome::Divergent),
    }

    match walnuts_leapfrog_step(eval, inv_mass, h, config, &mut ws)? {
        WalnutsStepOutcome::Accepted { lp, halvings, .. } => Ok(WalnutsProbeOutcome::Accepted {
            theta: ws.theta_new,
            p: ws.p_new,
            lp,
            halvings,
        }),
        WalnutsStepOutcome::ReversibilityRejected => Ok(WalnutsProbeOutcome::ReversibilityRejected),
        WalnutsStepOutcome::Divergent => Ok(WalnutsProbeOutcome::Divergent),
    }
}

/// Execute one leapfrog step with optional WALNUTS within-orbit dyadic micro-stepping and
/// exact time-reversibility check (detailed balance).
///
/// Writes the resulting `(theta_new, p_new, grad_new)` into `ws.{theta_new, p_new, grad_new}`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn walnuts_leapfrog_step<E: GradEvaluator>(
    eval: &mut E,
    inv_mass: &[f64],
    h: f64,
    config: &NutsConfig,
    ws: &mut NutsWorkspace,
) -> Result<WalnutsStepOutcome, OracleError> {
    // Fast path: WALNUTS disabled or k_max == 0 -> single standard leapfrog step.
    if !config.enable_walnuts_microstep || config.walnuts_max_halvings == 0 {
        return Ok(
            match leapfrog_step_in_place(
                eval,
                &ws.start_theta,
                &ws.start_p,
                &ws.start_grad,
                inv_mass,
                h,
                &mut ws.p_half,
                &mut ws.theta_new,
                &mut ws.grad_new,
                &mut ws.p_new,
            )? {
                Some(lp1) => WalnutsStepOutcome::Accepted {
                    lp: lp1,
                    halvings: 0,
                    macro_alpha: None,
                },
                None => WalnutsStepOutcome::Divergent,
            },
        );
    }

    let delta_h_tol = config.walnuts_delta_h;
    let k_max = config.walnuts_max_halvings.min(10);
    let h_start = -ws.start_lp + kinetic_energy(&ws.start_p, inv_mass);

    // k = 0: try 1 standard leapfrog step first (zero extra oracle calls on well-behaved regions).
    let mut k0_alpha = 0.0_f64;
    if let Some(lp1) = leapfrog_step_in_place(
        eval,
        &ws.start_theta,
        &ws.start_p,
        &ws.start_grad,
        inv_mass,
        h,
        &mut ws.p_half,
        &mut ws.theta_new,
        &mut ws.grad_new,
        &mut ws.p_new,
    )? {
        let h1 = -lp1 + kinetic_energy(&ws.p_new, inv_mass);
        let err0 = (h1 - h_start).abs();
        if err0.is_finite() {
            k0_alpha = (-err0).exp().min(1.0);
            if err0 <= delta_h_tol {
                return Ok(WalnutsStepOutcome::Accepted {
                    lp: lp1,
                    halvings: 0,
                    macro_alpha: None,
                });
            }
        }
    }

    // k = 1..=k_max: dyadic micro-stepping with 2^k steps of size h / 2^k.
    for k in 1..=k_max {
        let n_steps = 1_usize << k;
        let dt = h / (n_steps as f64);

        ws.walnuts_q.copy_from_slice(&ws.start_theta);
        ws.walnuts_p.copy_from_slice(&ws.start_p);
        ws.walnuts_g.copy_from_slice(&ws.start_grad);

        let mut lp_cur = ws.start_lp;
        let mut h_end = h_start;
        let mut all_finite = true;

        for _ in 0..n_steps {
            if let Some(lp_j) = leapfrog_step_in_place(
                eval,
                &ws.walnuts_q,
                &ws.walnuts_p,
                &ws.walnuts_g,
                inv_mass,
                dt,
                &mut ws.p_half,
                &mut ws.walnuts_q_next,
                &mut ws.walnuts_g_next,
                &mut ws.walnuts_p_next,
            )? {
                let h_j = -lp_j + kinetic_energy(&ws.walnuts_p_next, inv_mass);
                if !h_j.is_finite() {
                    all_finite = false;
                    break;
                }
                h_end = h_j;
                lp_cur = lp_j;
                core::mem::swap(&mut ws.walnuts_q, &mut ws.walnuts_q_next);
                core::mem::swap(&mut ws.walnuts_p, &mut ws.walnuts_p_next);
                core::mem::swap(&mut ws.walnuts_g, &mut ws.walnuts_g_next);
            } else {
                all_finite = false;
                break;
            }
        }

        // Consistent endpoint energy-error criterion across k = 0 and k >= 1.
        // Whenever level k >= 1 is selected (either err_k <= delta_h_tol, or k == k_max fallback),
        // exact time-reversibility requires that from (q_end, -p_end), integrating forward by +h
        // at ALL coarser levels j = 0, 1, ..., k - 1 (testing j = 0 first!) MUST violate
        // delta_h_tol. If ANY j < k would be accepted in reverse, reject for exact symmetry
        // so that k_rev(q_end, -p_end) == k_fwd(q_start, p_start) identically.
        let err_k = (h_end - h_start).abs();
        if all_finite && (err_k <= delta_h_tol || k == k_max) {
            // Save accepted forward endpoint into ws.{theta_new, p_new, grad_new}.
            ws.theta_new.copy_from_slice(&ws.walnuts_q);
            ws.p_new.copy_from_slice(&ws.walnuts_p);
            ws.grad_new.copy_from_slice(&ws.walnuts_g);
            let lp_end = lp_cur;

            for j in 0..k {
                let n_coarse = 1_usize << j;
                let dt_bwd = h / (n_coarse as f64);
                ws.walnuts_q.copy_from_slice(&ws.theta_new);
                for (dst, &src) in ws.walnuts_p.iter_mut().zip(ws.p_new.iter()) {
                    *dst = -src;
                }
                ws.walnuts_g.copy_from_slice(&ws.grad_new);

                let mut bwd_h_end = h_end;
                let mut bwd_all_finite = true;
                for _ in 0..n_coarse {
                    if let Some(lp_j) = leapfrog_step_in_place(
                        eval,
                        &ws.walnuts_q,
                        &ws.walnuts_p,
                        &ws.walnuts_g,
                        inv_mass,
                        dt_bwd,
                        &mut ws.p_half,
                        &mut ws.walnuts_q_next,
                        &mut ws.walnuts_g_next,
                        &mut ws.walnuts_p_next,
                    )? {
                        let h_j = -lp_j + kinetic_energy(&ws.walnuts_p_next, inv_mass);
                        if !h_j.is_finite() {
                            bwd_all_finite = false;
                            break;
                        }
                        bwd_h_end = h_j;
                        core::mem::swap(&mut ws.walnuts_q, &mut ws.walnuts_q_next);
                        core::mem::swap(&mut ws.walnuts_p, &mut ws.walnuts_p_next);
                        core::mem::swap(&mut ws.walnuts_g, &mut ws.walnuts_g_next);
                    } else {
                        bwd_all_finite = false;
                        break;
                    }
                }

                let bwd_err = (bwd_h_end - h_end).abs();
                if bwd_all_finite && bwd_err <= delta_h_tol {
                    // Coarser backward check j < k would have stopped earlier -> reject for exact symmetry.
                    return Ok(WalnutsStepOutcome::ReversibilityRejected);
                }
            }

            return Ok(WalnutsStepOutcome::Accepted {
                lp: lp_end,
                halvings: k,
                macro_alpha: Some(k0_alpha),
            });
        }
    }

    Ok(WalnutsStepOutcome::Divergent)
}

/// Recursively build a multinomial NUTS subtree into `ws.cur_sub` starting from `ws.start_*`.
///
/// Uses `ws.first_stack[0..depth]` for intermediate subtrees with zero heap allocations.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_tree<E: GradEvaluator>(
    eval: &mut E,
    inv_mass: &[f64],
    dir: f64,
    depth: usize,
    eps: f64,
    h0: f64,
    config: &NutsConfig,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(), OracleError> {
    if depth == 0 {
        match walnuts_leapfrog_step(eval, inv_mass, dir * eps, config, ws)? {
            WalnutsStepOutcome::Accepted {
                lp: lp1,
                macro_alpha,
                ..
            } => {
                let h1 = -lp1 + kinetic_energy(&ws.p_new, inv_mass);
                let delta_h = h1 - h0;
                let divergent = !delta_h.is_finite() || delta_h > config.max_delta_h;
                let log_w = if divergent {
                    f64::NEG_INFINITY
                } else {
                    -delta_h
                };
                let alpha = if divergent {
                    0.0
                } else if let Some(ma) = macro_alpha {
                    ma
                } else {
                    (-delta_h).exp().min(1.0)
                };
                let sub = &mut ws.cur_sub;
                sub.theta_minus.copy_from_slice(&ws.theta_new);
                sub.p_minus.copy_from_slice(&ws.p_new);
                sub.grad_minus.copy_from_slice(&ws.grad_new);
                sub.lp_minus = lp1;
                sub.theta_plus.copy_from_slice(&ws.theta_new);
                sub.p_plus.copy_from_slice(&ws.p_new);
                sub.grad_plus.copy_from_slice(&ws.grad_new);
                sub.lp_plus = lp1;
                sub.theta_prop.copy_from_slice(&ws.theta_new);
                sub.grad_prop.copy_from_slice(&ws.grad_new);
                sub.lp_prop = lp1;
                sub.energy_prop = h1;
                sub.log_sum_weight = log_w;
                sub.valid = !divergent;
                sub.divergent = divergent;
                sub.sum_alpha = alpha;
                sub.n_alpha = 1;
            }
            WalnutsStepOutcome::ReversibilityRejected => {
                let sub = &mut ws.cur_sub;
                sub.theta_minus.copy_from_slice(&ws.start_theta);
                sub.p_minus.copy_from_slice(&ws.start_p);
                sub.grad_minus.copy_from_slice(&ws.start_grad);
                sub.lp_minus = ws.start_lp;
                sub.theta_plus.copy_from_slice(&ws.start_theta);
                sub.p_plus.copy_from_slice(&ws.start_p);
                sub.grad_plus.copy_from_slice(&ws.start_grad);
                sub.lp_plus = ws.start_lp;
                sub.theta_prop.copy_from_slice(&ws.start_theta);
                sub.grad_prop.copy_from_slice(&ws.start_grad);
                sub.lp_prop = f64::NEG_INFINITY;
                sub.energy_prop = f64::INFINITY;
                sub.log_sum_weight = f64::NEG_INFINITY;
                sub.valid = false;
                sub.divergent = false;
                sub.sum_alpha = 0.0;
                sub.n_alpha = 1;
            }
            WalnutsStepOutcome::Divergent => {
                let sub = &mut ws.cur_sub;
                sub.theta_minus.copy_from_slice(&ws.start_theta);
                sub.p_minus.copy_from_slice(&ws.start_p);
                sub.grad_minus.copy_from_slice(&ws.start_grad);
                sub.lp_minus = ws.start_lp;
                sub.theta_plus.copy_from_slice(&ws.start_theta);
                sub.p_plus.copy_from_slice(&ws.start_p);
                sub.grad_plus.copy_from_slice(&ws.start_grad);
                sub.lp_plus = ws.start_lp;
                sub.theta_prop.copy_from_slice(&ws.start_theta);
                sub.grad_prop.copy_from_slice(&ws.start_grad);
                sub.lp_prop = f64::NEG_INFINITY;
                sub.energy_prop = f64::INFINITY;
                sub.log_sum_weight = f64::NEG_INFINITY;
                sub.valid = false;
                sub.divergent = true;
                sub.sum_alpha = 0.0;
                sub.n_alpha = 1;
            }
        }
        return Ok(());
    }

    build_tree(eval, inv_mass, dir, depth - 1, eps, h0, config, rng, ws)?;
    if !ws.cur_sub.valid {
        return Ok(());
    }

    // Save `first` subtree into `first_stack[depth - 1]` via O(1) pointer swap.
    core::mem::swap(&mut ws.cur_sub, &mut ws.first_stack[depth - 1]);
    {
        let first = &ws.first_stack[depth - 1];
        if dir < 0.0 {
            ws.start_theta.copy_from_slice(&first.theta_minus);
            ws.start_p.copy_from_slice(&first.p_minus);
            ws.start_grad.copy_from_slice(&first.grad_minus);
            ws.start_lp = first.lp_minus;
        } else {
            ws.start_theta.copy_from_slice(&first.theta_plus);
            ws.start_p.copy_from_slice(&first.p_plus);
            ws.start_grad.copy_from_slice(&first.grad_plus);
            ws.start_lp = first.lp_plus;
        }
    }

    build_tree(eval, inv_mass, dir, depth - 1, eps, h0, config, rng, ws)?;

    let first = &mut ws.first_stack[depth - 1];
    let second = &mut ws.cur_sub;

    let combined_log_w = log_add_exp(first.log_sum_weight, second.log_sum_weight);
    let choose_second = if second.valid && combined_log_w.is_finite() {
        let p_second = (second.log_sum_weight - combined_log_w).exp();
        rng.uniform_f64() < p_second
    } else {
        false
    };

    if !choose_second {
        core::mem::swap(&mut second.theta_prop, &mut first.theta_prop);
        core::mem::swap(&mut second.grad_prop, &mut first.grad_prop);
        second.lp_prop = first.lp_prop;
        second.energy_prop = first.energy_prop;
    }

    if dir < 0.0 {
        core::mem::swap(&mut second.theta_plus, &mut first.theta_plus);
        core::mem::swap(&mut second.p_plus, &mut first.p_plus);
        core::mem::swap(&mut second.grad_plus, &mut first.grad_plus);
        second.lp_plus = first.lp_plus;
    } else {
        core::mem::swap(&mut second.theta_minus, &mut first.theta_minus);
        core::mem::swap(&mut second.p_minus, &mut first.p_minus);
        core::mem::swap(&mut second.grad_minus, &mut first.grad_minus);
        second.lp_minus = first.lp_minus;
    }

    if second.valid {
        second.valid = no_u_turn(
            &second.theta_minus,
            &second.theta_plus,
            &second.p_minus,
            &second.p_plus,
            inv_mass,
        );
    }
    second.log_sum_weight = combined_log_w;
    second.divergent = first.divergent || second.divergent;
    second.sum_alpha += first.sum_alpha;
    second.n_alpha += first.n_alpha;

    Ok(())
}

/// Execute a single multinomial NUTS transition from `(theta, lp, grad)` using reusable `ws`.
/// Returns `(accept_stat, divergent, new_energy)`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn nuts_transition<E: GradEvaluator>(
    eval: &mut E,
    theta: &mut Vec<f64>,
    lp: &mut f64,
    grad: &mut Vec<f64>,
    inv_mass: &[f64],
    eps: f64,
    config: &NutsConfig,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(f64, bool, f64), OracleError> {
    for (p_slot, &sqrt_m) in ws.p0.iter_mut().zip(ws.sqrt_mass.iter()) {
        *p_slot = rng.normal_f64() * sqrt_m;
    }
    let h0 = -(*lp) + kinetic_energy(&ws.p0, inv_mass);

    ws.theta_minus.copy_from_slice(theta);
    ws.p_minus.copy_from_slice(&ws.p0);
    ws.grad_minus.copy_from_slice(grad);
    ws.lp_minus = *lp;
    ws.theta_plus.copy_from_slice(theta);
    ws.p_plus.copy_from_slice(&ws.p0);
    ws.grad_plus.copy_from_slice(grad);
    ws.lp_plus = *lp;

    let mut log_sum_w = 0.0_f64; // log(exp(H0 - H0)) = 0.0
    let mut current_energy = h0;
    let mut sum_alpha = 0.0_f64;
    let mut n_alpha = 0_usize;
    let mut any_divergent = false;

    for depth in 0..config.max_tree_depth {
        let dir = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
        if dir < 0.0 {
            ws.start_theta.copy_from_slice(&ws.theta_minus);
            ws.start_p.copy_from_slice(&ws.p_minus);
            ws.start_grad.copy_from_slice(&ws.grad_minus);
            ws.start_lp = ws.lp_minus;
        } else {
            ws.start_theta.copy_from_slice(&ws.theta_plus);
            ws.start_p.copy_from_slice(&ws.p_plus);
            ws.start_grad.copy_from_slice(&ws.grad_plus);
            ws.start_lp = ws.lp_plus;
        }

        build_tree(eval, inv_mass, dir, depth, eps, h0, config, rng, ws)?;

        sum_alpha += ws.cur_sub.sum_alpha;
        n_alpha += ws.cur_sub.n_alpha;
        if ws.cur_sub.divergent {
            any_divergent = true;
        }

        if ws.cur_sub.valid {
            // Biased progressive multinomial selection (Betancourt 2017):
            // accept proposal from new subtree with probability min(1, w_sub / w_main).
            let accept_prob = (ws.cur_sub.log_sum_weight - log_sum_w).exp().min(1.0);
            if rng.uniform_f64() < accept_prob {
                core::mem::swap(theta, &mut ws.cur_sub.theta_prop);
                *lp = ws.cur_sub.lp_prop;
                core::mem::swap(grad, &mut ws.cur_sub.grad_prop);
                current_energy = ws.cur_sub.energy_prop;
            }
        }

        if dir < 0.0 {
            core::mem::swap(&mut ws.theta_minus, &mut ws.cur_sub.theta_minus);
            core::mem::swap(&mut ws.p_minus, &mut ws.cur_sub.p_minus);
            core::mem::swap(&mut ws.grad_minus, &mut ws.cur_sub.grad_minus);
            ws.lp_minus = ws.cur_sub.lp_minus;
        } else {
            core::mem::swap(&mut ws.theta_plus, &mut ws.cur_sub.theta_plus);
            core::mem::swap(&mut ws.p_plus, &mut ws.cur_sub.p_plus);
            core::mem::swap(&mut ws.grad_plus, &mut ws.cur_sub.grad_plus);
            ws.lp_plus = ws.cur_sub.lp_plus;
        }

        log_sum_w = log_add_exp(log_sum_w, ws.cur_sub.log_sum_weight);

        if !ws.cur_sub.valid
            || !no_u_turn(
                &ws.theta_minus,
                &ws.theta_plus,
                &ws.p_minus,
                &ws.p_plus,
                inv_mass,
            )
        {
            break;
        }
    }

    let accept_stat = if n_alpha > 0 {
        sum_alpha / (n_alpha as f64)
    } else {
        0.0
    };
    Ok((accept_stat, any_divergent, current_energy))
}

/// Find a finite starting point for a chain using `PhaseDomain::Pilot`.
fn initialize_chain<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    rng: &mut Substream,
) -> Result<(Vec<f64>, f64, Vec<f64>), OracleError> {
    let mut theta = vec![0.0; dim];
    let mut grad = vec![0.0; dim];
    for attempt in 0..32 {
        let scale = if attempt == 0 { 0.5 } else { 0.25 };
        for x in &mut theta {
            *x = rng.normal_f64() * scale;
        }
        match eval.log_density_grad(&theta, &mut grad) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() && grad.iter().all(|g| g.is_finite()) => {
                return Ok((theta, lp, grad));
            }
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    Err(OracleError::DomainError {
        message: "failed to find finite initial point for NUTS chain".to_owned(),
    })
}

/// Execute a single NUTS chain using `PhaseDomain::Pilot` for warmup and
/// `PhaseDomain::Production` for post-warmup draws.
///
/// Requires a sealed [`NutsExecutionToken`] minted by `PreparedRun` / `PreparedParallelRun`
/// so callers cannot bypass `prepare` validation or forge self-declared measure/capability flags.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig` (e.g. `max_tree_depth == 0`), fatal evaluator
/// failure, or if no finite starting state is found.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nuts_chain<E: GradEvaluator>(
    _token: NutsExecutionToken,
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_core(eval, dim, chain_id, n_warmup, n_draws, seed, config, &[])
}

/// Crate-internal NUTS chain execution used by both [`run_nuts_chain`] and Cascade's
/// `FlattenedNuts` route (which validates its own `PreparedRun` and supports ordered
/// initial-point candidates such as `[overdispersed_z0, chart_center]`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_core<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_with_hook(
        eval,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        config,
        init_candidates,
        |_step, _eval, _theta, _lp, _grad, _rng| Ok(()),
    )
}

/// Crate-internal NUTS chain execution with an optional per-production-draw Markov hook
/// (used by Cascade's `FlattenedNuts` to interleave exact involutive mode-teleportation
/// MH moves when `K >= 2` charts were discovered).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_with_hook<E, F>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    post_draw_hook: F,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    F: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
{
    run_nuts_chain_with_progress_and_hook(
        eval,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        config,
        init_candidates,
        post_draw_hook,
        |_is_draw, _divergent| {},
    )
}

/// Crate-internal NUTS chain execution with both a per-production-draw Markov hook and a
/// per-step progress callback `on_step(is_draw, divergent)` invoked after every warmup and
/// production transition.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_with_progress_and_hook<E, F, P>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    mut post_draw_hook: F,
    mut on_step: P,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    F: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
    P: FnMut(bool, bool),
{
    if config.max_tree_depth == 0 {
        return Err(OracleError::DomainError {
            message: "NutsConfig::max_tree_depth must be >= 1".to_owned(),
        });
    }
    if !config.target_accept.is_finite()
        || config.target_accept <= 0.0
        || config.target_accept >= 1.0
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::target_accept must lie in (0, 1), got {}",
                config.target_accept
            ),
        });
    }
    if !config.max_delta_h.is_finite() || config.max_delta_h <= 0.0 {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::max_delta_h must be finite and > 0, got {}",
                config.max_delta_h
            ),
        });
    }
    if config.enable_walnuts_microstep
        && (!config.walnuts_delta_h.is_finite() || config.walnuts_delta_h <= 0.0)
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::walnuts_delta_h must be finite and > 0, got {}",
                config.walnuts_delta_h
            ),
        });
    }
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    let mut found_init: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    for &q0 in init_candidates {
        let mut g0 = vec![0.0; dim];
        match eval.log_density_grad(q0, &mut g0) {
            Ok(EvalOutcome::Finite(lp0)) if lp0.is_finite() && g0.iter().all(|g| g.is_finite()) => {
                found_init = Some((q0.to_vec(), lp0, g0));
                break;
            }
            Ok(_) | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    let (mut theta, mut lp, mut grad) = match found_init {
        Some(init) => init,
        None => initialize_chain(eval, dim, &mut init_rng)?,
    };

    let mut inv_mass = vec![1.0; dim];
    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let initial_eps = match config.initial_step_size {
        Some(eps) => eps,
        None => {
            find_reasonable_step_size(eval, &theta, lp, &grad, &inv_mass, &mut init_rng, &mut ws)?
        }
    };

    let mut da = DualAveraging::new(initial_eps, config.target_accept);
    let mut eps = initial_eps;

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    // Disable WALNUTS micro-stepping during warmup so step-size & metric adaptation run
    // standard fast k = 0 leapfrog with zero micro-stepping overhead; during production
    // sampling, activate WALNUTS when `n_warmup == 0` (explicit fixed-step mode) or when
    // late warmup still observed divergences.
    let warmup_config = NutsConfig {
        enable_walnuts_microstep: false,
        ..config.clone()
    };
    let mut late_warmup_divergences = 0_u64;
    let late_warmup_start = n_warmup / 2;

    match config.metric_adaptation {
        MetricAdaptation::WelfordPosition => {
            // Exact legacy schedule: fast initial (15%), slow mass-matrix (70%), fast terminal (15%).
            let mass_start = (n_warmup * 15) / 100;
            let mass_end = (n_warmup * 85) / 100;
            let use_mass_adapt =
                config.adapt_mass_matrix && n_warmup >= 40 && mass_end > mass_start + 5;
            let mut welford = WelfordDiag::new(dim);

            for step in 0..n_warmup {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &inv_mass,
                    eps,
                    &warmup_config,
                    &mut step_rng,
                    &mut ws,
                )?;
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                if use_mass_adapt && step >= mass_start && step < mass_end {
                    welford.push(&theta);
                }

                eps = da.update(accept_stat);

                if use_mass_adapt && step + 1 == mass_end {
                    welford.write_regularized_variance(&mut inv_mass);
                    ws.update_inv_mass(&inv_mass);
                    let refreshed_eps = find_reasonable_step_size(
                        eval,
                        &theta,
                        lp,
                        &grad,
                        &inv_mass,
                        &mut step_rng,
                        &mut ws,
                    )?;
                    da.reset(refreshed_eps);
                    eps = refreshed_eps;
                }
                on_step(false, divergent);
            }
        }
        MetricAdaptation::FisherGeometricMean => {
            // Expanding slow adaptation windows (25-50-100-200 draws, refreshing every <= 100 draws),
            // discarding initial fast transient and ending with a terminal step-size-only freeze window.
            let (slow_start, slow_end, schedule) =
                build_warmup_schedule(n_warmup, config.adapt_mass_matrix);
            let mut adapter = PairedMetricAdapter::new(dim);

            for (step, &action) in schedule.iter().enumerate().take(n_warmup) {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &inv_mass,
                    eps,
                    &warmup_config,
                    &mut step_rng,
                    &mut ws,
                )?;

                if step >= slow_start && step < slow_end {
                    adapter.push(&theta, &grad, divergent);
                }
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                eps = da.update(accept_stat);

                match action {
                    SlowWindowAction::None => {}
                    SlowWindowAction::RefreshKeep => {
                        adapter.write_fisher_inv_mass(&mut inv_mass);
                        ws.update_inv_mass(&inv_mass);
                        let refreshed_eps = find_reasonable_step_size(
                            eval,
                            &theta,
                            lp,
                            &grad,
                            &inv_mass,
                            &mut step_rng,
                            &mut ws,
                        )?;
                        da.reset(refreshed_eps);
                        eps = refreshed_eps;
                    }
                    SlowWindowAction::InstallAndReset => {
                        adapter.write_fisher_inv_mass(&mut inv_mass);
                        ws.update_inv_mass(&inv_mass);
                        adapter.reset();
                        let refreshed_eps = find_reasonable_step_size(
                            eval,
                            &theta,
                            lp,
                            &grad,
                            &inv_mass,
                            &mut step_rng,
                            &mut ws,
                        )?;
                        da.reset(refreshed_eps);
                        eps = refreshed_eps;
                    }
                }
                on_step(false, divergent);
            }
        }
    }

    let final_eps = if n_warmup > 0 {
        da.final_step_size()
    } else {
        initial_eps
    };

    let prod_config =
        if config.enable_walnuts_microstep && n_warmup > 0 && late_warmup_divergences == 0 {
            NutsConfig {
                enable_walnuts_microstep: false,
                ..config.clone()
            }
        } else {
            config.clone()
        };

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;

    for step in 0..n_draws {
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut theta,
            &mut lp,
            &mut grad,
            &inv_mass,
            final_eps,
            &prod_config,
            &mut step_rng,
            &mut ws,
        )?;
        if divergent {
            n_divergent += 1;
        }
        let mut hook_rng = Substream::from_phase_key(
            prod_key,
            chain_id,
            (n_draws as u64).saturating_add(step as u64),
        );
        post_draw_hook(step, eval, &mut theta, &mut lp, &mut grad, &mut hook_rng)?;
        draws.extend_from_slice(&theta);
        energies.push(energy);
        on_step(true, divergent);
    }

    Ok(NutsChainOutput {
        draws,
        energies,
        n_divergent,
        final_step_size: final_eps,
        inv_mass_diag: inv_mass,
    })
}

/// Compute Energy Bayesian Fraction of Missing Information (E-BFMI) for one chain's energies.
#[allow(clippy::cast_precision_loss)]
fn compute_e_bfmi(energies: &[f64]) -> f64 {
    let n = energies.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = energies.iter().sum::<f64>() / (n as f64);
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return f64::NAN;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            d * d
        })
        .sum();
    numer / denom
}

/// Assemble per-chain [`NutsChainOutput`]s into a canonical [`InferenceResult`]
/// with column-major `[n_draws, n_chains, n_params]` storage and Layer 1 diagnostics.
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if chain dimensions are inconsistent.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn assemble_nuts_result(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    chains: &[NutsChainOutput],
) -> Result<InferenceResult, OracleError> {
    let n_chains = chains.len();
    let n_draws = plan.n_draws;
    let n_params = desc.dim;

    // Validate chain draw buffers before cache-friendly packing.
    for (c, ch) in chains.iter().enumerate() {
        if ch.draws.len() != n_draws * n_params {
            return Err(OracleError::BackendFailure {
                message: format!(
                    "chain {c} draw buffer mismatch: expected {}, got {}",
                    n_draws * n_params,
                    ch.draws.len()
                ),
            });
        }
    }

    // Pack into canonical column-major [n_draws, n_chains, n_params] with sequential writes:
    // idx = draw + chain * n_draws + param * n_draws * n_chains
    let total = n_draws * n_chains * n_params;
    let mut col_major = vec![0.0; total];
    for p in 0..n_params {
        let param_base = p * n_draws * n_chains;
        for (c, ch) in chains.iter().enumerate() {
            let dst_slice =
                &mut col_major[param_base + c * n_draws..param_base + (c + 1) * n_draws];
            for (d, dst_slot) in dst_slice.iter_mut().enumerate() {
                *dst_slot = ch.draws[d * n_params + p];
            }
        }
    }

    // Compute per-parameter rank-split-Rhat, bulk/tail ESS, and MCSE (parallelized across params).
    let compute_param_diag = |p: usize| {
        let param_base = p * n_draws * n_chains;
        let chain_slices: Vec<&[f64]> = (0..n_chains)
            .map(|c| {
                let start = param_base + c * n_draws;
                &col_major[start..start + n_draws]
            })
            .collect();

        let rhat = rank_split_rhat(&chain_slices);
        let ess = bulk_tail_ess(&chain_slices);

        // Compute pooled sample standard deviation for MCSE = sd / sqrt(ess_bulk).
        let param_all = &col_major[param_base..param_base + n_draws * n_chains];
        let total_n = param_all.len() as f64;
        let mean = param_all.iter().sum::<f64>() / total_n;
        let var = if param_all.len() > 1 {
            param_all
                .iter()
                .map(|&x| (x - mean) * (x - mean))
                .sum::<f64>()
                / (total_n - 1.0)
        } else {
            0.0
        };
        let param_mcse = if ess.ess_bulk > 0.0 && ess.ess_bulk.is_finite() {
            var.sqrt() / ess.ess_bulk.sqrt()
        } else {
            f64::NAN
        };

        (
            rhat.value,
            rhat.status,
            ess.ess_bulk,
            ess.ess_tail,
            param_mcse,
        )
    };

    #[cfg(feature = "parallel")]
    let param_diags: Vec<_> = (0..n_params)
        .into_par_iter()
        .map(compute_param_diag)
        .collect();
    #[cfg(not(feature = "parallel"))]
    let param_diags: Vec<_> = (0..n_params).map(compute_param_diag).collect();

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for (rhat_val, status, bulk, tail, param_mcse) in param_diags {
        split_rank_rhat.push(rhat_val);
        rhat_status.push(status);
        ess_bulk.push(bulk);
        ess_tail.push(tail);
        mcse.push(param_mcse);
    }

    let e_bfmi: Vec<f64> = chains.iter().map(|c| compute_e_bfmi(&c.energies)).collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();

    let archive = ChainDrawsArchive::new(
        n_draws,
        n_chains,
        n_params,
        desc.param_names.clone(),
        Arc::from(col_major),
        None,
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let diagnostics = ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi,
        n_divergent,
    };

    let notes = vec![
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!(
            "final_step_sizes={:?}",
            chains.iter().map(|c| c.final_step_size).collect::<Vec<_>>()
        ),
    ];
    let provenance = make_provenance(&plan.method_name, desc, device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Run multinomial NUTS locally on the caller thread with default [`NutsConfig`].
///
/// Uses concrete lifetime bound `O::Evaluator<'o>: GradEvaluator` (zero HRTB `E0521`),
/// so non-`'static` borrowed-slice local oracles compile cleanly.
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
pub fn run_nuts_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    run_nuts_local_with_config(run, &NutsConfig::default())
}

/// Run multinomial NUTS locally on the caller thread with explicit [`NutsConfig`].
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_local_with_config<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS locally over a typed [`PreparedRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if configuration is invalid or evaluator execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_local<'o, O>(
    run: PreparedRun<'o, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let nuts_plan = run.method();
    let plan = nuts_plan.to_inference_plan();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (when the `parallel` feature is enabled,
/// falling back to deterministic single-threaded execution when disabled) over a validated
/// [`PreparedParallelRun<'_, O, InferencePlan>`].
///
/// Produces **bit-identical** draws and diagnostics compared to [`run_nuts_local_with_config`]
/// regardless of thread count, because each chain uses its own `Philox-4x32-10` substream
/// keyed by `(seed, phase, chain_id, step)` and results are assembled in deterministic
/// chain-index order.
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (with deterministic single-threaded
/// fallback when `parallel` is disabled) over a typed [`PreparedParallelRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_parallel<O>(
    run: PreparedParallelRun<'_, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method().to_inference_plan();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}

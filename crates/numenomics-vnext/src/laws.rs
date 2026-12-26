//! Zero-magic-number control laws (design doc §4).
//!
//! Every runtime parameter of the vNext engines belongs to exactly one class:
//!
//! | Class | Meaning | Examples |
//! | :---: | :--- | :--- |
//! | `P` | user **price** | `epsilon`, `alpha`, `budget_evals`, `memory_bytes` ([`UserContract`]) |
//! | `M` | **measured** fact | batched gradient time `c(B)`, memory `m(B)` ([`HardwareProfile`]), structural cost counts, `chi^2_i` |
//! | `T` | **theorem** boundary | GPD `k = 1/2`, Marchenko–Pastur warmup optimum, HMC `0.651` acceptance |
//! | `A` | **adaptive start** | first guesses immediately overwritten by measurements |
//!
//! The functions here are pure and deterministic; engines call them with measured inputs.

use serde::{Deserialize, Serialize};

use crate::num::normalize_log_weights;
use numenomics_core::special::normal_quantile;

/// Claim tier requested by the caller (design doc §2.7 evidence contract).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RequestedTier {
    /// `T0`: unbiased estimators (evidence `Z`, coupled expectations) with error bars.
    T0,
    /// `T1`: certified bounds (all-events TV certificate, verified `[Z_lo, Z_hi]`).
    T1,
    /// `T2`: consistent posterior draws passing estimand-driven convergence diagnostics.
    #[default]
    T2,
}

/// Domain a `T1` request may be certified on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CertifiedScope {
    /// Claims about the full posterior: the certified core runs only on a box whose exterior
    /// mass has a verified ceiling `u_ext` (otherwise the `T1` claims stay unresolved).
    #[default]
    FullSpace,
    /// Explicit opt-in to claims about `p(. | theta in Omega)` on the dispatcher's Laplace
    /// box `Omega` (exterior mass neither bounded nor included).
    BoxConditional,
}

/// User prices: the only free inputs of the control laws (class `P`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UserContract {
    /// Target standardized error `epsilon` (estimand error in posterior-sd units).
    /// Default `0.1`: MCSE at most a tenth of a posterior sd, i.e. `n_req = 100`.
    pub epsilon: f64,
    /// Error probability `alpha` of every reported interval / test. Default `0.05`.
    pub alpha: f64,
    /// Evaluation budget `B` (target value + gradient evaluations). Default `5e6`.
    pub budget_evals: usize,
    /// Memory price `M_mem` in bytes (dense blocks, tables, particle clouds).
    /// Default `256 MiB` (matches `numenomics_ir::PlannerConfig::default`).
    pub memory_bytes: usize,
    /// Requested evidence tier.
    pub target_tier: RequestedTier,
    /// Domain of `T1` certified claims (default: full space).
    #[serde(default)]
    pub certified_scope: CertifiedScope,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
}

impl Default for UserContract {
    fn default() -> Self {
        Self {
            epsilon: 0.1,
            alpha: 0.05,
            budget_evals: 5_000_000,
            memory_bytes: 256 << 20,
            target_tier: RequestedTier::T2,
            certified_scope: CertifiedScope::FullSpace,
            seed: 0x5EED_0001,
        }
    }
}

impl UserContract {
    /// Required effective sample size `n_req = (sigma / epsilon)^2 = 1 / epsilon^2`.
    pub fn n_req(&self) -> usize {
        (1.0 / (self.epsilon * self.epsilon)).ceil().max(1.0) as usize
    }

    /// Variance budget `v* = alpha epsilon^2` of `ln Z` (tempering law).
    pub fn var_budget(&self) -> f64 {
        self.alpha * self.epsilon * self.epsilon
    }

    /// Two-sided normal critical value `z_alpha = Phi^{-1}(1 - alpha / 2)`.
    pub fn z_alpha(&self) -> f64 {
        normal_quantile(1.0 - self.alpha / 2.0)
    }

    /// Bahadur–Kiefer asymptotic variance factor of the sample `p`-quantile of a
    /// standardized Gaussian, evaluated at the tail level `p = alpha`:
    /// `c_q(alpha) = alpha (1 - alpha) / phi(Phi^{-1}(alpha))^2` (`~ 4.4655` at `alpha = 0.05`).
    /// A sample tail quantile from `n` exact draws has standard error `sqrt(c_q / n)`
    /// posterior-sd units, which is `sqrt(c_q)` times the error of a mean.
    pub fn tail_quantile_variance(&self) -> f64 {
        let a = self.alpha;
        let q = normal_quantile(a);
        let phi = (-0.5 * q * q).exp() / (2.0 * core::f64::consts::PI).sqrt();
        a * (1.0 - a) / (phi * phi).max(f64::MIN_POSITIVE)
    }

    /// Exact-draw count for **tail-quantile** estimands in dimension `dim` (the `T1`
    /// certified core's rejection sampler, whose draws are exact, so ESS = n).
    ///
    /// Simultaneous coverage of the `2 d` tail quantiles (`alpha / 2` and `1 - alpha / 2` of
    /// every coordinate) at tolerance `2 epsilon` posterior sd, Bonferroni at level `alpha`:
    /// `n = ceil(z_{alpha / (4 d)}^2 c_q(alpha) / (2 epsilon)^2)`, floored by the per-mean
    /// requirement [`Self::n_req`] and the single-quantile requirement
    /// `ceil(c_q(alpha) / epsilon^2)`. At `epsilon = 0.1, alpha = 0.05, d = 10` this gives
    /// `1020` draws instead of `n_req = 100`.
    pub fn n_req_quantile(&self, dim: usize) -> usize {
        let c_q = self.tail_quantile_variance();
        let tails = 4.0 * dim.max(1) as f64;
        let z = normal_quantile(1.0 - self.alpha / tails);
        let two_eps = 2.0 * self.epsilon;
        let simultaneous = (z * z * c_q / (two_eps * two_eps)).ceil();
        let single = (c_q / (self.epsilon * self.epsilon)).ceil();
        let n = simultaneous.max(single);
        if n.is_finite() && n < usize::MAX as f64 {
            (n as usize).max(self.n_req())
        } else {
            self.n_req()
        }
    }

    /// Validate the prices.
    ///
    /// # Errors
    /// Returns [`crate::VNextError::InvalidInput`] for non-positive or out-of-range prices.
    pub fn validate(&self) -> Result<(), crate::VNextError> {
        if !(self.epsilon > 0.0) || !self.epsilon.is_finite() {
            return Err(crate::VNextError::InvalidInput(format!(
                "epsilon must be positive, got {}",
                self.epsilon
            )));
        }
        if !(self.alpha > 0.0 && self.alpha < 1.0) {
            return Err(crate::VNextError::InvalidInput(format!(
                "alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        if self.budget_evals == 0 || self.memory_bytes == 0 {
            return Err(crate::VNextError::InvalidInput(
                "budget and memory prices must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// One measured batch cost point (class `M`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchCost {
    /// Batch width `B` (concurrent gradient lanes).
    pub width: usize,
    /// Wall-clock seconds of one batched gradient evaluation `c(B)` (after data parallelism).
    pub seconds: f64,
    /// Peak memory `m(B)` in bytes.
    pub bytes: usize,
}

/// Measured device/model cost curve `c(B)`, `m(B)`.
///
/// Measurements come from the caller (the native engine times batches; the core never
/// reads a clock, keeping it WASM-clean).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Measured points, any order.
    pub points: Vec<BatchCost>,
}

impl HardwareProfile {
    /// Build from measurements.
    pub fn from_measurements(mut points: Vec<BatchCost>) -> Self {
        points.sort_by_key(|p| p.width);
        Self { points }
    }

    /// Model of a `cores`-way CPU whose single gradient costs `c1` seconds and `bytes_per_lane`
    /// bytes: `c(B) = c1 ceil(B / cores)` for `B` in powers of two up to `max_width`.
    pub fn multicore(c1: f64, cores: usize, max_width: usize, bytes_per_lane: usize) -> Self {
        let cores = cores.max(1);
        let mut pts = Vec::new();
        let mut b = 1usize;
        while b <= max_width.max(1) {
            pts.push(BatchCost {
                width: b,
                seconds: c1 * b.div_ceil(cores) as f64,
                bytes: b * bytes_per_lane,
            });
            b *= 2;
        }
        Self::from_measurements(pts)
    }

    /// Admissible points under the memory price.
    pub fn admissible(&self, memory_bytes: usize) -> impl Iterator<Item = &BatchCost> {
        self.points
            .iter()
            .filter(move |p| p.bytes <= memory_bytes && p.seconds > 0.0 && p.width > 0)
    }

    /// Free parallel width `W = argmax_B B / c(B)`, with its throughput. Ties resolve to the
    /// narrowest width (the knee): on a throughput plateau extra lanes cost proportional
    /// wall-clock time, so they are not free.
    pub fn free_width(&self, memory_bytes: usize) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for p in self.admissible(memory_bytes) {
            let thr = p.width as f64 / p.seconds;
            match best {
                Some((_, t)) if thr <= t * (1.0 + f64::EPSILON * 16.0) => {}
                _ => best = Some((p.width, thr)),
            }
        }
        best
    }

    /// Interpolated `c(B)` (piecewise linear; clamps outside the measured range).
    pub fn cost(&self, b: usize) -> Option<f64> {
        let pts = &self.points;
        let first = pts.first()?;
        if b <= first.width {
            return Some(first.seconds);
        }
        for w in pts.windows(2) {
            if b <= w[1].width {
                let t = (b - w[0].width) as f64 / (w[1].width - w[0].width) as f64;
                return Some(w[0].seconds + t * (w[1].seconds - w[0].seconds));
            }
        }
        pts.last().map(|p| p.seconds)
    }
}

/// Stationary kernel of the Ensemble Engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StationaryKernel {
    /// Branchless (lockstep) ChEES-HMC with jittered trajectory length.
    Chees,
    /// Pooled `BdLr`-NUTS (`numenomics_algo::nuts`).
    PooledNuts,
}

/// Measured per-kernel transition statistics (class `M`, or `A` via [`Self::prior`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelCostModel {
    /// Empirical NUTS leapfrog counts per transition (pilot samples; lockstep pays the max).
    pub nuts_leapfrog_samples: Vec<f64>,
    /// NUTS ESS per transition `e_NUTS`.
    pub nuts_ess_per_transition: f64,
    /// NUTS warmup transitions per chain.
    pub nuts_warmup_transitions: f64,
    /// ChEES gradients per transition `g_ChEES` (fixed per lockstep batch).
    pub chees_grads_per_transition: f64,
    /// ChEES ESS per transition `e_ChEES`.
    pub chees_ess_per_transition: f64,
    /// ChEES warmup transitions per chain.
    pub chees_warmup_transitions: f64,
    /// Rank `r_metric` of the cross-fold metric (diagonal: 0 extra directions).
    pub metric_rank: usize,
}

impl KernelCostModel {
    /// Adaptive start (class `A`) from optimal-scaling theory: HMC/NUTS integration needs
    /// `~ d^{1/4}` leapfrog steps (Beskos et al. 2013); NUTS doubles until a U-turn, so its
    /// tree spans the dyadic sizes around that count; warmup lengths follow the
    /// Marchenko–Pastur law [`optimal_warmup_length`] for a diagonal metric.
    pub fn prior(dim: usize, n_req: usize) -> Self {
        let l = (dim.max(1) as f64).powf(0.25).max(1.0);
        let j = l.log2().ceil().max(1.0) as i32;
        let samples = vec![
            2f64.powi(j - 1) - 1.0,
            2f64.powi(j) - 1.0,
            2f64.powi(j) - 1.0,
            2f64.powi(j + 1) - 1.0,
        ]
        .into_iter()
        .map(|v| v.max(1.0))
        .collect();
        let warm = optimal_warmup_length(dim, n_req) as f64;
        Self {
            nuts_leapfrog_samples: samples,
            nuts_ess_per_transition: 1.0,
            nuts_warmup_transitions: warm,
            chees_grads_per_transition: 2.0 * l,
            chees_ess_per_transition: 0.5,
            chees_warmup_transitions: warm,
            metric_rank: 0,
        }
    }

    /// `E[max_{b <= B} L_b]` from the empirical leapfrog distribution (exact order-statistic
    /// formula for i.i.d. draws from the empirical CDF).
    pub fn nuts_expected_max_leapfrog(&self, b: usize) -> f64 {
        let mut s = self.nuts_leapfrog_samples.clone();
        if s.is_empty() {
            return 1.0;
        }
        s.sort_by(f64::total_cmp);
        let n = s.len() as f64;
        let bf = b.max(1) as i32;
        s.iter()
            .enumerate()
            .map(|(i, &l)| l * (((i + 1) as f64 / n).powi(bf) - (i as f64 / n).powi(bf)))
            .sum()
    }
}

/// Outcome of [`select_width_and_kernel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WidthDecision {
    /// Free parallel width `W = argmax_B B / c(B)`.
    pub free_width: usize,
    /// Selected kernel.
    pub kernel: StationaryKernel,
    /// Batch width at which the selected kernel minimizes predicted wall-clock.
    pub width: usize,
    /// Predicted wall-clock of the best ChEES configuration (`inf` if infeasible).
    pub wall_chees: f64,
    /// Predicted wall-clock of the best NUTS configuration.
    pub wall_nuts: f64,
    /// `true` iff some admissible `B >= 2 (r_metric + 2)` exists (cross-fold ChEES).
    pub chees_feasible: bool,
}

/// Minimum batch for cross-fold ChEES: each of two folds must estimate a rank-`r` metric
/// plus mean and scale (`r + 2` statistics), so `B >= 2 (r + 2)`.
pub const fn min_chees_width(metric_rank: usize) -> usize {
    2 * (metric_rank + 2)
}

/// Free-width kernel selection (replaces `W >= 32`).
///
/// For each admissible `B` and kernel `k`, predicted wall-clock is
/// `S_k(B) + n_req tau_k(B)` with `tau_k(B) = c(B) g_k(B) / (B e_k)` and warmup
/// `S_k(B) = c(B) g_k(B) n_warm,k`; NUTS is charged the lockstep `E[max_b L_b]`, ChEES is
/// only feasible for `B >= 2 (r_metric + 2)`.
///
/// # Errors
/// Returns [`crate::VNextError::InvalidInput`] if no measured width fits the memory price.
pub fn select_width_and_kernel(
    profile: &HardwareProfile,
    contract: &UserContract,
    model: &KernelCostModel,
) -> Result<WidthDecision, crate::VNextError> {
    let (free_width, _) = profile.free_width(contract.memory_bytes).ok_or_else(|| {
        crate::VNextError::InvalidInput("no measured batch width fits the memory price".into())
    })?;
    let n_req = contract.n_req() as f64;
    let min_b = min_chees_width(model.metric_rank);
    let mut best_c = (f64::INFINITY, 0usize);
    let mut best_n = (f64::INFINITY, 0usize);
    for p in profile.admissible(contract.memory_bytes) {
        let b = p.width;
        let c = p.seconds;
        let g_n = model.nuts_expected_max_leapfrog(b);
        let tau_n = c * g_n / (b as f64 * model.nuts_ess_per_transition.max(f64::MIN_POSITIVE));
        let wall_n = c * g_n * model.nuts_warmup_transitions + n_req * tau_n;
        if wall_n < best_n.0 {
            best_n = (wall_n, b);
        }
        if b >= min_b {
            let g_c = model.chees_grads_per_transition;
            let tau_c =
                c * g_c / (b as f64 * model.chees_ess_per_transition.max(f64::MIN_POSITIVE));
            let wall_c = c * g_c * model.chees_warmup_transitions + n_req * tau_c;
            if wall_c < best_c.0 {
                best_c = (wall_c, b);
            }
        }
    }
    let chees_feasible = best_c.0.is_finite();
    let (kernel, width) = if chees_feasible && best_c.0 <= best_n.0 {
        (StationaryKernel::Chees, best_c.1)
    } else {
        (StationaryKernel::PooledNuts, best_n.1)
    };
    Ok(WidthDecision {
        free_width,
        kernel,
        width,
        wall_chees: best_c.0,
        wall_nuts: best_n.0,
        chees_feasible,
    })
}

/// Exact discrete Square-Root Allocation Law for Block Conditional SIR (`F-1`,
/// Lean theorem `SbiCalibration.sqrt_alloc_integer_step`):
///
/// Minimizes `(a + m) * (1 + 2 (1 + chi2) / m)` over integer `m = K - 1 >= 1`, with
/// `a = c_outer_per_block` when the incumbent target log-density is cached (`incumbent_cached`)
/// and `a = c_outer_per_block + 1` when uncached.
/// Delegates to `numenomics_sbi::sqrt_alloc_integer_step` (one definition workspace-wide).
pub fn optimal_sir_k_with_cache(
    chi2: f64,
    c_outer_per_block: f64,
    incumbent_cached: bool,
) -> usize {
    numenomics_sbi::sqrt_alloc_integer_step(chi2, c_outer_per_block, incumbent_cached)
}

/// Square-Root Allocation Law for Block Conditional SIR (cached-incumbent exact discrete optimum).
/// Delegates to `numenomics_sbi::square_root_allocation_k` (one definition workspace-wide).
pub fn optimal_sir_k(chi2: f64, c_outer_per_block: f64) -> usize {
    numenomics_sbi::square_root_allocation_k(chi2, c_outer_per_block)
}

/// Pseudo-marginal variance-budget convention `Var(log Z_hat) <= 2 ln(1 + epsilon)`:
/// a Pitt–dos Santos–Giordani-style variance-budget convention derived from
/// the log-normal second-moment identity `E[Z_hat^2] / Z^2 = exp(sigma^2)`
/// (at `sigma^2 = 2 ln(1 + eps)`, `sqrt(E[Z_hat^2]) / Z = 1 + eps`), NOT a
/// strict `<= epsilon` integrated autocorrelation time (IAT) guarantee for
/// general non-lognormal estimators. The cap is strictly increasing in
/// `epsilon` (Lean `Phase3PseudoMarginalAsis`:
/// `pm_log_z_var_cap_pos_and_mono`), vanishes at `epsilon = 0`, and is `0`
/// for non-positive or non-finite prices (no variance is admissible then).
pub fn pseudo_marginal_log_z_var_cap(epsilon: f64) -> f64 {
    if epsilon.is_finite() && epsilon > 0.0 {
        2.0 * epsilon.ln_1p()
    } else if epsilon == f64::INFINITY {
        f64::INFINITY
    } else {
        0.0
    }
}

/// Particle count `K` required for an unbiased normalizer estimate whose
/// measured `Var(log Z_hat) = var_est` at the current `k_curr` particles meets
/// [`pseudo_marginal_log_z_var_cap`].
///
/// Averaging `K` i.i.d. unbiased weights scales the log-estimator variance as
/// `Var_K ≈ Var_{k_curr} · k_curr / K`, so the smallest `K` with
/// `Var_K <= cap(epsilon)` is `ceil(var_est · k_curr / cap(epsilon))`,
/// floored at `1` (a single unbiased weight already has zero log-variance
/// contribution when `var_est = 0`). Non-finite `var_est` (including `NaN`)
/// needs unboundedly many particles (`usize::MAX`); a non-positive cap with
/// positive variance is likewise unbounded. Pure function of the measured
/// `var_est` and the user price `epsilon`.
pub fn pseudo_marginal_required_particles(var_est: f64, k_curr: usize, epsilon: f64) -> usize {
    if !var_est.is_finite() {
        return usize::MAX;
    }
    if !(var_est > 0.0) {
        return 1;
    }
    let cap = pseudo_marginal_log_z_var_cap(epsilon);
    if cap == f64::INFINITY {
        return 1;
    }
    if !(cap > 0.0) {
        return usize::MAX;
    }
    let needed = (var_est * k_curr.max(1) as f64 / cap).ceil();
    if !needed.is_finite() || needed >= usize::MAX as f64 {
        usize::MAX
    } else {
        (needed as usize).max(1)
    }
}

/// Work comparison of Block CSIR against joint HMC for one block.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SirChoice {
    /// `K_i*`.
    pub k: usize,
    /// SIR work per effective refresh `K c_block (K + chi2) / (K - 1)`.
    pub sir_work_per_refresh: f64,
    /// Joint-HMC work per refresh of the block.
    pub hmc_work_per_refresh: f64,
    /// `true` iff SIR is no more expensive than HMC.
    pub use_sir: bool,
}

/// Automatic joint-HMC fallback: use Block CSIR on block `i` iff its work per refresh does
/// not exceed the joint-HMC work per refresh (`hmc_work_per_refresh`, measured as
/// leapfrog steps times the block's share of the gradient cost).
pub fn should_use_block_sir(
    chi2: f64,
    c_outer_per_block: f64,
    c_block: f64,
    hmc_work_per_refresh: f64,
) -> SirChoice {
    let k = optimal_sir_k(chi2, c_outer_per_block);
    let kf = k as f64;
    let chi = if chi2.is_finite() {
        chi2.max(0.0)
    } else {
        f64::INFINITY
    };
    let sir = kf * c_block * (kf + chi) / (kf - 1.0);
    SirChoice {
        k,
        sir_work_per_refresh: sir,
        hmc_work_per_refresh,
        use_sir: sir <= hmc_work_per_refresh,
    }
}

/// Tempering-law output.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemperingStep {
    /// Optimal per-step chi-square increment `u* = sqrt(2 c_sync / c_eq)`.
    pub u_star: f64,
    /// Equivalent conditional-ESS target fraction `1 / (1 + u*)`.
    pub cess_fraction: f64,
    /// Number of intermediate temperatures `T` (`0` = Depth-1 IS).
    pub n_temperatures: usize,
    /// Thermodynamic-depth optimum `T* = Lambda^2 / (v* W)` before rounding.
    pub t_star: f64,
}

/// Tempering law minimizing `Work x Var(ln Z)` under the variance budget `v* = alpha eps^2`.
///
/// * Per-step chi-square increment `u* = sqrt(2 c_sync / c_eq)` balances the fixed
///   synchronization cost of a stage against the re-equilibration cost that grows with the
///   step (`Work = T (c_sync + c_eq u / 2)`, `T ~ Lambda / sqrt(u)`).
/// * Thermodynamic depth: `T` evenly spaced steps over thermodynamic length `Lambda` give
///   `Var(ln Z) ~ Lambda^2 / (T W)`, so `T* = Lambda^2 / (v* W)`. When `T* <= 1` a single
///   importance step already meets the budget and `T = 0` (Depth-1 IS) is returned.
pub fn optimal_tempering_step(
    c_sync: f64,
    c_eq: f64,
    var_budget: f64,
    width: usize,
    thermo_length: f64,
) -> TemperingStep {
    let u_star = if c_eq > 0.0 && c_sync >= 0.0 {
        (2.0 * c_sync / c_eq).sqrt()
    } else {
        f64::INFINITY
    };
    let lam2 = thermo_length * thermo_length;
    let t_star = lam2 / (var_budget.max(f64::MIN_POSITIVE) * width.max(1) as f64);
    let n_temperatures = if t_star <= 1.0 {
        0
    } else {
        let by_var = t_star.ceil();
        let by_step = if u_star.is_finite() && u_star > 0.0 {
            (thermo_length / u_star.sqrt()).ceil()
        } else {
            1.0
        };
        by_var.max(by_step) as usize
    };
    TemperingStep {
        u_star,
        cess_fraction: 1.0 / (1.0 + u_star.min(f64::MAX)),
        n_temperatures,
        t_star,
    }
}

/// Marchenko–Pastur optimal warmup length `n* = (d_m n_req^2)^{1/3}` (metric estimation
/// error `~ d_m / n` traded against production variance `~ 1 / n_req`).
pub fn optimal_warmup_length(d_m: usize, n_req: usize) -> usize {
    ((d_m.max(1) as f64) * (n_req as f64).powi(2)).cbrt().ceil() as usize
}

/// Target R-hat `sqrt(1 + 1 / n_req)` (Vats–Knudson: `R^2 ~ 1 + m / ESS`).
pub fn target_rhat(n_req: usize) -> f64 {
    (1.0 + 1.0 / n_req.max(1) as f64).sqrt()
}

/// Pathfinder stopping law: stop once the ELBO gain is below `sqrt(d / 2)` nats, the
/// standard deviation of a `d`-dimensional Gaussian log-density (`Var chi^2_d / 4 = d / 2`).
pub fn pathfinder_should_stop(elbo_gain: f64, dim: usize) -> bool {
    !(elbo_gain >= (dim as f64 / 2.0).sqrt())
}

/// Allow `f32` forces iff the predicted round-off energy error is below the tuned
/// integrator energy error (MH acceptance and collinear Cholesky always stay `f64`).
pub fn allow_f32_forces(pred_roundoff_err: f64, integrator_err: f64) -> bool {
    pred_roundoff_err < integrator_err
}

/// Predicted `f32` round-off energy error of `n_leapfrog` steps: each force component
/// carries relative error `u_32 = 2^-24`, contributing `eps |p| u_32 |g|` per step,
/// accumulating as a random walk: `sqrt(L) eps d u_32 g_rms`.
pub fn predict_f32_roundoff_energy_error(
    dim: usize,
    n_leapfrog: usize,
    step_size: f64,
    grad_rms: f64,
) -> f64 {
    let u32_ = f64::from(f32::EPSILON) / 2.0;
    (n_leapfrog as f64).sqrt() * step_size * dim as f64 * u32_ * grad_rms
}

/// Verdict of the FastApprox estimand-unit discrepancy check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DiscrepancyVerdict {
    /// Every estimand satisfies `|h_q - h_IS| + z_alpha MCSE <= epsilon`.
    Verified,
    /// Some estimand violates the bound (worst standardized left-hand side reported).
    Failed {
        /// Worst `(|h_q - h_IS| + z_alpha MCSE) / sd`.
        worst: f64,
        /// Index of the worst estimand.
        estimand: usize,
    },
    /// `k_hat >= min(1/2, 1 - 1/log10 S)`: importance weights have infinite variance at the
    /// exact GPD boundary, so no CLT error bar exists.
    Unverifiable {
        /// Pareto tail index (`None` when the fit failed).
        k_hat: Option<f64>,
    },
}

/// Per-estimand discrepancy record.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EstimandDiscrepancy {
    /// Unweighted approximate estimate `h_q`.
    pub h_q: f64,
    /// Self-normalized IS estimate `h_IS`.
    pub h_is: f64,
    /// Delta-method MCSE of `h_IS`.
    pub mcse: f64,
    /// Posterior sd estimate (estimand unit).
    pub sd: f64,
    /// Standardized left-hand side `(|h_q - h_IS| + z_alpha MCSE) / sd`.
    pub standardized: f64,
}

/// Full FastApprox discrepancy report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscrepancyReport {
    /// Verdict.
    pub verdict: DiscrepancyVerdict,
    /// Pareto `k_hat` of the depth-1 IS weights (Paper 14 HZ-PSIS).
    pub k_hat: Option<f64>,
    /// Gate threshold `min(1/2, 1 - 1/log10 S)`.
    pub k_threshold: f64,
    /// Additive `Var_q(ln w)` (always reported; `inf` if any weight is zero).
    pub var_log_w: f64,
    /// Kish ESS of the normalized weights.
    pub ess_is: f64,
    /// Per-estimand details (empty when unverifiable).
    pub estimands: Vec<EstimandDiscrepancy>,
}

/// FastApprox honesty check in estimand units.
///
/// `unweighted[n][j]` holds estimand `j` evaluated at draw `n ~ q`; `log_weights[n] =
/// ln p - ln q` are the mandatory depth-1 IS weights. Returns `Unverifiable` whenever
/// `k_hat >= 1/2` (exact GPD finite-variance boundary, tightened to `1 - 1/log10 S` for
/// small `S`; numerically tied weights count as verified), and always reports the
/// additive `Var_q(ln w)`, which sums over independent blocks and so exposes cumulative
/// multi-block Laplace bias.
pub fn evaluate_fast_approx_discrepancy(
    unweighted: &[Vec<f64>],
    log_weights: &[f64],
    epsilon: f64,
    alpha: f64,
) -> DiscrepancyReport {
    let s = log_weights.len();
    let finite: Vec<f64> = log_weights
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    let var_log_w = if finite.len() < s || s < 2 {
        f64::INFINITY
    } else {
        crate::num::variance(&finite)
    };
    let psis = numenomics_diag::psis::compute_hz_psis(
        log_weights,
        numenomics_diag::psis::TiedWeightsPolicy::Undefined,
    );
    let k_hat = psis.k_hat;
    let k_threshold = if s > 10 {
        0.5_f64.min(1.0 - 1.0 / (s as f64).log10())
    } else {
        0.0
    };
    let w = normalize_log_weights(log_weights);
    let ess_is = crate::num::kish_ess(&w);
    // Numerically tied weights (`q` equals `p` up to normalization, spread below 1e-8 in
    // `ln w`) have no tail at all: the GPD fit is undefined, but IS is exact, so verifiable.
    let (lo, hi) = finite
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let tied = finite.len() == s && s >= 2 && hi - lo <= 1e-8;
    let verifiable = tied || matches!(k_hat, Some(k) if k < k_threshold);
    if !verifiable {
        return DiscrepancyReport {
            verdict: DiscrepancyVerdict::Unverifiable { k_hat },
            k_hat,
            k_threshold,
            var_log_w,
            ess_is,
            estimands: Vec::new(),
        };
    }
    let z = normal_quantile(1.0 - alpha / 2.0);
    let m = unweighted.first().map_or(0, Vec::len);
    let mut estimands = Vec::with_capacity(m);
    let mut worst = (0.0_f64, 0usize);
    for j in 0..m {
        let col: Vec<f64> = unweighted.iter().map(|r| r[j]).collect();
        let h_q = crate::num::mean(&col);
        let (h_is, var_is) = crate::num::weighted_mean_var(&col, &w);
        let mcse = col
            .iter()
            .zip(&w)
            .map(|(h, wi)| wi * wi * (h - h_is) * (h - h_is))
            .sum::<f64>()
            .sqrt();
        let sd = var_is.sqrt().max(f64::MIN_POSITIVE);
        let standardized = ((h_q - h_is).abs() + z * mcse) / sd;
        if standardized > worst.0 {
            worst = (standardized, j);
        }
        estimands.push(EstimandDiscrepancy {
            h_q,
            h_is,
            mcse,
            sd,
            standardized,
        });
    }
    let verdict = if worst.0 <= epsilon {
        DiscrepancyVerdict::Verified
    } else {
        DiscrepancyVerdict::Failed {
            worst: worst.0,
            estimand: worst.1,
        }
    };
    DiscrepancyReport {
        verdict,
        k_hat,
        k_threshold,
        var_log_w,
        ess_is,
        estimands,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pm_var_cap_positive_strictly_increasing_and_zero_at_zero() {
        assert_eq!(pseudo_marginal_log_z_var_cap(0.0), 0.0);
        assert_eq!(pseudo_marginal_log_z_var_cap(-1.0), 0.0);
        let mut prev = pseudo_marginal_log_z_var_cap(0.0);
        for &eps in &[1e-6_f64, 0.01, 0.1, 0.5, 1.0, 3.0, 10.0] {
            let cap = pseudo_marginal_log_z_var_cap(eps);
            assert!(
                cap > prev,
                "cap must strictly increase in epsilon: {cap} <= {prev}"
            );
            assert!((cap - 2.0 * (1.0 + eps).ln()).abs() < 1e-14);
            prev = cap;
        }
        // Default contract price epsilon = 0.1.
        assert!((pseudo_marginal_log_z_var_cap(0.1) - 0.190_620_359_608_649_6).abs() < 1e-15);
    }

    #[test]
    fn pm_required_particles_scales_variance_to_cap_with_no_magic_constants() {
        // Zero measured variance needs a single particle at any price.
        assert_eq!(pseudo_marginal_required_particles(0.0, 8, 0.1), 1);
        assert_eq!(pseudo_marginal_required_particles(-3.0, 8, 0.1), 1);
        // The returned K meets the cap under Var_K = var_est * k_curr / K, and
        // K - 1 does not (minimality), whenever the budget is nontrivial.
        for &(var_est, k_curr, eps) in &[
            (0.19_f64, 1_usize, 0.1_f64),
            (1.0, 4, 0.1),
            (2.5, 7, 0.25),
            (0.01, 3, 0.5),
            (5.0, 2, 0.05),
        ] {
            let k = pseudo_marginal_required_particles(var_est, k_curr, eps);
            let cap = pseudo_marginal_log_z_var_cap(eps);
            assert!(k >= 1);
            assert!(
                var_est * k_curr as f64 / k as f64 <= cap * (1.0 + 1e-12),
                "K={k} misses cap {cap} for var={var_est} k_curr={k_curr} eps={eps}"
            );
            if k > 1 {
                assert!(
                    var_est * k_curr as f64 / (k - 1) as f64 > cap,
                    "K={k} not minimal for var={var_est} k_curr={k_curr} eps={eps}"
                );
            }
        }
        // Monotone: more measured variance -> more particles; larger epsilon -> fewer.
        assert!(
            pseudo_marginal_required_particles(2.0, 4, 0.1)
                > pseudo_marginal_required_particles(0.5, 4, 0.1)
        );
        assert!(
            pseudo_marginal_required_particles(1.0, 4, 0.5)
                < pseudo_marginal_required_particles(1.0, 4, 0.05)
        );
        // Scaling k_curr with the same var_est scales K proportionally.
        assert_eq!(
            pseudo_marginal_required_particles(1.0, 8, 0.1),
            2 * pseudo_marginal_required_particles(1.0, 4, 0.1)
        );
    }

    #[test]
    fn pm_var_cap_tiny_epsilon_and_nan_var_handled_cleanly() {
        // Tiny positive epsilon = 1e-20 must not round (1 + eps).ln() to 0.0.
        let cap = pseudo_marginal_log_z_var_cap(1e-20);
        assert!(cap.is_finite() && cap > 0.0, "cap={cap}");
        assert!((cap - 2e-20).abs() <= 1e-35);
        // When variance is within that tiny cap, required particles is finite (1), not usize::MAX.
        assert_eq!(pseudo_marginal_required_particles(1e-20, 1, 1e-20), 1);
        // Non-finite variance (including NaN and +/-inf) must return usize::MAX, never 1.
        assert_eq!(
            pseudo_marginal_required_particles(f64::NAN, 4, 0.1),
            usize::MAX
        );
        assert_eq!(
            pseudo_marginal_required_particles(f64::INFINITY, 4, 0.1),
            usize::MAX
        );
        assert_eq!(
            pseudo_marginal_required_particles(f64::NEG_INFINITY, 4, 0.1),
            usize::MAX
        );
    }
}

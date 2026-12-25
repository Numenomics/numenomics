//! Stationary continuation of the Ensemble Engine.
//!
//! The kernel is chosen by [`crate::laws::select_width_and_kernel`]:
//!
//! * **Branchless cross-fold ChEES-HMC** — chains are split into two folds. Fold `f` runs
//!   with a metric estimated *only* from fold `1 - f`'s warmup draws (cross-fitting removes
//!   the self-adaptation bias of the metric), and its own step size (dual averaging toward
//!   `0.651`) and trajectory length (Adam on `ln T` along the ChEES gradient, learning rate
//!   `1 / sqrt(n_warm)`). Every chain of a fold integrates the **same** jittered number of
//!   leapfrog steps (lockstep, no data-dependent branching).
//! * **Pooled `BdLr`-NUTS** — `numenomics_algo::nuts` pooled warmup/production, unchanged.
//! * Optional **MAMS slot** — `numenomics_algo::mams::run_mams_chain` per chain.
//!
//! Stopping: production continues in batches until the bulk ESS of every coordinate is
//! `>= n_req` and nested R-hat over `K` superchains is `<= target_rhat(n_req / K)`, or the
//! evaluation budget is exhausted (then `converged = false`, which the dispatcher turns
//! into an unresolved claim). Rao–Blackwellized proposal recycling (#96) accumulates
//! moments from every ChEES transition.
//!
//! **Trapped-mode early stop**: when every chain has mixed *within itself* (single-chain
//! split R-hat on target, summed single-chain ESS `>= n_req`) yet the across-chain nested
//! R-hat fails to decay at the `1 / n` rate of mixing chains for two consecutive batches,
//! the chains sit in separated modes and more draws cannot help: the continuation stops
//! (`trapped = true`, `converged = false`) and the TCE keeps the ensemble readout.
//!
//! The kernel may be **pre-trained**: [`StationaryConfig::init_metric`] seeds the ChEES
//! folds and the pooled-NUTS metric (Pathfinder covariance or the last SMC rung's metric)
//! instead of the identity. An injected [`SoaBackend`] may run ChEES production batches
//! (e.g. a GPU struct-of-arrays kernel) without this crate depending on it.
//!
//! **Global `q0` independence-MH move** ([`run_stationary_with_global_q0`]): when the
//! reference `q0` is supplied, every production transition (CPU ChEES and pooled NUTS) is
//! followed by an independence Metropolis–Hastings step `x' ~ q0`, accepted with
//! probability `min(1, pi(x') q0(x) / (pi(x) q0(x')))` ([`global_q0_imh_step`]). The step
//! satisfies detailed balance with respect to `pi` for *any* `q0`, so the composed kernel
//! stays exactly `pi`-invariant, while a `q0` that covers every located basin lets chains
//! jump between separated modes that local HMC cannot cross. The default period, one global
//! proposal per local trajectory, costs one gradient per `L`-leapfrog transition (overhead
//! `1 / L`). Warmup never uses it, so between-mode jumps cannot inflate the adapted metric.
//!
//! **Superchain seeding**: the number of superchains is `max(superchains, inits.len())`
//! (capped at `chains`), so every supplied starting particle or basin seeds its own
//! superchain rather than only the first `superchains` of them.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Auto, Mat, MatRef, Par, Spec};
use numenomics_algo::mams::{MamsConfig, run_mams_chain};
use numenomics_algo::nuts::{
    LowRankDiagMetric, MetricAdaptation, NutsChainOutput, NutsConfig, PooledChainState,
    SlowWindowAction, SpdBlock, adjust_step_size_after_metric_update, build_pooled_warmup_windows,
    init_pooled_chain, pool_metric_across_chains, pooled_warmup_bounds, run_pooled_production,
    run_pooled_warmup_window,
};
use numenomics_core::rng::PhaseDomain;
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::laws::{StationaryKernel, target_rhat};
use crate::num::{
    DiagScratch, HALF_LN_2PI, logsumexp, nested_rhat_slices, normalize_log_weights,
    rank_split_rhat_and_bulk_ess_slices, van_der_corput,
};
use crate::par::{par_for_each_mut, par_map};
use crate::sampling::{self, StreamTag};
use crate::target::{Counted, EvalCounter, Target, TargetEvaluator};
use crate::tce::hmc::{
    DualAveraging, HMC_OPTIMAL_ACCEPT, HmcOutcome, HmcScratch, Metric, Point, QUARTER_PERIOD,
    RbMoments, TargetPotential, hmc_pmr_transition_with, hmc_transition_with,
};
use crate::tce::proposal::{GaussianProposal, Proposal};
use numenomics_core::rng::Substream;

/// Global independence proposal of the stationary continuation (see the module docs).
#[derive(Clone, Copy)]
pub struct GlobalQ0<'a> {
    /// Normalized reference `q0` (e.g. the basin mixture of the ensemble phase).
    pub q0: &'a dyn Proposal,
    /// Production transitions per global proposal (`1` = after every local transition).
    pub period: usize,
}

impl core::fmt::Debug for GlobalQ0<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlobalQ0")
            .field("dim", &self.q0.dim())
            .field("period", &self.period)
            .finish()
    }
}

impl<'a> GlobalQ0<'a> {
    /// One global proposal per local transition.
    pub const fn new(q0: &'a dyn Proposal) -> Self {
        Self { q0, period: 1 }
    }

    const fn due(&self, transition: u64) -> bool {
        let p = if self.period == 0 { 1 } else { self.period };
        transition.is_multiple_of(p as u64)
    }
}

/// One exact independence Metropolis–Hastings step from `q0` (v0.2's
/// `global_q0_imh_step`): draw `y ~ q0` and accept with probability
/// `min(1, [pi(y) / q0(y)] / [pi(x) / q0(x)])`, overwriting `(theta, lp, grad)` on
/// acceptance. `lp` must be `ln pi(theta)` (unnormalized is fine). Detailed balance
/// `pi(x) q0(y) a(x, y) = min(pi(x) q0(y), pi(y) q0(x))` is symmetric in `(x, y)`, so the
/// step is `pi`-invariant for any `q0`. Proposals with non-finite density or gradient are
/// rejected. Costs one target gradient evaluation. Returns whether the move was accepted.
pub fn global_q0_imh_step(
    target: &dyn Target,
    q0: &dyn Proposal,
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    rng: &mut Substream,
) -> bool {
    let y = q0.sample(rng);
    let u = rng.uniform_f64();
    if y.len() != theta.len() || y.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut g = vec![0.0; y.len()];
    let lp_y = target.log_density_grad(&y, &mut g);
    let lq_y = q0.log_prob(&y);
    let lq_x = q0.log_prob(theta);
    if !(lp_y.is_finite() && lq_y.is_finite()) || g.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let log_a = (lp_y - lq_y) - (*lp - lq_x);
    if u.ln() < log_a {
        theta.copy_from_slice(&y);
        *lp = lp_y;
        grad.copy_from_slice(&g);
        true
    } else {
        false
    }
}

/// `ln g(r)` for Barker's balancing function `g(r) = r / (1 + r)`, stably evaluated
/// from `ln r` (no overflow in either tail). `g` satisfies `g(r) = r * g(1 / r)`
/// (Lean `CascadeVNext.Phase3MciBarker`, L3).
fn barker_g_log(log_r: f64) -> f64 {
    if log_r >= 0.0 {
        -(-log_r).exp().ln_1p()
    } else {
        log_r - log_r.exp().ln_1p()
    }
}

/// `ln pi_hat(x)` of the basin-mixture surrogate `pi_hat = sum_k w_k N_k` (zero target
/// evaluations; non-positive or non-finite weights contribute `-inf`).
#[cfg(test)]
fn log_basin_mixture(basins: &[(&GaussianProposal, f64)], x: &[f64]) -> f64 {
    let terms: Vec<f64> = basins
        .iter()
        .map(|(g, w)| {
            if *w > 0.0 && w.is_finite() {
                w.ln() + g.log_prob(x)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    logsumexp(&terms)
}

/// Locally-balanced informed target-mode distribution from precomputed log-mixture values
/// `log_mix[m] = ln pi_hat(y_m)` for the shared transported candidate set `{y_m = c_m + L_m w}`.
fn informed_dist_from_log_mix(
    basins: &[(&GaussianProposal, f64)],
    src: usize,
    log_mix: &[f64],
) -> Vec<f64> {
    let k = basins.len();
    let lx = log_mix[src];
    let mut lw = vec![f64::NEG_INFINITY; k];
    if lx.is_finite() {
        let src_ld = basins[src].0.log_det_half();
        for (j, (gj, _)) in basins.iter().enumerate() {
            if j == src {
                continue;
            }
            let ly = log_mix[j];
            if !ly.is_finite() {
                continue;
            }
            let log_r = ly - lx + gj.log_det_half() - src_ld;
            lw[j] = barker_g_log(log_r);
        }
    }
    if lw.iter().any(|v| v.is_finite()) {
        normalize_log_weights(&lw)
    } else {
        target_mode_dist(basins, src)
    }
}

/// Locally-balanced informed target-mode distribution for the affine teleport (test helper).
#[cfg(test)]
fn informed_target_mode_dist(
    basins: &[(&GaussianProposal, f64)],
    src: usize,
    x: &[f64],
) -> Vec<f64> {
    let k = basins.len();
    let mut log_mix = vec![f64::NEG_INFINITY; k];
    let lx = log_basin_mixture(basins, x);
    log_mix[src] = lx;
    if lx.is_finite() {
        let whitened = basins[src].0.whiten(x);
        for (j, (gj, _)) in basins.iter().enumerate() {
            if j == src {
                continue;
            }
            let y = gj.unwhiten(&whitened);
            if y.iter().any(|v| !v.is_finite()) {
                continue;
            }
            log_mix[j] = log_basin_mixture(basins, &y);
        }
    }
    informed_dist_from_log_mix(basins, src, &log_mix)
}

fn target_mode_dist(basins: &[(&GaussianProposal, f64)], skip: usize) -> Vec<f64> {
    let k = basins.len();
    let mut w: Vec<f64> = basins
        .iter()
        .enumerate()
        .map(|(idx, (_, wt))| {
            if idx == skip || !(*wt > 0.0 && wt.is_finite()) {
                0.0
            } else {
                *wt
            }
        })
        .collect();
    let s: f64 = w.iter().sum();
    if s > 0.0 && s.is_finite() {
        for v in &mut w {
            *v /= s;
        }
    } else {
        let u = 1.0 / (k - 1) as f64;
        for (idx, v) in w.iter_mut().enumerate() {
            *v = if idx == skip { 0.0 } else { u };
        }
    }
    w
}

/// One exact affine-covariant involutive mode-teleportation Metropolis–Hastings step
/// across discovered basin Gaussians `{(c_k, L_k, w_k)}` (`k >= 2`):
///
/// 1. Draw source mode `i ~ q(. | x)` from the basin responsibilities at `x`.
/// 2. Draw a distinct target mode `j != i` from the locally-balanced informed law:
///    `p(j | i, x) ∝ g(pi_hat(y_ij) |det L_j| / (pi_hat(x) |det L_i|))` with Barker's
///    `g(r) = r / (1 + r)` and the basin-mixture surrogate `pi_hat` — zero target
///    evaluations. (Degenerate scores fall back to `p(j | i) ∝ w_j`.)
/// 3. Apply the affine involution `y = c_j + L_j L_i^{-1} (x - c_i)` with exact Jacobian
///    `|det L_j| / |det L_i|`.
/// 4. Accept with exact MH probability
///    `min(1, [pi(y) |det L_j| q(j | y) p(i | j, y)] / [pi(x) |det L_i| q(i | x) p(j | i, x)])`,
///    carrying the exact forward/reverse informed-choice log-ratio, so the choice law
///    being state-dependent costs no exactness (Lean L3 detailed balance).
///
/// Exploits the proved exact involution `L_j^{-1}(y_j - c_j) = w` (Lean
/// `affine_teleport_candidates_invariant`) so the reverse candidate set `{c_m + L_m w}` is
/// algebraically identical to the forward set and reused with zero reverse triangular
/// solves, while forward whitening across all `K - 1` transported candidates runs via
/// batched BLAS-3 TRSM (`Par::Seq`).
pub fn affine_mode_teleport_step(
    target: &dyn Target,
    basins: &[(&GaussianProposal, f64)],
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    rng: &mut Substream,
) -> bool {
    let k = basins.len();
    let d = theta.len();
    if k < 2
        || basins
            .iter()
            .any(|(g, _)| g.dim() != d || !g.log_det_half().is_finite())
    {
        return false;
    }

    // 1. Basin responsibilities & log-mixture density at `x` in one pass (single scratch vec).
    let d_const = (d as f64) * HALF_LN_2PI;
    let mut lj_x = Vec::with_capacity(k);
    let mut z_tmp = vec![0.0_f64; d];
    for &(g, w) in basins {
        if w > 0.0 && w.is_finite() {
            for r in 0..d {
                z_tmp[r] = theta[r] - g.mean[r];
            }
            crate::linalg::solve_lower(&g.chol, d, &mut z_tmp);
            let q: f64 = z_tmp.iter().map(|&v| v * v).sum();
            lj_x.push(w.ln() - 0.5 * q - g.log_det_half() - d_const);
        } else {
            lj_x.push(f64::NEG_INFINITY);
        }
    }
    if lj_x.iter().all(|v| !v.is_finite()) {
        return false;
    }
    let resp_x = normalize_log_weights(&lj_x);
    let lx = logsumexp(&lj_x);
    let i = sampling::categorical(rng, &resp_x);

    // 2. Build forward transported candidates `y_m = c_m + L_m w` for all `m != i`.
    let w_coord = basins[i].0.whiten(theta);
    let mut ys: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut col_of_m: Vec<Option<usize>> = vec![None; k];
    let mut m_of_col: Vec<usize> = Vec::with_capacity(k - 1);
    if lx.is_finite() {
        for (m, (gm, _)) in basins.iter().enumerate() {
            if m == i {
                continue;
            }
            let ym = gm.unwhiten(&w_coord);
            if ym.len() == d && ym.iter().all(|v| v.is_finite()) {
                col_of_m[m] = Some(m_of_col.len());
                m_of_col.push(m);
                ys[m] = ym;
            }
        }
    }
    let n_valid = m_of_col.len();

    // Evaluate `log_joint[col * k + b] = ln(w_b) + ln N_b(y_{m(col)})` once for all basins `b`
    // and all valid candidates via a single reusable row-major batched BLAS-3 TRSM buffer
    // (`Par::Seq`, SIMD across candidates in `rhs_t.transpose_mut()`).
    let mut log_joint = vec![f64::NEG_INFINITY; n_valid * k];
    if n_valid > 0 {
        if n_valid >= 2 && d >= 8 {
            let mut y_t = vec![0.0_f64; d * n_valid];
            for (col, &m) in m_of_col.iter().enumerate() {
                let ym = &ys[m];
                for r in 0..d {
                    y_t[r * n_valid + col] = ym[r];
                }
            }
            let mut rhs_t = Mat::<f64>::zeros(n_valid, d);
            let mut q_acc = vec![0.0_f64; n_valid];
            for (b, &(gb, wb)) in basins.iter().enumerate() {
                if !(wb > 0.0 && wb.is_finite()) {
                    continue;
                }
                let log_const = wb.ln() - gb.log_det_half() - d_const;
                for r in 0..d {
                    let mean_r = gb.mean[r];
                    let src = &y_t[r * n_valid..(r + 1) * n_valid];
                    if let Some(dst) = rhs_t.col_mut(r).try_as_col_major_mut() {
                        let ds = dst.as_slice_mut();
                        for col in 0..n_valid {
                            ds[col] = src[col] - mean_r;
                        }
                    } else {
                        for col in 0..n_valid {
                            rhs_t[(col, r)] = src[col] - mean_r;
                        }
                    }
                }
                let l_view = MatRef::from_row_major_slice(&gb.chol, d, d);
                solve_lower_triangular_in_place(l_view, rhs_t.as_mut().transpose_mut(), Par::Seq);
                q_acc.fill(0.0);
                for r in 0..d {
                    if let Some(s) = rhs_t.col(r).try_as_col_major() {
                        let ss = s.as_slice();
                        for col in 0..n_valid {
                            q_acc[col] += ss[col] * ss[col];
                        }
                    } else {
                        for col in 0..n_valid {
                            let v = rhs_t[(col, r)];
                            q_acc[col] += v * v;
                        }
                    }
                }
                for (col, &q) in q_acc.iter().enumerate() {
                    log_joint[col * k + b] = log_const - 0.5 * q;
                }
            }
        } else {
            for (col, &m) in m_of_col.iter().enumerate() {
                let ym = &ys[m];
                for (b, &(gb, wb)) in basins.iter().enumerate() {
                    if wb > 0.0 && wb.is_finite() {
                        log_joint[col * k + b] = wb.ln() + gb.log_prob(ym);
                    }
                }
            }
        }
    }

    let mut log_mix = vec![f64::NEG_INFINITY; k];
    log_mix[i] = lx;
    for (col, &m) in m_of_col.iter().enumerate() {
        log_mix[m] = logsumexp(&log_joint[col * k..(col + 1) * k]);
    }

    let p_fwd = informed_dist_from_log_mix(basins, i, &log_mix);
    let j = sampling::categorical(rng, &p_fwd);
    let u = rng.uniform_f64();
    if i == j
        || !(resp_x[i] > 0.0 && resp_x[i].is_finite())
        || !(p_fwd[j] > 0.0 && p_fwd[j].is_finite())
    {
        return false;
    }

    let Some(col_j) = col_of_m[j] else {
        return false;
    };
    let y = &ys[j];
    let mut g = vec![0.0; d];
    let lp_y = target.log_density_grad(y, &mut g);
    if !lp_y.is_finite() || g.iter().any(|v| !v.is_finite()) {
        return false;
    }

    // 3. Exact involution reuse: `resp_y` and `p_rev(i | j, y)` come directly from `log_joint`
    //    and `log_mix` with zero reverse triangular solves.
    let lj_y = &log_joint[col_j * k..(col_j + 1) * k];
    if lj_y.iter().all(|v| !v.is_finite()) {
        return false;
    }
    let resp_y = normalize_log_weights(lj_y);
    let p_rev_i = informed_dist_from_log_mix(basins, j, &log_mix)[i];
    if !(resp_y[j] > 0.0 && resp_y[j].is_finite() && p_rev_i > 0.0 && p_rev_i.is_finite()) {
        return false;
    }
    let log_jac = basins[j].0.log_det_half() - basins[i].0.log_det_half();
    let log_a =
        (lp_y - *lp) + log_jac + (resp_y[j].ln() - resp_x[i].ln()) + (p_rev_i.ln() - p_fwd[j].ln());
    if u.ln() < log_a {
        theta.copy_from_slice(y);
        *lp = lp_y;
        grad.copy_from_slice(&g);
        true
    } else {
        false
    }
}

/// Global `q0` move: when `q0` exposes at least two basin Gaussian charts, runs an equal
/// mixture (`1/2` each) of [`affine_mode_teleport_step`] and [`global_q0_imh_step`];
/// otherwise falls back to [`global_q0_imh_step`]. Both components are `pi`-invariant, so
/// the mixture is `pi`-invariant.
fn global_q0_step(
    target: &dyn Target,
    q0: &dyn Proposal,
    basins: &[(&GaussianProposal, f64)],
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    rng: &mut Substream,
) -> bool {
    if basins.len() >= 2 && rng.uniform_f64() < 0.5 {
        affine_mode_teleport_step(target, basins, theta, lp, grad, rng)
    } else {
        global_q0_imh_step(target, q0, theta, lp, grad, rng)
    }
}

/// Superchain of every chain: `K = max(superchains, n_inits)` capped at `chains`; chains
/// come in consecutive pairs per superchain while `chains >= 2 K`, singly otherwise (every
/// superchain non-empty).
fn superchain_map(chains: usize, superchains: usize, n_inits: usize) -> Vec<usize> {
    let k = superchains.max(n_inits).clamp(1, chains.max(1));
    let per = (chains / k).clamp(1, 2);
    (0..chains).map(|c| (c / per) % k).collect()
}

/// Output of one struct-of-arrays lockstep ChEES production batch run by a [`SoaBackend`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SoaCheesOutput {
    /// Draws `[chain][transition][coord]` (`n_steps` rows per chain, in order).
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Divergent transitions.
    pub n_divergent: u64,
    /// Mean Metropolis acceptance probability.
    pub mean_accept: f64,
    /// Gradient evaluations performed **outside** the `target` handle (e.g. on a device);
    /// charged to the evaluation budget. Evaluations through `target` are counted already.
    pub external_evals: u64,
}

/// Injection seam for a batched ChEES production kernel (WASM-clean: this crate defines
/// the trait, `numenomics-engine` may supply a `numenomics-gpu` implementation).
///
/// The backend runs `n_steps` lockstep transitions of `n_leapfrog` leapfrog steps of size
/// `step_size` with diagonal inverse mass `inv_mass_diag`, from one initial point per
/// chain, and must be a valid `pi`-invariant HMC kernel (Metropolis-corrected in `f64`).
pub trait SoaBackend: Send + Sync + core::fmt::Debug {
    /// Run one production batch.
    ///
    /// # Errors
    /// Any backend failure; the stationary phase then falls back to the CPU kernel.
    fn run_chees_soa(
        &self,
        target: &dyn Target,
        inits: &[Vec<f64>],
        n_steps: usize,
        n_leapfrog: usize,
        step_size: f64,
        inv_mass_diag: &[f64],
        seed: u64,
    ) -> Result<SoaCheesOutput, VNextError>;
}

/// Stationary-phase configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct StationaryConfig {
    /// Kernel.
    pub kernel: StationaryKernel,
    /// Run the MAMS slot instead of the kernel's production phase.
    pub use_mams: bool,
    /// Parallel chains `W`.
    pub chains: usize,
    /// Superchains `K` for nested R-hat (chains of one superchain share an initial point).
    pub superchains: usize,
    /// Required effective sample size `n_req`.
    pub n_req: usize,
    /// Warmup transitions per chain.
    pub n_warmup: usize,
    /// Production draws per chain per batch.
    pub batch_draws: usize,
    /// Total evaluation budget (values + gradients).
    pub max_evals: u64,
    /// Root seed.
    pub seed: u64,
    /// Pre-trained metric (`M^{-1}` = covariance estimate) seeding warmup; `None` = identity.
    pub init_metric: Option<Metric>,
    /// Contract tail/significance level `alpha` in `(0, 1)` (used for Bonferroni gates such as PMR).
    pub alpha: f64,
    /// Optional hierarchical ASIS interweaving blocks applied after each production step.
    pub asis_blocks: Vec<crate::tce::hier::AsisBlock>,
    /// High-curvature / funnel target flag: raises NUTS dual-averaging target acceptance from 0.8 to 0.9.
    pub high_curvature: bool,
}

/// Convergence diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Convergence {
    /// Max over coordinates of nested R-hat.
    pub nested_rhat: f64,
    /// Max over coordinates of rank-normalized split R-hat.
    pub split_rhat: f64,
    /// Min over coordinates of bulk ESS.
    pub ess_bulk: f64,
    /// Threshold `target_rhat(n_req / K)`.
    pub rhat_target: f64,
    /// Max over chains and coordinates of the **single-chain** split R-hat.
    pub within_rhat: f64,
    /// Min over coordinates of the summed single-chain bulk ESS.
    pub within_ess: f64,
}

/// Stationary-phase output.
#[derive(Clone, Debug)]
pub struct StationaryOutput {
    /// Kernel that ran.
    pub kernel: StationaryKernel,
    /// MAMS slot used.
    pub mams: bool,
    /// Draws `[chain][draw][coord]`.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Superchain of each chain.
    pub superchain_of: Vec<usize>,
    /// Rao–Blackwellized moments (ChEES only; otherwise plain moments of the draws).
    pub rb: RbMoments,
    /// Diagnostics at stop.
    pub convergence: Convergence,
    /// Divergent transitions in production.
    pub n_divergent: u64,
    /// Total evaluations used (values + gradients).
    pub n_evals: u64,
    /// Production step size (fold-averaged for ChEES).
    pub step_size: f64,
    /// Production trajectory length (ChEES).
    pub trajectory_length: f64,
    /// Convergence criteria met within budget.
    pub converged: bool,
    /// Stopped early: chains mixed within themselves but stayed in separated modes.
    pub trapped: bool,
    /// Gradient evaluations an injected [`SoaBackend`] performed outside `target`.
    pub external_evals: u64,
    /// Global `q0` independence-MH proposals made in production.
    pub imh_proposed: u64,
    /// Global `q0` independence-MH proposals accepted.
    pub imh_accepted: u64,
}

impl StationaryOutput {
    /// All draws pooled `[n][coord]`, interleaved round-robin across chains so any
    /// prefix is a balanced multi-chain sample rather than a single chain.
    pub fn pooled(&self) -> Vec<Vec<f64>> {
        let total: usize = self.chains.iter().map(Vec::len).sum();
        let max_len = self.chains.iter().map(Vec::len).max().unwrap_or(0);
        let mut out = Vec::with_capacity(total);
        for step in 0..max_len {
            for chain in &self.chains {
                if let Some(x) = chain.get(step) {
                    out.push(x.clone());
                }
            }
        }
        out
    }

    /// Per-coordinate traces `[chain][draw]` of coordinate `j`.
    pub fn coord(&self, j: usize) -> Vec<Vec<f64>> {
        self.chains
            .iter()
            .map(|c| c.iter().map(|x| x[j]).collect())
            .collect()
    }
}

/// Compute diagnostics of `chains[c][n][j]` with superchain map.
pub fn convergence(chains: &[Vec<Vec<f64>>], superchain_of: &[usize], n_req: usize) -> Convergence {
    let refs: Vec<&[Vec<f64>]> = chains.iter().map(Vec::as_slice).collect();
    convergence_slices(&refs, superchain_of, n_req)
}

/// Zero-clone [`convergence`] over borrowed chain slices `chains[c]`.
///
/// Parallelizes across independent coordinates `j in 0..d` via `par_map`, fuses rank-split
/// R-hat with bulk-only ESS per coordinate, computes `nested_rhat` on borrowed slices, and
/// reduces `(max, min)` in deterministic ascending index order `0..d` so serial and
/// parallel builds are bit-identical.
fn convergence_slices(
    chains: &[&[Vec<f64>]],
    superchain_of: &[usize],
    n_req: usize,
) -> Convergence {
    let d = chains.first().and_then(|c| c.first()).map_or(0, Vec::len);
    let k = superchain_of.iter().copied().max().map_or(1, |m| m + 1);
    let n_chains = chains.len();
    let total_len: usize = chains.iter().map(|c| c.len()).sum();

    let per_coord: Vec<(f64, f64, f64, f64, f64)> = par_map(d, |j| {
        let mut flat = Vec::with_capacity(total_len);
        let mut ranges = Vec::with_capacity(n_chains);
        for ch in chains {
            let start = flat.len();
            for x in *ch {
                flat.push(x[j]);
            }
            ranges.push((start, flat.len()));
        }
        let traces: Vec<&[f64]> = ranges.iter().map(|&(s, e)| &flat[s..e]).collect();

        let mut scratch = DiagScratch::default();
        let mut wr_j = 1.0_f64;
        let mut ess_sum = 0.0_f64;
        for &t in &traces {
            let one = core::slice::from_ref(&t);
            let (r, e) = rank_split_rhat_and_bulk_ess_slices(one, &mut scratch);
            wr_j = wr_j.max(r);
            if e.is_finite() {
                ess_sum += e;
            }
        }

        let mut nested: Vec<Vec<&[f64]>> = vec![Vec::new(); k];
        for (c, &t) in traces.iter().enumerate() {
            nested[superchain_of[c]].push(t);
        }
        let m = nested.iter().map(Vec::len).min().unwrap_or(0);
        for s in &mut nested {
            s.truncate(m);
        }
        let nested_refs: Vec<&[&[f64]]> = nested.iter().map(Vec::as_slice).collect();
        let nr_j = nested_rhat_slices(&nested_refs);
        let (sr_j, ess_j) = rank_split_rhat_and_bulk_ess_slices(&traces, &mut scratch);
        (nr_j, sr_j, ess_j, wr_j, ess_sum)
    });

    let mut nr: f64 = 1.0;
    let mut sr: f64 = 1.0;
    let mut ess = f64::INFINITY;
    let mut wr: f64 = 1.0;
    let mut wess = f64::INFINITY;
    for (nr_j, sr_j, ess_j, wr_j, ess_sum_j) in per_coord {
        nr = nr.max(nr_j);
        sr = sr.max(sr_j);
        ess = ess.min(ess_j);
        wr = wr.max(wr_j);
        wess = wess.min(ess_sum_j);
    }
    Convergence {
        nested_rhat: nr,
        split_rhat: sr,
        ess_bulk: if ess.is_finite() { ess } else { 0.0 },
        rhat_target: target_rhat((n_req / k.max(1)).max(1)),
        within_rhat: wr,
        within_ess: if wess.is_finite() { wess } else { 0.0 },
    }
}

/// Trapped-mode detector over production batches.
///
/// Mixing chains obey `R^2 - 1 ~ m / ESS ~ 1 / n` (Vats–Knudson), so between batches with
/// `n_prev -> n_new` draws per chain the across-chain excess `R^2 - 1` should shrink by
/// `n_prev / n_new`. Two trap regimes are detected:
/// 1. **Strict mode trap:** chains have mixed internally (`within_rhat <= 1.05`,
///    `within_ess >= n_req`) while `nested_rhat > 1.25` misses the `1 / n` decay twice in a
///    row.
/// 2. **Metastable / rare-tunneling trap:** `nested_rhat > 1.25` misses the `1 / n` decay
///    four consecutive batches in a row (covers rare barrier jumps where a single jumping
///    chain inflates `within_rhat` and depresses `within_ess`, preventing the strict check
///    from firing while the across-superchain discrepancy remains stalled). Requiring
///    `nested_rhat > 1.25` (rather than `split_rhat`) prevents false positives on unimodal
///    curved manifolds where superchains agree (`nested_rhat <= 1.25`) while individual
///    chains are still traversing slowly (`within_rhat` / `split_rhat > 1.25`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TrapMonitor {
    prev: Option<(f64, usize)>,
    plateaus: u32,
    stalled: u32,
}

impl TrapMonitor {
    /// Feed the diagnostics after a batch (`n` draws per chain); `true` = trapped.
    fn update(&mut self, c: &Convergence, n_req: usize, n: usize) -> bool {
        let excess = c.nested_rhat * c.nested_rhat - 1.0;
        // Requiring nested R-hat > 1.25 (between-superchain variance > 56% of within-chain
        // variance) prevents false positives on unimodal curved manifolds where within-chain
        // slow mixing inflates split_rhat even though superchains agree.
        let within_mixed = c.within_rhat <= 1.05 && c.within_ess >= n_req as f64;
        let across_open = c.nested_rhat > 1.25;
        match self.prev {
            Some((x_prev, n_prev)) if n > n_prev => {
                let ratio = n_prev as f64 / n as f64;
                if within_mixed && across_open && excess > x_prev * ratio {
                    self.plateaus += 1;
                } else {
                    self.plateaus = 0;
                }
                if across_open && excess > x_prev * ratio {
                    self.stalled += 1;
                } else {
                    self.stalled = 0;
                }
            }
            _ => {
                self.plateaus = 0;
                self.stalled = 0;
            }
        }
        self.prev = Some((excess, n));
        self.plateaus >= 2 || self.stalled >= 4
    }
}

impl Convergence {
    /// Stopping rule.
    pub fn met(&self, n_req: usize) -> bool {
        #[cfg(feature = "benchmark")]
        if !super::experiment::permits(self) {
            return false;
        }
        self.ess_bulk >= n_req as f64
            && self.nested_rhat <= self.rhat_target
            && self.split_rhat <= self.rhat_target.max(target_rhat(1).min(1.01))
    }
}

/// Run the stationary phase from `inits` (one initial point per superchain, cycled).
///
/// # Errors
/// [`VNextError::InvalidInput`] on empty inits or zero chains; oracle errors from `algo`.
pub fn run_stationary(
    target: &dyn Target,
    inits: &[Vec<f64>],
    cfg: &StationaryConfig,
) -> Result<StationaryOutput, VNextError> {
    run_stationary_with(target, inits, cfg, None)
}

/// [`run_stationary`] with an optional injected [`SoaBackend`] for ChEES production.
///
/// # Errors
/// [`VNextError::InvalidInput`] on empty inits or zero chains; oracle errors from `algo`.
pub fn run_stationary_with(
    target: &dyn Target,
    inits: &[Vec<f64>],
    cfg: &StationaryConfig,
    backend: Option<&dyn SoaBackend>,
) -> Result<StationaryOutput, VNextError> {
    run_stationary_with_global_q0(target, inits, cfg, backend, None)
}

/// [`run_stationary_with`] plus the optional global `q0` independence-MH move after every
/// `global.period`-th production transition of the CPU ChEES and pooled-NUTS kernels (the
/// MAMS slot and [`SoaBackend`] batches run unchanged). `None` is exactly
/// [`run_stationary_with`].
///
/// # Errors
/// [`VNextError::InvalidInput`] on empty inits, zero chains, or a `q0` of the wrong
/// dimension; oracle errors from `algo`.
pub fn run_stationary_with_global_q0(
    target: &dyn Target,
    inits: &[Vec<f64>],
    cfg: &StationaryConfig,
    backend: Option<&dyn SoaBackend>,
    global: Option<GlobalQ0<'_>>,
) -> Result<StationaryOutput, VNextError> {
    run_stationary_with_global_q0_and_rb_map(target, inits, cfg, backend, global, None)
}

/// [`run_stationary_with_global_q0`] with an optional pushforward map `rb_map` (`theta = T(z)`)
/// so Rao-Blackwellized moments [`StationaryOutput::rb`] are accumulated directly on target
/// coordinates when `target` evolves in latent coordinates `z`.
///
/// # Errors
/// Same as [`run_stationary_with_global_q0`].
pub fn run_stationary_with_global_q0_and_rb_map(
    target: &dyn Target,
    inits: &[Vec<f64>],
    cfg: &StationaryConfig,
    backend: Option<&dyn SoaBackend>,
    global: Option<GlobalQ0<'_>>,
    rb_map: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)>,
) -> Result<StationaryOutput, VNextError> {
    if inits.is_empty() || cfg.chains == 0 {
        return Err(VNextError::InvalidInput(
            "stationary phase needs >= 1 initial point and >= 1 chain".into(),
        ));
    }
    if global.is_some_and(|g| g.q0.dim() != target.dim()) {
        return Err(VNextError::InvalidInput(
            "global q0 dimension differs from the target".into(),
        ));
    }
    let counter = EvalCounter::new();
    let counted = Counted::new(target, &counter);
    let superchain_of = superchain_map(cfg.chains, cfg.superchains, inits.len());
    let starts: Vec<Vec<f64>> = (0..cfg.chains)
        .map(|c| inits[superchain_of[c] % inits.len()].clone())
        .collect();
    let mut out = if cfg.use_mams {
        let mut o = run_mams(&counted, &starts, cfg)?;
        if let Some(map) = rb_map {
            o.rb = rb_from_mapped_chains(&o.chains, map);
        }
        o
    } else {
        match cfg.kernel {
            StationaryKernel::Chees => run_chees(
                &counted,
                &starts,
                cfg,
                &counter,
                backend,
                &superchain_of,
                global,
                rb_map,
            )?,
            StationaryKernel::PooledNuts => {
                let mut o = run_nuts(&counted, &starts, cfg, &counter, &superchain_of, global)?;
                if let Some(map) = rb_map {
                    o.rb = rb_from_mapped_chains(&o.chains, map);
                }
                o
            }
        }
    };
    out.superchain_of = superchain_of;
    out.convergence = convergence(&out.chains, &out.superchain_of, cfg.n_req);
    out.converged = !out.trapped && out.convergence.met(cfg.n_req);
    out.n_evals = counter.total();
    Ok(out)
}

fn rb_from_mapped_chains(
    chains: &[Vec<Vec<f64>>],
    map: &(dyn Fn(&[f64]) -> Vec<f64> + Sync),
) -> RbMoments {
    let d = chains
        .first()
        .and_then(|c| c.first())
        .map_or(0, |x| map(x).len());
    let mut rb = RbMoments::new(d);
    for x in chains.iter().flatten() {
        let tx = map(x);
        for j in 0..d.min(tx.len()) {
            rb.sum[j] += tx[j];
            rb.sum_sq[j] += tx[j] * tx[j];
        }
        rb.n += 1;
    }
    rb
}

fn empty_output(
    kernel: StationaryKernel,
    mams: bool,
    chains: Vec<Vec<Vec<f64>>>,
) -> StationaryOutput {
    let d = chains.first().and_then(|c| c.first()).map_or(0, Vec::len);
    let mut rb = RbMoments::new(d);
    for x in chains.iter().flatten() {
        for j in 0..d {
            rb.sum[j] += x[j];
            rb.sum_sq[j] += x[j] * x[j];
        }
        rb.n += 1;
    }
    StationaryOutput {
        kernel,
        mams,
        chains,
        superchain_of: Vec::new(),
        rb,
        convergence: Convergence {
            nested_rhat: f64::INFINITY,
            split_rhat: f64::INFINITY,
            ess_bulk: 0.0,
            rhat_target: 1.0,
            within_rhat: f64::INFINITY,
            within_ess: 0.0,
        },
        n_divergent: 0,
        n_evals: 0,
        step_size: f64::NAN,
        trajectory_length: f64::NAN,
        converged: false,
        trapped: false,
        external_evals: 0,
        imh_proposed: 0,
        imh_accepted: 0,
    }
}

// ---------------------------------------------------------------- ChEES

struct Fold {
    metric: Metric,
    da: DualAveraging,
    log_t: f64,
    adam_m: f64,
    adam_v: f64,
    adam_t: i32,
    cos_phi: f64,
}

struct ChainState {
    point: Point,
    p: Vec<f64>,
    last: Option<HmcOutcome>,
    rb: RbMoments,
    draws: Vec<Vec<f64>>,
    scratch: HmcScratch,
    imh_proposed: u64,
    imh_accepted: u64,
}

/// ChEES gradient of `E[(|x' - x̄'|^2 - |x - x̄|^2)^2] / 4` w.r.t. the trajectory length
/// (Hoffman, Radul & Sountsov 2021, eq. 6), acceptance-weighted, in metric units.
fn chees_gradient(starts: &[&[f64]], outs: &[&HmcOutcome], metric: &Metric, jitter: f64) -> f64 {
    let n = starts.len();
    if n < 2 {
        return 0.0;
    }
    let d = starts[0].len();
    let props: Vec<&[f64]> = outs
        .iter()
        .zip(starts)
        .map(|(o, s)| o.proposal.as_ref().map_or(*s, |p| p.x.as_slice()))
        .collect();
    let mut mean0 = vec![0.0; d];
    let mut mean1 = vec![0.0; d];
    let mut wsum = 0.0;
    for i in 0..n {
        let a = outs[i].accept_prob;
        wsum += a;
        for j in 0..d {
            mean0[j] += starts[i][j] / n as f64;
            mean1[j] += a * props[i][j];
        }
    }
    if wsum <= 0.0 {
        return 0.0;
    }
    for m in &mut mean1 {
        *m /= wsum;
    }
    let mut g = 0.0;
    for i in 0..n {
        let c0: Vec<f64> = (0..d).map(|j| starts[i][j] - mean0[j]).collect();
        let c1: Vec<f64> = (0..d).map(|j| props[i][j] - mean1[j]).collect();
        let diff = metric.mass_norm2(&c1) - metric.mass_norm2(&c0);
        // d/dt x(t) = M^{-1} p  =>  d/dt |x - m|_M^2 / 2 = (x - m)^T p.
        let dot: f64 = c1.iter().zip(&outs[i].p_end).map(|(a, b)| a * b).sum();
        g += outs[i].accept_prob * jitter * diff * dot;
    }
    g / wsum
}

/// Budget-aware production batch: the largest batch (at most `batch`) whose projected cost
/// at `per_step` evaluations per lockstep iteration fits the remaining budget; `None` once
/// not even one iteration fits. The first batch always runs (`>= 2` draws per chain, so
/// the diagnostics are defined), which bounds the overshoot by two iterations.
fn next_batch(
    batch: usize,
    used: u64,
    max_evals: u64,
    per_step: f64,
    first: bool,
) -> Option<usize> {
    let remaining = max_evals.saturating_sub(used) as f64;
    let fit = (remaining / per_step.max(1.0)).floor() as usize;
    if first {
        Some(batch.min(fit).max(2))
    } else {
        (fit >= 1).then(|| batch.min(fit))
    }
}

/// Estimate Horowitz–Neal PMR persistence `cos(phi)` from consecutive warmup pairs,
/// mean acceptance rate `mean_acc`, and the contract significance level `alpha`.
///
/// Returns `0.0` unless at least 2 pairs exist (algebraic minimum for sample correlation),
/// acceptance is above 0.5 (expected momentum sign `2 * acc - 1 > 0`), and the
/// worst-coordinate lag-1 autocorrelation exceeds its Bonferroni finite-sample noise floor
/// `z_{1 - alpha / (2 d)} / sqrt(n_pairs)`. Because `z > 0` and `n_pairs` is finite,
/// `rho_sig = max_rho - z / sqrt(n_pairs) < 1` strictly; the upper bound `(1 - f64::EPSILON).sqrt()`
/// is the IEEE-754 boundary keeping `sin(phi) = sqrt(1 - cos^2(phi)) > 0`.
fn estimate_pmr_cos_phi(pairs: &[(&[f64], &[f64])], d: usize, mean_acc: f64, alpha: f64) -> f64 {
    let n = pairs.len();
    if n < 2 || d == 0 || !mean_acc.is_finite() || mean_acc <= 0.5 {
        return 0.0;
    }
    let alpha_eff = if alpha.is_finite() && alpha > 0.0 && alpha < 1.0 {
        alpha
    } else {
        return 0.0;
    };
    let nf = n as f64;
    let mut max_rho = 0.0_f64;
    for j in 0..d {
        let mut mx = 0.0;
        let mut my = 0.0;
        for &(x, y) in pairs {
            mx += x[j];
            my += y[j];
        }
        mx /= nf;
        my /= nf;
        let mut vx = 0.0;
        let mut vy = 0.0;
        let mut cov = 0.0;
        for &(x, y) in pairs {
            let dx = x[j] - mx;
            let dy = y[j] - my;
            vx += dx * dx;
            vy += dy * dy;
            cov += dx * dy;
        }
        if vx > 0.0 && vy > 0.0 {
            let rho = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
            if rho.is_finite() && rho > max_rho {
                max_rho = rho;
            }
        }
    }
    let se = 1.0 / nf.sqrt();
    let z = crate::num::norm_quantile(1.0 - alpha_eff / (2.0 * d.max(1) as f64));
    let rho_sig = (max_rho - z * se).max(0.0);
    let max_ergodic = (1.0 - f64::EPSILON).sqrt();
    (rho_sig * (2.0 * mean_acc - 1.0).max(0.0)).clamp(0.0, max_ergodic)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_chees(
    target: &dyn Target,
    starts: &[Vec<f64>],
    cfg: &StationaryConfig,
    counter: &EvalCounter,
    backend: Option<&dyn SoaBackend>,
    superchain_of: &[usize],
    global: Option<GlobalQ0<'_>>,
    rb_map: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)>,
) -> Result<StationaryOutput, VNextError> {
    let d = target.dim();
    let pot = TargetPotential(target);
    let w = starts.len();
    let mut chains: Vec<ChainState> = starts
        .iter()
        .map(|x| {
            Point::new(&pot, x.clone())
                .map(|point| ChainState {
                    point,
                    p: vec![0.0; d],
                    last: None,
                    rb: RbMoments::new(d),
                    draws: Vec::new(),
                    scratch: HmcScratch::new(d),
                    imh_proposed: 0,
                    imh_accepted: 0,
                })
                .ok_or_else(|| VNextError::NoFinitePoint("ChEES initial point".into()))
        })
        .collect::<Result<_, _>>()?;
    let eps0 = 1.0 / (d.max(1) as f64).powf(0.25);
    let mut folds: Vec<Fold> = (0..2)
        .map(|_| Fold {
            metric: cfg
                .init_metric
                .clone()
                .filter(|m| m.diag_variances().len() == d)
                .unwrap_or_else(|| Metric::identity(d)),
            da: DualAveraging::new(eps0, HMC_OPTIMAL_ACCEPT),
            log_t: QUARTER_PERIOD.ln(),
            adam_m: 0.0,
            adam_v: 0.0,
            adam_t: 0,
            cos_phi: 0.0,
        })
        .collect();
    let n_warm = cfg.n_warmup.max(4);
    let lr = 1.0 / (n_warm as f64).sqrt();
    // Metric windows: cross-fold re-estimation at 1/4, 1/2 and 3/4 of warmup; the last
    // quarter tunes eps and T under the frozen metric.
    let barriers = [n_warm / 4, n_warm / 2, 3 * n_warm / 4];
    let mut window: [Vec<(usize, Vec<f64>, Vec<f64>)>; 2] = [Vec::new(), Vec::new()];
    let mut pmr_pairs: [Vec<(Vec<f64>, Vec<f64>)>; 2] = [Vec::new(), Vec::new()];
    let mut pmr_acc: [(f64, usize); 2] = [(0.0, 0), (0.0, 0)];
    let max_steps = 1usize << 10;
    let basins = global.map(|g| g.q0.basin_charts()).unwrap_or_default();
    let step =
        |chains: &mut [ChainState], folds: &[Fold], it: u64, phase: PhaseDomain, record: bool| {
            let ls: Vec<(f64, usize, f64)> = (0..2)
                .map(|f| {
                    let jit = 2.0 * van_der_corput(2 * it + f as u64);
                    let eps = if record {
                        folds[f].da.final_eps()
                    } else {
                        folds[f].da.eps()
                    };
                    let l = ((jit * folds[f].log_t.exp()) / eps)
                        .ceil()
                        .clamp(1.0, max_steps as f64);
                    (eps, l as usize, jit)
                })
                .collect();
            par_for_each_mut(chains, |c, ch| {
                let f = c % 2;
                let (eps, l, _) = ls[f];
                let mut rng = sampling::stream(cfg.seed, phase, c as u64, StreamTag::Kernel, it);
                let mut o = if record && folds[f].cos_phi > 0.0 {
                    hmc_pmr_transition_with(
                        &pot,
                        &ch.point,
                        &mut ch.p,
                        folds[f].cos_phi,
                        eps,
                        l,
                        &folds[f].metric,
                        &mut rng,
                        &mut ch.scratch,
                    )
                } else {
                    hmc_transition_with(
                        &pot,
                        &ch.point,
                        eps,
                        l,
                        &folds[f].metric,
                        &mut rng,
                        &mut ch.scratch,
                    )
                };
                if record {
                    ch.rb.record_mapped(&ch.point.x, &o, rb_map);
                    if let Some(g) = global.filter(|g| g.due(it)) {
                        let mut grng =
                            sampling::stream(cfg.seed, phase, c as u64, StreamTag::Proposal, it);
                        let next = &mut o.next;
                        ch.imh_proposed += 1;
                        if global_q0_step(
                            target,
                            g.q0,
                            &basins,
                            &mut next.x,
                            &mut next.lp,
                            &mut next.grad,
                            &mut grng,
                        ) {
                            ch.imh_accepted += 1;
                            if folds[f].cos_phi > 0.0 {
                                ch.p = folds[f].metric.sample_momentum(&mut grng, d);
                            }
                        }
                    }
                    if !cfg.asis_blocks.is_empty() {
                        let mut arng = sampling::stream(
                            cfg.seed,
                            phase,
                            c as u64,
                            StreamTag::Proposal,
                            it ^ 0x4153_4953,
                        );
                        let next = &mut o.next;
                        for blk in &cfg.asis_blocks {
                            crate::tce::hier::asis_interweave_step_grad(
                                &target,
                                &mut next.x,
                                &mut next.lp,
                                &mut next.grad,
                                blk.mu_idx,
                                blk.log_tau_idx,
                                &blk.theta_indices,
                                blk.step_scale,
                                blk.funnel.as_ref(),
                                &mut arng,
                            );
                        }
                    }
                    ch.draws.push(o.next.x.clone());
                }
                ch.last = Some(o);
            });
            ls
        };
    let mut warm_done = 0usize;
    for it in 0..n_warm {
        if counter.total() >= cfg.max_evals {
            break;
        }
        warm_done += 1;
        let starts_x: Vec<Vec<f64>> = chains.iter().map(|c| c.point.x.clone()).collect();
        let ls = step(&mut chains, &folds, it as u64, PhaseDomain::Pilot, false);
        for (f, fold) in folds.iter_mut().enumerate() {
            let idx: Vec<usize> = (f..w).step_by(2).collect();
            let outs: Vec<&HmcOutcome> = idx
                .iter()
                .filter_map(|&c| chains[c].last.as_ref())
                .collect();
            let acc = outs.iter().map(|o| o.accept_prob).sum::<f64>() / outs.len().max(1) as f64;
            fold.da.update(acc);
            let st: Vec<&[f64]> = idx.iter().map(|&c| starts_x[c].as_slice()).collect();
            let g = chees_gradient(&st, &outs, &fold.metric, ls[f].2) * fold.log_t.exp();
            if g.is_finite() {
                fold.adam_t += 1;
                fold.adam_m = 0.9 * fold.adam_m + 0.1 * g;
                fold.adam_v = 0.999 * fold.adam_v + 0.001 * g * g;
                let mh = fold.adam_m / (1.0 - 0.9f64.powi(fold.adam_t));
                let vh = fold.adam_v / (1.0 - 0.999f64.powi(fold.adam_t));
                fold.log_t += lr * mh / (vh.sqrt() + 1e-8);
                // Keep the trajectory within the lockstep step cap without ratcheting `log_t`
                // upward onto transient early dual-averaging step-size spikes.
                let cap = (max_steps as f64 * fold.da.eps() / 2.0).ln();
                fold.log_t = fold.log_t.clamp(-20.0, cap);
            }
        }
        for (c, ch) in chains.iter_mut().enumerate() {
            if let Some(o) = ch.last.take() {
                if it >= barriers[2] {
                    let f = c % 2;
                    pmr_pairs[f].push((ch.point.x.clone(), o.next.x.clone()));
                    pmr_acc[f].0 += o.accept_prob;
                    pmr_acc[f].1 += 1;
                }
                ch.point = o.next;
            }
            if it >= n_warm / 8 {
                window[c % 2].push((c, ch.point.x.clone(), ch.point.grad.clone()));
            }
        }
        if barriers.contains(&(it + 1)) {
            for f in 0..2 {
                let other = &window[1 - f];
                if other.len() > 1 {
                    let old_scale = (folds[f].metric.diag_variances().iter().sum::<f64>()
                        / d.max(1) as f64)
                        .sqrt()
                        .max(f64::MIN_POSITIVE);
                    // Center draws within each chain so separated modes do not inflate
                    // draw variance with between-mode distance.
                    let n_ch = chains.len();
                    let mut ch_mean = vec![vec![0.0; d]; n_ch];
                    let mut ch_cnt = vec![0usize; n_ch];
                    for (ci, x, _) in other {
                        ch_cnt[*ci] += 1;
                        for j in 0..d {
                            ch_mean[*ci][j] += x[j];
                        }
                    }
                    for ci in 0..n_ch {
                        if ch_cnt[ci] > 0 {
                            let inv = 1.0 / ch_cnt[ci] as f64;
                            for v in &mut ch_mean[ci] {
                                *v *= inv;
                            }
                        }
                    }
                    let centered: Vec<Vec<f64>> = other
                        .iter()
                        .map(|(ci, x, _)| x.iter().zip(&ch_mean[*ci]).map(|(a, m)| a - m).collect())
                        .collect();
                    let x_refs: Vec<&[f64]> = centered.iter().map(Vec::as_slice).collect();
                    let g_refs: Vec<&[f64]> = other.iter().map(|(_, _, g)| g.as_slice()).collect();
                    folds[f].metric = Metric::from_draws_and_grads(&x_refs, &g_refs, None, 1.0);
                    let new_scale = (folds[f].metric.diag_variances().iter().sum::<f64>()
                        / d.max(1) as f64)
                        .sqrt()
                        .max(f64::MIN_POSITIVE);
                    let e = (folds[f].da.eps() * (old_scale / new_scale))
                        .clamp(f64::MIN_POSITIVE, QUARTER_PERIOD);
                    folds[f].da = DualAveraging::recenter(e, HMC_OPTIMAL_ACCEPT);
                }
            }
            window = [Vec::new(), Vec::new()];
        }
    }
    if backend.is_none() {
        for (f, fold) in folds.iter_mut().enumerate() {
            let pair_refs: Vec<(&[f64], &[f64])> = pmr_pairs[f]
                .iter()
                .map(|(a, b)| (a.as_slice(), b.as_slice()))
                .collect();
            let mean_acc = if pmr_acc[f].1 > 0 {
                pmr_acc[f].0 / pmr_acc[f].1 as f64
            } else {
                0.0
            };
            fold.cos_phi = estimate_pmr_cos_phi(&pair_refs, d, mean_acc, cfg.alpha);
        }
        for (c, ch) in chains.iter_mut().enumerate() {
            let f = c % 2;
            if folds[f].cos_phi > 0.0 {
                let mut prng = sampling::stream(
                    cfg.seed,
                    PhaseDomain::Production,
                    c as u64,
                    StreamTag::Kernel,
                    u64::MAX,
                );
                ch.p = folds[f].metric.sample_momentum(&mut prng, d);
            }
        }
    }
    let batch = cfg.batch_draws.max(2);
    let mut it = 0u64;
    let mut n_div = 0u64;
    let mut per_step = counter.total() as f64 / warm_done.max(1) as f64;
    let mut monitor = TrapMonitor::default();
    let mut trapped = false;
    let mut external = 0u64;
    let mut use_backend = backend.is_some();
    let sc = superchain_of;
    while let Some(nb) = next_batch(batch, counter.total(), cfg.max_evals, per_step, it == 0) {
        let before = counter.total();
        let soa = match backend {
            Some(b) if use_backend => {
                let r = soa_batch(
                    b,
                    &pot,
                    target,
                    &mut chains,
                    &folds,
                    nb,
                    cfg.seed ^ it,
                    rb_map,
                );
                if r.is_none() {
                    use_backend = false;
                }
                r
            }
            _ => None,
        };
        if let Some((div, ext)) = soa {
            n_div += div;
            external += ext;
            counter.add_grads(ext);
            it += nb as u64;
        } else {
            for _ in 0..nb {
                step(&mut chains, &folds, it, PhaseDomain::Production, true);
                for ch in &mut chains {
                    if let Some(o) = ch.last.take() {
                        n_div += u64::from(o.divergent);
                        ch.point = o.next;
                    }
                }
                it += 1;
            }
        }
        per_step = (counter.total() - before) as f64 / nb as f64;
        let draw_refs: Vec<&[Vec<f64>]> = chains.iter().map(|c| c.draws.as_slice()).collect();
        let conv = convergence_slices(&draw_refs, sc, cfg.n_req);
        if conv.met(cfg.n_req) {
            break;
        }
        if monitor.update(
            &conv,
            cfg.n_req,
            chains.first().map_or(0, |c| c.draws.len()),
        ) {
            trapped = true;
            break;
        }
    }
    let mut rb = RbMoments::new(d);
    let (mut imh_proposed, mut imh_accepted) = (0, 0);
    for c in &chains {
        rb.merge(&c.rb);
        imh_proposed += c.imh_proposed;
        imh_accepted += c.imh_accepted;
    }
    let mut out = empty_output(
        StationaryKernel::Chees,
        false,
        chains.into_iter().map(|c| c.draws).collect(),
    );
    out.rb = rb;
    out.n_divergent = n_div;
    out.step_size = f64::midpoint(folds[0].da.final_eps(), folds[1].da.final_eps());
    out.trajectory_length = f64::midpoint(folds[0].log_t.exp(), folds[1].log_t.exp());
    out.trapped = trapped;
    out.external_evals = external;
    out.imh_proposed = imh_proposed;
    out.imh_accepted = imh_accepted;
    Ok(out)
}

/// One production batch on the injected backend with the fold-pooled diagonal metric and
/// step; appends the draws (plain moments) and moves every chain to its last draw.
/// Returns `(divergences, external evaluations)`, or `None` on any backend failure or
/// shape mismatch (the caller falls back to the CPU kernel).
#[allow(clippy::too_many_arguments)]
fn soa_batch(
    backend: &dyn SoaBackend,
    pot: &TargetPotential<'_>,
    target: &dyn Target,
    chains: &mut [ChainState],
    folds: &[Fold],
    nb: usize,
    seed: u64,
    rb_map: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)>,
) -> Option<(u64, u64)> {
    let d = target.dim();
    let (m0, m1) = (
        folds[0].metric.diag_variances(),
        folds[1].metric.diag_variances(),
    );
    let inv_mass: Vec<f64> = m0
        .iter()
        .zip(&m1)
        .map(|(a, b)| f64::midpoint(*a, *b))
        .collect();
    let eps = f64::midpoint(folds[0].da.final_eps(), folds[1].da.final_eps());
    let t_len = f64::midpoint(folds[0].log_t.exp(), folds[1].log_t.exp());
    let n_leap = (t_len / eps).ceil().clamp(1.0, 1024.0) as usize;
    let inits: Vec<Vec<f64>> = chains.iter().map(|c| c.point.x.clone()).collect();
    let out = backend
        .run_chees_soa(target, &inits, nb, n_leap, eps, &inv_mass, seed)
        .ok()?;
    if out.chains.len() != chains.len()
        || out
            .chains
            .iter()
            .any(|c| c.len() != nb || c.iter().any(|x| x.len() != d))
    {
        return None;
    }
    // Validate every resume point before touching any chain (all-or-nothing batch).
    let points: Vec<Point> = out
        .chains
        .iter()
        .map(|c| c.last().and_then(|x| Point::new(pot, x.clone())))
        .collect::<Option<_>>()?;
    for ((ch, draws), point) in chains.iter_mut().zip(out.chains).zip(points) {
        for x in &draws {
            if let Some(map) = rb_map {
                let tx = map(x);
                for j in 0..d.min(tx.len()) {
                    ch.rb.sum[j] += tx[j];
                    ch.rb.sum_sq[j] += tx[j] * tx[j];
                }
            } else {
                for j in 0..d {
                    ch.rb.sum[j] += x[j];
                    ch.rb.sum_sq[j] += x[j] * x[j];
                }
            }
            ch.rb.n += 1;
        }
        ch.draws.extend(draws);
        ch.point = point;
    }
    Some((out.n_divergent, out.external_evals))
}

/// Convert a vNext [`Metric`] into a [`LowRankDiagMetric`] without discarding dense
/// off-diagonal covariance structure when available and well-conditioned.
#[doc(hidden)]
pub fn metric_to_low_rank_diag(m: &Metric, d: usize) -> Option<LowRankDiagMetric> {
    let diag_var = m.diag_variances();
    if diag_var.len() != d || d == 0 {
        return None;
    }
    match m {
        Metric::Dense(l) if l.len() == d * d => {
            if !l.iter().all(|v| v.is_finite())
                || !diag_var.iter().all(|&v| v.is_finite() && v > 1e-12)
            {
                return Some(LowRankDiagMetric::diagonal(&diag_var));
            }
            if (2..=12).contains(&d)
                && let Some(blk) = SpdBlock::from_lower_cholesky((0..d).collect(), l)
            {
                return Some(LowRankDiagMetric::from_parts_with_blocks(
                    &vec![1.0; d],
                    vec![blk],
                    Vec::new(),
                    &[],
                ));
            }
            // Pre-scale `L̃ = D^{-1/2} L` once into column-major lower-triangular storage
            // so `R = L̃ L̃^T` and block products `L̃^T Q` / `L̃ U` run via `faer` BLAS-3
            // (`Par::Seq`).
            let inv_sd: Vec<f64> = diag_var.iter().map(|&v| v.sqrt().recip()).collect();
            let mut ltilde = Mat::<f64>::zeros(d, d);
            for i in 0..d {
                let inv_i = inv_sd[i];
                let row = &l[(i * d)..=(i * d + i)];
                for (j, &lij) in row.iter().enumerate() {
                    ltilde[(i, j)] = inv_i * lij;
                }
            }

            let evd_lower_seq = |sym_mat: MatRef<'_, f64>| -> Option<(Vec<f64>, Mat<f64>)> {
                let n = sym_mat.nrows();
                let mut params = <SelfAdjointEvdParams as Auto<f64>>::auto();
                params.recursion_threshold = 32;
                let spec: Spec<SelfAdjointEvdParams, f64> = params.into();
                let mut s = Diag::<f64>::zeros(n);
                let mut u = Mat::<f64>::zeros(n, n);
                let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
                    n,
                    ComputeEigenvectors::Yes,
                    Par::Seq,
                    spec,
                ));
                self_adjoint_evd(
                    sym_mat,
                    s.as_mut(),
                    Some(u.as_mut()),
                    Par::Seq,
                    MemStack::new(&mut mem),
                    spec,
                )
                .ok()?;
                let s_col = s.column_vector();
                let mut vals = Vec::with_capacity(n);
                for k in 0..n {
                    let v = s_col[k];
                    if !v.is_finite() {
                        return None;
                    }
                    vals.push(v);
                }
                Some((vals, u))
            };

            let max_dirs = d.min(16);
            let mut final_basis: Vec<Vec<f64>> = Vec::new();
            let mut eig_delta: Vec<f64> = Vec::new();

            if d <= 80 {
                // Exact BLAS-3 SYRK `R = L̃ L̃^T` + exact `self_adjoint_evd(Par::Seq)`.
                let mut r_mat = Mat::<f64>::zeros(d, d);
                tri_matmul(
                    r_mat.as_mut(),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    ltilde.as_ref(),
                    BlockStructure::TriangularLower,
                    ltilde.as_ref().transpose(),
                    BlockStructure::TriangularUpper,
                    1.0,
                    Par::Seq,
                );
                if let Some((vals, vecs)) = evd_lower_seq(r_mat.as_ref()) {
                    let bot = max_dirs / 2;
                    let top = max_dirs - bot;
                    let sel_indices = (0..bot).chain((d - top)..d);
                    for idx in sel_indices {
                        let lam = vals[idx].clamp(0.05, 20.0);
                        if (lam - 1.0).abs() <= 1e-6 {
                            continue;
                        }
                        let col = vecs.col(idx);
                        let v: Vec<f64> = (0..d).map(|r| col[r]).collect();
                        if v.iter().all(|x| x.is_finite()) {
                            final_basis.push(v);
                            eig_delta.push(lam - 1.0);
                        }
                    }
                }
            } else {
                // Deterministic BLAS-3 Block Lanczos (`b = 16`, `steps = 5`, Krylov dim <= 80)
                // extracting both top-8 and bottom-8 Ritz pairs in a single Krylov sweep.
                // Lean theorems `rayleigh_ritz_gram_eq`, `ritz_lifted_orthonormal`,
                // `ritz_lifted_diagonalizes`, and `ritz_value_bounds` guarantee exact
                // symmetry, PSD, orthonormality, and spectral enclosure.
                const BLOCK: usize = 16;
                const STEPS: usize = 5;
                let max_m = (BLOCK * STEPS).min(d);
                let tol = f64::EPSILON.sqrt();

                let mut q_mat = Mat::<f64>::zeros(d, max_m);
                let mut u_mat = Mat::<f64>::zeros(d, max_m);

                // Two-pass Modified Gram-Schmidt orthonormalization of candidate columns `cand`
                // into `q_mat[:, col_off..]` returning the number of surviving orthonormal columns.
                let orth_insert = |cand: &mut Mat<f64>,
                                   q_mat: &mut Mat<f64>,
                                   col_off: usize,
                                   max_cols: usize|
                 -> usize {
                    let b = cand.ncols().min(max_cols.saturating_sub(col_off));
                    if b == 0 {
                        return 0;
                    }
                    // BLAS-3 CGS2 against all previous Krylov columns `Q[:, 0..col_off]`.
                    if col_off > 0 {
                        let q_prev = q_mat.as_ref().subcols(0, col_off);
                        let mut h = Mat::<f64>::zeros(col_off, b);
                        for _ in 0..2 {
                            let c_sub = cand.as_ref().subcols(0, b);
                            matmul(
                                h.as_mut(),
                                Accum::Replace,
                                q_prev.transpose(),
                                c_sub,
                                1.0,
                                Par::Seq,
                            );
                            matmul(
                                cand.as_mut().subcols_mut(0, b),
                                Accum::Add,
                                q_prev,
                                h.as_ref(),
                                -1.0,
                                Par::Seq,
                            );
                        }
                    }
                    // Within-block MGS2 with rank-deficiency drop.
                    let mut kept = 0usize;
                    for col in 0..b {
                        let mut v: Vec<f64> = (0..d).map(|r| cand[(r, col)]).collect();
                        for _ in 0..2 {
                            for prev in 0..kept {
                                let p_col = q_mat.col(col_off + prev);
                                let mut dot = 0.0;
                                for r in 0..d {
                                    dot += v[r] * p_col[r];
                                }
                                for r in 0..d {
                                    v[r] -= dot * p_col[r];
                                }
                            }
                        }
                        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                        if norm > tol && norm.is_finite() {
                            let inv = 1.0 / norm;
                            for r in 0..d {
                                q_mat[(r, col_off + kept)] = v[r] * inv;
                            }
                            kept += 1;
                        }
                    }
                    kept
                };

                // Seed initial orthonormal block `Q_0` deterministically.
                let mut init_block = Mat::<f64>::zeros(d, BLOCK);
                let mut rng = Substream::new(0x5EED_C0DE, PhaseDomain::Production, 0, 0);
                for col in 0..BLOCK {
                    for r in 0..d {
                        init_block[(r, col)] = rng.normal_f64();
                    }
                }
                let mut block_start = 0usize;
                let mut block_len = orth_insert(&mut init_block, &mut q_mat, 0, max_m);
                let mut total_m = block_len;

                for step in 0..STEPS {
                    if block_len == 0 {
                        break;
                    }
                    // U_s = L̃^T * Q_s (`d x block_len`)
                    let q_cur = q_mat.as_ref().subcols(block_start, block_len);
                    let u_cur = u_mat.as_mut().subcols_mut(block_start, block_len);
                    tri_matmul(
                        u_cur,
                        BlockStructure::Rectangular,
                        Accum::Replace,
                        ltilde.as_ref().transpose(),
                        BlockStructure::TriangularUpper,
                        q_cur,
                        BlockStructure::Rectangular,
                        1.0,
                        Par::Seq,
                    );
                    if step + 1 < STEPS && total_m < max_m {
                        // W = L̃ * U_s = R * Q_s (`d x block_len`)
                        let mut w_next = Mat::<f64>::zeros(d, block_len);
                        tri_matmul(
                            w_next.as_mut(),
                            BlockStructure::Rectangular,
                            Accum::Replace,
                            ltilde.as_ref(),
                            BlockStructure::TriangularLower,
                            u_mat.as_ref().subcols(block_start, block_len),
                            BlockStructure::Rectangular,
                            1.0,
                            Par::Seq,
                        );
                        let next_len = orth_insert(&mut w_next, &mut q_mat, total_m, max_m);
                        block_start = total_m;
                        block_len = next_len;
                        total_m += next_len;
                    }
                }

                if total_m > 0 {
                    // Projected Gram `T = U^T U = Q^T R Q` (`total_m x total_m`, lower tri).
                    let u_all = u_mat.as_ref().subcols(0, total_m);
                    let mut t_mat = Mat::<f64>::zeros(total_m, total_m);
                    tri_matmul(
                        t_mat.as_mut(),
                        BlockStructure::TriangularLower,
                        Accum::Replace,
                        u_all.transpose(),
                        BlockStructure::Rectangular,
                        u_all,
                        BlockStructure::Rectangular,
                        1.0,
                        Par::Seq,
                    );
                    if let Some((vals, u_eigs)) = evd_lower_seq(t_mat.as_ref()) {
                        let pick_n = total_m.min(max_dirs);
                        let bot = pick_n / 2;
                        let top = pick_n - bot;
                        let mut sel_cols = Vec::with_capacity(pick_n);
                        let mut sel_deltas = Vec::with_capacity(pick_n);
                        for idx in (0..bot).chain((total_m - top)..total_m) {
                            let lam = vals[idx].clamp(0.05, 20.0);
                            if (lam - 1.0).abs() <= 1e-6 {
                                continue;
                            }
                            sel_cols.push(idx);
                            sel_deltas.push(lam - 1.0);
                        }
                        if !sel_cols.is_empty() {
                            let r = sel_cols.len();
                            let mut u_sel = Mat::<f64>::zeros(total_m, r);
                            for (k, &idx) in sel_cols.iter().enumerate() {
                                for row in 0..total_m {
                                    u_sel[(row, k)] = u_eigs[(row, idx)];
                                }
                            }
                            let mut v_lifted = Mat::<f64>::zeros(d, r);
                            matmul(
                                v_lifted.as_mut(),
                                Accum::Replace,
                                q_mat.as_ref().subcols(0, total_m),
                                u_sel.as_ref(),
                                1.0,
                                Par::Seq,
                            );
                            for (k, &delta) in sel_deltas.iter().enumerate() {
                                let col = v_lifted.col(k);
                                let v: Vec<f64> = (0..d).map(|row| col[row]).collect();
                                if v.iter().all(|x| x.is_finite()) {
                                    final_basis.push(v);
                                    eig_delta.push(delta);
                                }
                            }
                        }
                    }
                }
            }
            if final_basis.is_empty() {
                Some(LowRankDiagMetric::diagonal(&diag_var))
            } else {
                Some(LowRankDiagMetric::from_parts(
                    &diag_var,
                    final_basis,
                    &eig_delta,
                ))
            }
        }
        Metric::LowRankDiag(lr) => {
            if lr.basis().is_empty() {
                Some(LowRankDiagMetric::diagonal(lr.diag()))
            } else {
                let eig_delta: Vec<f64> = lr.eigvals().iter().map(|&lam| lam - 1.0).collect();
                Some(LowRankDiagMetric::from_parts(
                    lr.diag(),
                    lr.basis().to_vec(),
                    &eig_delta,
                ))
            }
        }
        Metric::Diag(_) | Metric::Dense(_) => Some(LowRankDiagMetric::diagonal(&diag_var)),
    }
}

// ---------------------------------------------------------------- pooled BdLr-NUTS

#[allow(clippy::too_many_lines)]
fn run_nuts(
    target: &dyn Target,
    starts: &[Vec<f64>],
    cfg: &StationaryConfig,
    counter: &EvalCounter,
    superchain_of: &[usize],
    global: Option<GlobalQ0<'_>>,
) -> Result<StationaryOutput, VNextError> {
    let d = target.dim();
    let nc = NutsConfig {
        metric_adaptation: MetricAdaptation::BlockDiagLowRankFisher,
        target_accept: if cfg.high_curvature { 0.9 } else { 0.8 },
        ..NutsConfig::default()
    };
    let inits: Vec<Result<PooledChainState, VNextError>> = par_map(starts.len(), |c| {
        let mut ev = TargetEvaluator::new(target);
        init_pooled_chain(&mut ev, d, c as u32, cfg.seed, &nc, &[starts[c].as_slice()])
            .map_err(VNextError::from)
    });
    let mut states: Vec<PooledChainState> = inits.into_iter().collect::<Result<_, _>>()?;
    let (mut metric, has_init_metric) = match cfg
        .init_metric
        .as_ref()
        .and_then(|m| metric_to_low_rank_diag(m, d))
    {
        Some(m) => (m, true),
        None => (LowRankDiagMetric::diagonal(&vec![1.0; d]), false),
    };
    if has_init_metric {
        run_all(&mut states, |st| {
            let mut ev = TargetEvaluator::new(target);
            adjust_step_size_after_metric_update(
                st,
                &mut ev,
                &metric,
                1.0,
                true,
                cfg.seed,
                u64::MAX,
                &nc,
            )
        })?;
    }
    let n_warm = cfg.n_warmup;
    let windows = build_pooled_warmup_windows(n_warm, true);
    let (ss, se, ede) = pooled_warmup_bounds(n_warm, true);
    let mut warm_done = 0usize;
    for (bi, &(s, e, action, _)) in windows.iter().enumerate() {
        if counter.total() >= cfg.max_evals {
            break;
        }
        warm_done = e;
        run_all(&mut states, |st| {
            let mut ev = TargetEvaluator::new(target);
            run_pooled_warmup_window(
                st,
                &mut ev,
                &metric,
                s,
                e,
                ss,
                se,
                ede,
                cfg.seed,
                &nc,
                |_, _| {},
            )
        })?;
        if action != SlowWindowAction::None {
            let (ratio, changed) = pool_metric_across_chains(&mut states, &mut metric, action, &nc);
            run_all(&mut states, |st| {
                let mut ev = TargetEvaluator::new(target);
                adjust_step_size_after_metric_update(
                    st, &mut ev, &metric, ratio, changed, cfg.seed, bi as u64, &nc,
                )
            })?;
        }
    }
    let mut chains: Vec<Vec<Vec<f64>>> = vec![Vec::new(); states.len()];
    let mut n_div = 0u64;
    let mut eps = f64::NAN;
    let batch = cfg.batch_draws.max(2);
    let (mut imh_proposed, mut imh_accepted) = (0u64, 0u64);
    let mut per_step = counter.total() as f64 / warm_done.max(1) as f64;
    let mut b = 0u64;
    let mut prod_offset = 0u64;
    let mut monitor = TrapMonitor::default();
    let mut trapped = false;
    let basins = global.map(|g| g.q0.basin_charts()).unwrap_or_default();
    while let Some(nb) = next_batch(batch, counter.total(), cfg.max_evals, per_step, b == 0) {
        let before = counter.total();
        let seed_b = cfg.seed ^ (b.wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        type Slot<'s> = (
            &'s mut PooledChainState,
            Option<Result<NutsChainOutput, VNextError>>,
            (u64, u64),
        );
        let mut slots: Vec<Slot<'_>> = states.iter_mut().map(|st| (st, None, (0, 0))).collect();
        par_for_each_mut(&mut slots, |_, (st, slot, imh)| {
            let mut ev = TargetEvaluator::new(target);
            let r = run_pooled_production(
                st,
                &mut ev,
                &metric,
                nb,
                seed_b,
                &nc,
                |step, _, theta, lp, grad, rng| {
                    if let Some(g) = global.filter(|g| g.due(prod_offset + step as u64)) {
                        imh.0 += 1;
                        imh.1 +=
                            u64::from(global_q0_step(target, g.q0, &basins, theta, lp, grad, rng));
                    }
                    for blk in &cfg.asis_blocks {
                        crate::tce::hier::asis_interweave_step_grad(
                            &target,
                            theta,
                            lp,
                            grad,
                            blk.mu_idx,
                            blk.log_tau_idx,
                            &blk.theta_indices,
                            blk.step_scale,
                            blk.funnel.as_ref(),
                            rng,
                        );
                    }
                    Ok(())
                },
                |_, _| {},
            );
            *slot = Some(r.map_err(VNextError::from));
        });
        for (c, (_, slot, imh)) in slots.into_iter().enumerate() {
            imh_proposed += imh.0;
            imh_accepted += imh.1;
            let o =
                slot.unwrap_or_else(|| Err(VNextError::Numerical("NUTS slot not run".into())))?;
            n_div += o.n_divergent;
            eps = o.final_step_size;
            chains[c].extend(o.draws.chunks(d).map(<[f64]>::to_vec));
        }
        per_step = (counter.total() - before) as f64 / nb as f64;
        prod_offset += nb as u64;
        b += 1;
        let conv = convergence(&chains, superchain_of, cfg.n_req);
        if conv.met(cfg.n_req) {
            break;
        }
        if monitor.update(&conv, cfg.n_req, chains.first().map_or(0, Vec::len)) {
            trapped = true;
            break;
        }
    }
    let mut out = empty_output(StationaryKernel::PooledNuts, false, chains);
    out.n_divergent = n_div;
    out.step_size = eps;
    out.trapped = trapped;
    out.imh_proposed = imh_proposed;
    out.imh_accepted = imh_accepted;
    Ok(out)
}

fn run_all<F>(states: &mut [PooledChainState], f: F) -> Result<(), VNextError>
where
    F: Fn(&mut PooledChainState) -> Result<(), numenomics_core::oracle::OracleError> + Sync + Send,
{
    let mut items: Vec<(&mut PooledChainState, Result<(), VNextError>)> =
        states.iter_mut().map(|s| (s, Ok(()))).collect();
    par_for_each_mut(&mut items, |_, (st, r)| {
        *r = f(st).map_err(VNextError::from);
    });
    for (_, r) in items {
        r?;
    }
    Ok(())
}

// ---------------------------------------------------------------- MAMS slot

fn run_mams(
    target: &dyn Target,
    starts: &[Vec<f64>],
    cfg: &StationaryConfig,
) -> Result<StationaryOutput, VNextError> {
    let d = target.dim();
    let per_chain = cfg.n_req.div_ceil(starts.len()).max(cfg.batch_draws) * 2;
    let mc = MamsConfig {
        n_warmup: cfg.n_warmup,
        n_draws: per_chain,
        ..MamsConfig::default()
    };
    let res: Vec<Result<numenomics_algo::mams::MamsChainOutput, VNextError>> =
        par_map(starts.len(), |c| {
            let mut ev = TargetEvaluator::new(target);
            run_mams_chain(&mut ev, &starts[c], &mc, cfg.seed, c as u32).map_err(VNextError::from)
        });
    let mut chains = Vec::with_capacity(starts.len());
    let mut n_div = 0;
    let mut eps = 0.0;
    for r in res {
        let o = r?;
        n_div += o.n_divergent;
        eps += o.step_size / starts.len() as f64;
        chains.push(o.draws.chunks(d).map(<[f64]>::to_vec).collect());
    }
    let mut out = empty_output(cfg.kernel, true, chains);
    out.n_divergent = n_div;
    out.step_size = eps;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::{
        GlobalQ0, StationaryConfig, affine_mode_teleport_step, global_q0_imh_step, run_stationary,
        run_stationary_with_global_q0, superchain_map,
    };
    use crate::laws::StationaryKernel;
    use crate::num::{HALF_LN_2PI, logsumexp, mean};
    use crate::sampling::{self, StreamTag};
    use crate::target::{FnTarget, Target};
    use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal};

    const MU: f64 = 5.0;
    const SD: f64 = 0.5;
    const W_RIGHT: f64 = 0.7;

    /// Normalized `0.3 N(-5, 0.5^2) + 0.7 N(5, 0.5^2)`: a ~20-sigma barrier local HMC
    /// cannot cross.
    fn bimodal() -> impl Target {
        let terms = |x: f64| {
            [(-MU, 1.0 - W_RIGHT), (MU, W_RIGHT)].map(|(m, w): (f64, f64)| {
                w.ln() - 0.5 * ((x - m) / SD).powi(2) - SD.ln() - HALF_LN_2PI
            })
        };
        FnTarget::new(
            1,
            move |x: &[f64]| logsumexp(&terms(x[0])),
            move |x: &[f64], g: &mut [f64]| {
                let t = terms(x[0]);
                let l = logsumexp(&t);
                g[0] = [-MU, MU]
                    .iter()
                    .zip(&t)
                    .map(|(m, ti)| -(ti - l).exp() * (x[0] - m) / (SD * SD))
                    .sum();
                l
            },
        )
    }

    fn q0(w_left: f64, sd: f64) -> MixtureProposal {
        MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::isotropic(vec![-MU], sd)),
                Box::new(GaussianProposal::isotropic(vec![MU], sd)),
            ],
            &[w_left, 1.0 - w_left],
        )
        .unwrap()
    }

    /// The independence-MH step leaves `pi` exactly invariant: exact `pi` draws stay
    /// `pi`-distributed after repeated steps, for a well-matched *and* for a deliberately
    /// mismatched `q0` (wrong mode weights and scale), while jumping between modes.
    #[test]
    fn global_q0_imh_step_preserves_pi_and_jumps_modes() {
        let t = bimodal();
        let n = 40_000u64;
        // (q0 left weight, q0 scale, min acceptance, min cross-mode fraction).
        for (wl, sd, acc_min, sw_min) in [(0.5, 0.8, 0.2, 0.1), (0.9, 1.6, 0.05, 0.03)] {
            let q = q0(wl, sd);
            let (mut xs, mut switches, mut accepted) = (Vec::new(), 0usize, 0usize);
            for i in 0..n {
                let mut r =
                    sampling::stream(11, PhaseDomain::Production, i, StreamTag::Proposal, 0);
                // Exact draw from pi.
                let right = r.uniform_f64() < W_RIGHT;
                let mut x = vec![
                    if right { MU } else { -MU } + SD * sampling::std_normal_vec(&mut r, 1)[0],
                ];
                let mut g = vec![0.0];
                let mut lp = t.log_density_grad(&x, &mut g);
                let start = x[0] > 0.0;
                for _ in 0..3 {
                    accepted +=
                        usize::from(global_q0_imh_step(&t, &q, &mut x, &mut lp, &mut g, &mut r));
                }
                assert!(
                    (lp - t.log_density(&x)).abs() < 1e-12,
                    "cached ln pi stays exact"
                );
                switches += usize::from((x[0] > 0.0) != start);
                xs.push(x[0]);
            }
            let nf = n as f64;
            let frac = xs.iter().filter(|x| **x > 0.0).count() as f64 / nf;
            let se_frac = (W_RIGHT * (1.0 - W_RIGHT) / nf).sqrt();
            assert!(
                (frac - W_RIGHT).abs() < 5.0 * se_frac,
                "q0 {wl}/{sd}: mode mass {frac}"
            );
            // E[x] = (2 W - 1) mu, Var[x] = sd^2 + 4 mu^2 W (1 - W).
            let ex = (2.0 * W_RIGHT - 1.0) * MU;
            let var = SD * SD + 4.0 * MU * MU * W_RIGHT * (1.0 - W_RIGHT);
            assert!(
                (mean(&xs) - ex).abs() < 5.0 * (var / nf).sqrt(),
                "q0 {wl}/{sd}: mean"
            );
            let m2 = xs.iter().map(|x| x * x).sum::<f64>() / nf;
            assert!(
                (m2 - (var + ex * ex)).abs() < 0.1,
                "q0 {wl}/{sd}: second moment {m2}"
            );
            assert!(
                accepted as f64 > acc_min * 3.0 * nf,
                "q0 {wl}/{sd}: acceptance"
            );
            assert!(
                switches as f64 > sw_min * nf,
                "q0 {wl}/{sd}: cross-mode moves {switches}"
            );
        }
    }

    fn cfg(kernel: StationaryKernel) -> StationaryConfig {
        StationaryConfig {
            kernel,
            use_mams: false,
            chains: 4,
            superchains: 2,
            n_req: 400,
            n_warmup: 150,
            batch_draws: 200,
            max_evals: 400_000,
            seed: 7,
            init_metric: None,
            alpha: 0.05,
            asis_blocks: Vec::new(),
            high_curvature: false,
        }
    }

    /// Chains started in the left mode stay trapped under pure local HMC/NUTS; with the
    /// global `q0` move they visit both modes in the right proportion.
    #[test]
    fn global_q0_move_unlocks_cross_mode_mixing() {
        let t = bimodal();
        let q = q0(0.5, 0.8);
        let inits = vec![vec![-MU], vec![-MU + 0.3]];
        for kernel in [StationaryKernel::Chees, StationaryKernel::PooledNuts] {
            let c = cfg(kernel);
            let local = run_stationary(&t, &inits, &c).unwrap();
            let right = |o: &super::StationaryOutput| {
                let all = o.pooled();
                all.iter().filter(|x| x[0] > 0.0).count() as f64 / all.len() as f64
            };
            assert_eq!(
                right(&local),
                0.0,
                "{kernel:?}: local kernel crossed the barrier"
            );
            assert_eq!(local.imh_proposed, 0);
            let global =
                run_stationary_with_global_q0(&t, &inits, &c, None, Some(GlobalQ0::new(&q)))
                    .unwrap();
            let f = right(&global);
            assert!((f - W_RIGHT).abs() < 0.1, "{kernel:?}: mode mass {f}");
            assert!(global.imh_accepted > 0 && global.imh_proposed >= global.imh_accepted);
            assert!(global.converged, "{kernel:?}: {:?}", global.convergence);
        }
        // Wrong-dimensional q0 is rejected up front.
        let q2 = GaussianProposal::isotropic(vec![0.0, 0.0], 1.0);
        assert!(
            run_stationary_with_global_q0(
                &t,
                &inits,
                &cfg(StationaryKernel::Chees),
                None,
                Some(GlobalQ0::new(&q2))
            )
            .is_err()
        );
        assert_eq!(q2.dim(), 2);
    }

    /// Every supplied init seeds its own superchain (no silent cap at `superchains`), and the
    /// classic pairing is unchanged when there are no more inits than superchains.
    #[test]
    fn superchains_cover_every_init() {
        assert_eq!(superchain_map(8, 2, 2), vec![0, 0, 1, 1, 0, 0, 1, 1]);
        assert_eq!(superchain_map(8, 2, 4), vec![0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!(superchain_map(4, 2, 4), vec![0, 1, 2, 3]);
        assert_eq!(superchain_map(4, 2, 9), vec![0, 1, 2, 3]);
        let t = bimodal();
        let inits = vec![vec![-MU], vec![-MU + 0.2], vec![MU], vec![MU - 0.2]];
        let mut c = cfg(StationaryKernel::Chees);
        c.chains = 8;
        let out = run_stationary(&t, &inits, &c).unwrap();
        assert_eq!(out.superchain_of, vec![0, 0, 1, 1, 2, 2, 3, 3]);
        // Superchains 2 and 3 start (and stay) in the right mode.
        for (ch, &k) in out.chains.iter().zip(&out.superchain_of) {
            let right = ch.iter().filter(|x| x[0] > 0.0).count();
            assert_eq!(right == ch.len(), k >= 2, "superchain {k}");
        }
    }

    /// Pooled NUTS global-q0 schedule must advance continuously across production batches
    /// rather than resetting at each batch boundary.
    #[test]
    fn pooled_nuts_global_q0_period_spans_batches() {
        let t = bimodal();
        let q = q0(0.5, 0.8);
        let mut c = cfg(StationaryKernel::PooledNuts);
        c.chains = 4;
        c.batch_draws = 10;
        c.n_req = 10_000;
        c.max_evals = 2_500;
        let period = 7usize;
        let inits = vec![vec![-MU], vec![MU]];
        let out =
            run_stationary_with_global_q0(&t, &inits, &c, None, Some(GlobalQ0 { q0: &q, period }))
                .unwrap();
        let draws_per_chain = out.chains[0].len() as u64;
        assert!(
            draws_per_chain >= 20,
            "expected >= 2 batches, got {draws_per_chain} draws/chain"
        );
        let expected_per_chain = (0..draws_per_chain)
            .filter(|&s| s.is_multiple_of(period as u64))
            .count() as u64;
        assert_eq!(
            out.imh_proposed,
            expected_per_chain * c.chains as u64,
            "imh_proposed mismatch across batches (draws_per_chain={draws_per_chain})"
        );
    }

    /// `pooled()` interleaves round-robin across chains so any prefix covers all chains.
    #[test]
    fn pooled_interleaves_round_robin_across_chains() {
        let mut out = super::empty_output(
            StationaryKernel::PooledNuts,
            false,
            vec![
                vec![vec![0.0], vec![1.0], vec![2.0]],
                vec![vec![10.0], vec![11.0]],
                vec![vec![20.0], vec![21.0], vec![22.0]],
            ],
        );
        out.superchain_of = vec![0, 1, 2];
        assert_eq!(
            out.pooled(),
            vec![
                vec![0.0],
                vec![10.0],
                vec![20.0],
                vec![1.0],
                vec![11.0],
                vec![21.0],
                vec![2.0],
                vec![22.0],
            ]
        );
    }

    #[test]
    fn affine_mode_teleport_is_exact_involution() {
        // Non-diagonal Cholesky factors with different scales.
        let g0 = GaussianProposal::from_chol(vec![-2.0, 1.0], vec![0.2, 0.0, 0.1, 0.3]);
        let g1 = GaussianProposal::from_chol(vec![3.0, -1.5], vec![1.5, 0.0, -0.7, 0.9]);
        let x = vec![-1.85, 1.25];
        let y = g1.unwhiten(&g0.whiten(&x));
        let x_back = g0.unwhiten(&g1.whiten(&y));
        for (a, b) in x.iter().zip(&x_back) {
            assert!((a - b).abs() < 1e-12, "involution mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn affine_mode_teleport_preserves_pi_with_asymmetric_scales() {
        // 2D spike-and-slab: 0.3 N([-4, -4], 0.05^2 I) + 0.7 N([4, 4], 1.0^2 I)
        // Determinant ratio |det L_1| / |det L_0| = 400.
        let (mu0, sd0, w0): (f64, f64, f64) = (-4.0, 0.05, 0.3);
        let (mu1, sd1, w1): (f64, f64, f64) = (4.0, 1.0, 0.7);
        let terms = |x: &[f64]| {
            let q0_val = w0.ln()
                - f64::midpoint(((x[0] - mu0) / sd0).powi(2), ((x[1] - mu0) / sd0).powi(2))
                - 2.0 * sd0.ln()
                - 2.0 * HALF_LN_2PI;
            let q1_val = w1.ln()
                - f64::midpoint(((x[0] - mu1) / sd1).powi(2), ((x[1] - mu1) / sd1).powi(2))
                - 2.0 * sd1.ln()
                - 2.0 * HALF_LN_2PI;
            [q0_val, q1_val]
        };
        let t = FnTarget::new(
            2,
            move |x: &[f64]| logsumexp(&terms(x)),
            move |x: &[f64], g: &mut [f64]| {
                let ts = terms(x);
                let l = logsumexp(&ts);
                let r0 = (ts[0] - l).exp();
                let r1 = (ts[1] - l).exp();
                for j in 0..2 {
                    g[j] = -r0 * (x[j] - mu0) / (sd0 * sd0) - r1 * (x[j] - mu1) / (sd1 * sd1);
                }
                l
            },
        );
        let q = MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::isotropic(vec![mu0, mu0], sd0)),
                Box::new(GaussianProposal::isotropic(vec![mu1, mu1], sd1)),
            ],
            &[w0, w1],
        )
        .unwrap();
        let basins = q.basin_charts();
        assert_eq!(basins.len(), 2);

        let n = 20_000u64;
        let (mut xs, mut switches, mut accepted) = (Vec::new(), 0usize, 0usize);
        for i in 0..n {
            let mut r = sampling::stream(29, PhaseDomain::Production, i, StreamTag::Proposal, 0);
            let right = r.uniform_f64() < w1;
            let z = sampling::std_normal_vec(&mut r, 2);
            let (m, s) = if right { (mu1, sd1) } else { (mu0, sd0) };
            let mut x = vec![m + s * z[0], m + s * z[1]];
            let mut g = vec![0.0; 2];
            let mut lp = t.log_density_grad(&x, &mut g);
            let start = x[0] > 0.0;
            for _ in 0..3 {
                accepted += usize::from(affine_mode_teleport_step(
                    &t, &basins, &mut x, &mut lp, &mut g, &mut r,
                ));
            }
            assert!(
                (lp - t.log_density(&x)).abs() < 1e-11,
                "cached ln pi stays exact"
            );
            switches += usize::from((x[0] > 0.0) != start);
            xs.push(x[0]);
        }
        let nf = n as f64;
        let frac = xs.iter().filter(|x| **x > 0.0).count() as f64 / nf;
        let se_frac = (w1 * w0 / nf).sqrt();
        assert!(
            (frac - w1).abs() < 5.0 * se_frac,
            "mode mass {frac} vs {w1}"
        );
        let ex = w0 * mu0 + w1 * mu1;
        let ex2 = w0 * (mu0 * mu0 + sd0 * sd0) + w1 * (mu1 * mu1 + sd1 * sd1);
        let var = ex2 - ex * ex;
        assert!(
            (mean(&xs) - ex).abs() < 5.0 * (var / nf).sqrt(),
            "mean {} vs {ex}",
            mean(&xs)
        );
        // With exact Jacobian and matched scales, theoretical acceptance is 2 * min(w0, w1) = 0.60.
        let acc_rate = accepted as f64 / (3.0 * nf);
        assert!(
            (acc_rate - 2.0 * w0).abs() < 0.02,
            "expected acceptance near {}, got {acc_rate}",
            2.0 * w0
        );
        assert!(
            switches as f64 > 0.25 * nf,
            "expected frequent cross-mode jumps, got {switches}"
        );
    }

    #[test]
    fn informed_target_mode_dist_is_barker_locally_balanced() {
        use super::{barker_g_log, informed_target_mode_dist};
        // Barker scaling identity in log form: g(r) = r * g(1/r).
        for log_r in [-3.0_f64, -0.7, 0.0, 0.4, 2.5] {
            let lhs = barker_g_log(log_r).exp();
            let rhs = log_r.exp() * barker_g_log(-log_r).exp();
            assert!(
                (lhs - rhs).abs() < 1e-12,
                "g scaling at {log_r}: {lhs} vs {rhs}"
            );
        }
        // Three basins, unequal weights/scales; x at basin 0's centre transports to
        // each other centre, where pi_hat is dominated by that basin's own peak.
        let basins3: Vec<(GaussianProposal, f64)> = vec![
            (GaussianProposal::isotropic(vec![-4.0], 0.3), 0.2),
            (GaussianProposal::isotropic(vec![0.0], 1.0), 0.3),
            (GaussianProposal::isotropic(vec![5.0], 2.0), 0.5),
        ];
        let refs: Vec<(&GaussianProposal, f64)> = basins3.iter().map(|(g, w)| (g, *w)).collect();
        let x = [-4.0_f64];
        let p = informed_target_mode_dist(&refs, 0, &x);
        assert_eq!(p[0], 0.0);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{p:?}");
        // Independent recomputation of g(r_j) ordering: pi_hat(c_j)/sd_j peaks give
        // r_1 = pi_hat(0)*1/(pi_hat(-4)*0.3), r_2 = pi_hat(5)*2/(pi_hat(-4)*0.3).
        let pi_hat = |z: f64| {
            logsumexp(
                &refs
                    .iter()
                    .map(|(g, w)| w.ln() + g.log_prob(&[z]))
                    .collect::<Vec<_>>(),
            )
        };
        let r = |j: usize, sdj: f64| {
            (pi_hat(refs[j].0.mean[0]) + sdj.ln() - pi_hat(-4.0) - refs[0].0.log_det_half()).exp()
        };
        let (r1, r2) = (r(1, 1.0), r(2, 2.0));
        assert_eq!(p[1] > p[2], r1 > r2, "r1 {r1} r2 {r2} p {p:?}");
        assert_eq!(p[1] < p[2], r1 < r2, "r1 {r1} r2 {r2} p {p:?}");
    }

    #[test]
    fn barker_teleport_preserves_pi_on_asymmetric_three_basin_target() {
        use crate::num::{logsumexp, mean};
        use crate::target::FnTarget;
        // 1D three-basin mixture, w = (0.2, 0.3, 0.5), scales (0.3, 1, 2),
        // centres (-4, 0, 5); the teleport surrogate pi_hat equals pi exactly, but
        // the informed choice law is genuinely x-dependent (source/target dependent).
        let (mus, sds, ws) = (
            [-4.0_f64, 0.0, 5.0],
            [0.3_f64, 1.0, 2.0],
            [0.2_f64, 0.3, 0.5],
        );
        let terms = |x: &[f64]| {
            (0..3)
                .map(|k| ws[k].ln() + GaussianProposal::isotropic(vec![mus[k]], sds[k]).log_prob(x))
                .collect::<Vec<_>>()
        };
        let t = FnTarget::new(
            1,
            move |x: &[f64]| logsumexp(&terms(x)),
            move |x: &[f64], g: &mut [f64]| {
                let ts = terms(x);
                let l = logsumexp(&ts);
                g[0] = (0..3)
                    .map(|k| (ts[k] - l).exp() * -(x[0] - mus[k]) / (sds[k] * sds[k]))
                    .sum();
                l
            },
        );
        let q = MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::isotropic(vec![mus[0]], sds[0])),
                Box::new(GaussianProposal::isotropic(vec![mus[1]], sds[1])),
                Box::new(GaussianProposal::isotropic(vec![mus[2]], sds[2])),
            ],
            &ws,
        )
        .unwrap();
        let basins = q.basin_charts();
        assert_eq!(basins.len(), 3);

        let n = 8_000u64;
        let mut xs = Vec::with_capacity(n as usize);
        let mut resp_sum = [0.0_f64; 3];
        let mut accepted = 0usize;
        for i in 0..n {
            let mut r = sampling::stream(31, PhaseDomain::Production, i, StreamTag::Proposal, 0);
            let u = r.uniform_f64();
            let k = if u < ws[0] {
                0
            } else if u < ws[0] + ws[1] {
                1
            } else {
                2
            };
            let mut x = vec![mus[k] + sds[k] * r.normal_f64()];
            let mut g = vec![0.0; 1];
            let mut lp = t.log_density_grad(&x, &mut g);
            for _ in 0..4 {
                accepted += usize::from(affine_mode_teleport_step(
                    &t, &basins, &mut x, &mut lp, &mut g, &mut r,
                ));
            }
            assert!((lp - t.log_density(&x)).abs() < 1e-11);
            // Rao-Blackwellized basin mass: E_pi[resp_k(X)] = w_k exactly.
            let ts = terms(&x);
            let l = logsumexp(&ts);
            for k in 0..3 {
                resp_sum[k] += (ts[k] - l).exp();
            }
            xs.push(x[0]);
        }
        let nf = n as f64;
        for (k, &wk) in ws.iter().enumerate() {
            let frac = resp_sum[k] / nf;
            let se = (wk * (1.0 - wk) / nf).sqrt();
            assert!(
                (frac - wk).abs() < 6.0 * se + 0.01,
                "basin {k} mass {frac} vs {wk} (se {se})"
            );
        }
        let true_mean: f64 = (0..3).map(|k| ws[k] * mus[k]).sum();
        let true_e2: f64 = (0..3)
            .map(|k| ws[k] * (sds[k] * sds[k] + mus[k] * mus[k]))
            .sum();
        let true_var = true_e2 - true_mean * true_mean;
        assert!(
            (mean(&xs) - true_mean).abs() < 6.0 * (true_var / nf).sqrt(),
            "mean {} vs {true_mean}",
            mean(&xs)
        );
        assert!(accepted as f64 > 0.1 * 4.0 * nf, "teleports should fire");
    }

    #[test]
    fn dense_metric_is_preserved_in_low_rank_diag_for_small_and_large_d() {
        use super::metric_to_low_rank_diag;
        use crate::tce::hmc::Metric;

        // d = 3 (<= 12): exact SpdBlock preservation of M^{-1} = L L^T.
        let l3 = vec![
            1.2, 0.0, 0.0, //
            0.7, 0.9, 0.0, //
            -0.4, 0.5, 1.1,
        ];
        let m3 = Metric::Dense(l3.clone());
        let lr3 = metric_to_low_rank_diag(&m3, 3).unwrap();
        assert_eq!(lr3.num_blocks(), 1);
        let p = [1.0, -0.5, 0.25];
        let mut out_lr = [0.0; 3];
        lr3.apply_inv_mass(&p, &mut out_lr);
        let out_m3 = m3.velocity(&p);
        for (a, b) in out_lr.iter().zip(&out_m3) {
            assert!((a - b).abs() < 1e-10, "3D dense mismatch: {a} vs {b}");
        }

        // d = 16 (> 12): spectral low-rank preservation of correlated covariance.
        let d = 16;
        let mut l16 = vec![0.0; d * d];
        for i in 0..d {
            l16[i * d + i] = 1.0;
            if i > 0 {
                l16[i * d] = 0.6;
            }
        }
        let m16 = Metric::Dense(l16);
        let lr16 = metric_to_low_rank_diag(&m16, d).unwrap();
        assert!(
            !lr16.is_diagonal(),
            "d=16 correlated metric should retain low-rank directions"
        );
        assert!(lr16.rank() > 0);

        // 16D equicorrelation (rho = 0.9): all-ones vector is an eigenvector with
        // eigenvalue (1 - rho) + d * rho = 0.1 + 16 * 0.9 = 14.5.
        let rho = 0.9_f64;
        let mut eq16 = vec![rho; d * d];
        for i in 0..d {
            eq16[i * d + i] = 1.0;
        }
        crate::linalg::cholesky(&mut eq16, d).unwrap();
        let m_eq16 = Metric::Dense(eq16);
        let lr_eq16 = metric_to_low_rank_diag(&m_eq16, d).unwrap();
        let ones = vec![1.0_f64; d];
        let mut out_eq = vec![0.0_f64; d];
        lr_eq16.apply_inv_mass(&ones, &mut out_eq);
        for (i, &val) in out_eq.iter().enumerate() {
            assert!(
                (val - 14.5).abs() < 1e-4,
                "16D equicorrelation coord {i}: expected ~14.5, got {val}"
            );
        }
    }

    #[test]
    fn pmr_curved_ridges_and_unimodal_gaussian_check() {
        use crate::laws::StationaryKernel;
        use crate::num::bulk_ess;
        use crate::target::FnTarget;

        // 1. Isotropic 4D Gaussian: PMR estimate should be ~0 and not hurt ESS/eval.
        let gauss = FnTarget::new(
            4,
            |x| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x, g| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let inits_g = vec![vec![0.5, -0.5, 0.3, -0.3]; 8];
        let cfg_g = StationaryConfig {
            kernel: StationaryKernel::Chees,
            use_mams: false,
            chains: 8,
            superchains: 4,
            n_req: 200,
            n_warmup: 80,
            batch_draws: 100,
            max_evals: 40_000,
            seed: 101,
            init_metric: None,
            alpha: 0.05,
            asis_blocks: Vec::new(),
            high_curvature: false,
        };
        let out_g = run_stationary(&gauss, &inits_g, &cfg_g).unwrap();
        assert!(out_g.converged, "Gaussian ChEES must converge");
        let g_ess_per_eval = out_g.convergence.ess_bulk / out_g.n_evals as f64;
        assert!(
            g_ess_per_eval > 0.01,
            "Gaussian ESS/eval too low: {g_ess_per_eval}"
        );

        // 2. Curved ridges: banana, squiggle, donut, two_moons
        let banana = FnTarget::new(
            2,
            |x| {
                let r = x[1] - x[0] * x[0];
                -0.5 * x[0] * x[0] - 10.0 * r * r
            },
            |x, g| {
                let r = x[1] - x[0] * x[0];
                g[0] = -x[0] + 40.0 * r * x[0];
                g[1] = -20.0 * r;
                -0.5 * x[0] * x[0] - 10.0 * r * r
            },
        );
        let squiggle = FnTarget::new(
            2,
            |x| {
                let r = x[1] - (2.0 * x[0]).sin();
                -0.5 * x[0] * x[0] - 12.5 * r * r
            },
            |x, g| {
                let r = x[1] - (2.0 * x[0]).sin();
                g[0] = -x[0] + 25.0 * r * 2.0 * (2.0 * x[0]).cos();
                g[1] = -25.0 * r;
                -0.5 * x[0] * x[0] - 12.5 * r * r
            },
        );
        let donut = FnTarget::new(
            2,
            |x| {
                let rad = (x[0] * x[0] + x[1] * x[1]).sqrt();
                -12.5 * (rad - 3.0).powi(2)
            },
            |x, g| {
                let rad = (x[0] * x[0] + x[1] * x[1]).sqrt().max(1e-12);
                let c = -25.0 * (rad - 3.0) / rad;
                g[0] = c * x[0];
                g[1] = c * x[1];
                -12.5 * (rad - 3.0).powi(2)
            },
        );
        let two_moons = FnTarget::new(
            2,
            |x| {
                let rad = (x[0] * x[0] + x[1] * x[1]).sqrt();
                -8.0 * (rad - 2.0).powi(2) - 0.5 * ((x[0].abs() - 1.5) / 0.8).powi(2)
            },
            |x, g| {
                let rad = (x[0] * x[0] + x[1] * x[1]).sqrt().max(1e-12);
                let c = -16.0 * (rad - 2.0) / rad;
                let sgn = if x[0] >= 0.0 { 1.0 } else { -1.0 };
                g[0] = c * x[0] - sgn * (x[0].abs() - 1.5) / (0.8 * 0.8);
                g[1] = c * x[1];
                -8.0 * (rad - 2.0).powi(2) - 0.5 * ((x[0].abs() - 1.5) / 0.8).powi(2)
            },
        );
        for (name, tgt, init) in [
            ("banana", &banana as &dyn Target, vec![0.2, 0.04]),
            ("squiggle", &squiggle as &dyn Target, vec![0.2, 0.4]),
            ("donut", &donut as &dyn Target, vec![3.0, 0.0]),
            ("two_moons", &two_moons as &dyn Target, vec![1.5, 1.3]),
        ] {
            let inits = vec![init; 8];
            let cfg = StationaryConfig {
                kernel: StationaryKernel::Chees,
                use_mams: false,
                chains: 8,
                superchains: 4,
                n_req: 150,
                n_warmup: 80,
                batch_draws: 100,
                max_evals: 80_000,
                seed: 202,
                init_metric: None,
                alpha: 0.05,
                asis_blocks: Vec::new(),
                high_curvature: false,
            };
            let out = run_stationary(tgt, &inits, &cfg).unwrap();
            let ess0 = bulk_ess(
                &out.chains
                    .iter()
                    .map(|c| c.iter().map(|x| x[0]).collect())
                    .collect::<Vec<_>>(),
            );
            assert!(
                ess0 >= 15.0,
                "{name}: expected bulk ESS >= 15, got {ess0} (evals={})",
                out.n_evals
            );
        }
    }

    #[test]
    fn trap_monitor_distinguishes_unimodal_drift_from_separated_modes() {
        use super::{Convergence, TrapMonitor};

        // Unimodal curved manifold (e.g. banana): superchains agree (nested_rhat <= 1.25)
        // while slow within-chain traversal inflates within_rhat and split_rhat. Must never
        // falsely trip the trapped-mode early stop.
        let mut unimodal = TrapMonitor::default();
        let slow_unimodal = Convergence {
            nested_rhat: 1.12,
            split_rhat: 1.32,
            ess_bulk: 12.0,
            rhat_target: 1.01,
            within_rhat: 1.77,
            within_ess: 180.0,
        };
        for batch in 1..=8 {
            assert!(
                !unimodal.update(&slow_unimodal, 100, batch * 50),
                "false trap on batch {batch}"
            );
        }

        // Strict mode trap: chains mixed within themselves while nested_rhat plateaus > 1.25.
        let mut strict = TrapMonitor::default();
        let strict_trap = Convergence {
            nested_rhat: 2.1,
            split_rhat: 2.1,
            ess_bulk: 5.0,
            rhat_target: 1.01,
            within_rhat: 1.02,
            within_ess: 200.0,
        };
        assert!(!strict.update(&strict_trap, 100, 50));
        assert!(!strict.update(&strict_trap, 100, 100));
        assert!(strict.update(&strict_trap, 100, 150));

        // Metastable / rare-tunneling trap: a single jump inflates within_rhat, yet
        // across-superchain nested_rhat stays stalled > 1.25 across 4 batches.
        let mut metastable = TrapMonitor::default();
        let rare_jump = Convergence {
            nested_rhat: 1.8,
            split_rhat: 1.9,
            ess_bulk: 8.0,
            rhat_target: 1.01,
            within_rhat: 1.4,
            within_ess: 40.0,
        };
        for batch in 1..=4 {
            assert!(!metastable.update(&rare_jump, 100, batch * 50));
        }
        assert!(metastable.update(&rare_jump, 100, 250));
    }
}

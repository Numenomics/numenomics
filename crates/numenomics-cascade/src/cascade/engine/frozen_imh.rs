//! Frozen Student-`t` Independence-MH admission probe, thinning calibration, and production
//! sampler (`CascadeKernel::FrozenStudentImh`).

use numenomics_core::rng::PhaseDomain;
use numenomics_core::simd;

use super::config::{CascadeConfig, CascadeKernel};
use super::coordinate_symmetry::CoordinateSymmetry;
use super::diagnostics::CascadeDiagnostics;
use super::routing::mode_fixed_at_origin;
use super::scout::{self, DiscoveredBasin, keeps_basin_for_unfold, with_all_copies};
use crate::cascade::heavy_tail_probe::{
    probe_affine_radial_score, probe_affine_radial_score_at_radius,
};
use crate::cascade::multichart_tail::{
    ChartScale, DEFAULT_SKEW_FIT_EPS, DEFAULT_SKEW_TILT_DELTA, DEFAULT_SKEW_TILT_GAMMA,
    MAX_SKEW_FIT_DIM, StudentTComponent, StudentTMixture, fit_skew_cubic_tilt,
};
use crate::cascade::plan::{BudgetedTarget, Deadline, EvalBudget, LocalBudgetGuard, Stopwatch};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::{EvalCounter, Target};

/// Frozen Student-`t` IMH proposal and held-out pilot diagnostics admitted by
/// [`try_admit_frozen_student_imh`].
pub(super) struct FrozenImhPlan {
    pub(super) proposal: StudentTMixture,
    /// Per-mode Student-`t` Cholesky factors scaled by `2.38 / sqrt(d)` for state-independent
    /// mixture RWMH rescue steps.
    pub(super) rescue_chols: Vec<Vec<f64>>,
    /// Normalized mixture weights corresponding to `rescue_chols`.
    pub(super) rescue_weights: Vec<f64>,
    /// Fallback center if initial draws are non-finite.
    pub(super) fallback_center: Vec<f64>,
    pub(super) nu_hat: f64,
    pub(super) nu_cons: f64,
    pub(super) pilot_rel_ess: f64,
    pub(super) pilot_imh_accept: f64,
    pub(super) pilot_max_lw_excess: f64,
    pub(super) pilot_k_hat: f64,
    /// `true` iff the admitted proposal uses a Wang–Boyer–Genton 3rd-order [`SkewCubicTilt`].
    pub(super) skew_tilted: bool,
}

/// Maximum number of surviving basins individually probed by [`probe_affine_radial_score`].
const FROZEN_IMH_MAX_PROBED_BASINS: usize = 8;
/// Maximum normalized far-field gradient residual `||L^T (grad_pi - grad_q)|| / ||L^T grad_q||`
/// admitted for [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_MAX_GRAD_RESIDUAL: f64 = 0.25;
/// Maximum held-out pilot Pareto `k_hat` admitted for [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_MAX_PILOT_KHAT: f64 = 0.50;
/// Maximum held-out pilot max-to-mean weight ratio `max_w / mean_w` admitted for
/// [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_MAX_PILOT_W_RATIO: f64 = 5.0;
/// Held-out pilot size for admitting [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_PILOT_DRAWS: usize = 96;
/// Minimum held-out pilot IMH transitions required for admission (`16 - 1`).
const FROZEN_IMH_MIN_PILOT_TRIALS: u32 = 15;
/// Minimum cold IMH acceptance rate on the held-out pilot in milli-units (`700` = `0.70`).
const FROZEN_IMH_MIN_ACCEPT_MILLI: u32 = 700;
/// Minimum held-out relative ESS to admit `FrozenStudentImh`.
const FROZEN_IMH_MIN_REL_ESS: f64 = 0.35;
/// Fixed, state-independent stride for lightweight pi-invariant RWMH local rescue steps.
const FROZEN_IMH_RESCUE_STRIDE: usize = 16;
/// Maximum dimension for extending `FrozenStudentImh` to clean light-tailed multimodal mixtures.
const FROZEN_IMH_LIGHT_TAIL_MAX_DIM: usize = 16;
/// High degrees of freedom (`nu = 30.0`, near-Gaussian with safe polynomial tail dominance) used
/// for clean light-tailed multimodal mixture proposals.
const FROZEN_IMH_LIGHT_TAIL_NU: f64 = 30.0;
/// Base degrees of freedom (`nu = 5.0`, matching `harlequin#86`) used for light-tailed skewed
/// unimodal Skew-`t` Edgeworth proposals with exact 2nd-order mode curvature matching and
/// polynomial tail dominance over exponential/super-exponential tails.
const FROZEN_IMH_SKEW_LIGHT_TAIL_NU: f64 = 5.0;
/// Minimum antipodal log-density asymmetry `|log pi(m + L u) - log pi(m - L u)|` (in nats)
/// required to attempt Skew-`t` Edgeworth on a unimodal light-tailed target.
const FROZEN_IMH_SKEW_MIN_ASYM_NATS: f64 = 0.05;
/// Symmetric pilot thresholds above which the symmetric Student-`t` proposal is already
/// near-optimal and Skew-`t` Edgeworth skips fitting with zero extra evaluations.
const FROZEN_IMH_SKEW_NEAR_OPT_ESS: f64 = 0.85;
const FROZEN_IMH_SKEW_NEAR_OPT_KHAT: f64 = 0.35;
const FROZEN_IMH_SKEW_NEAR_OPT_ACCEPT: f64 = 0.85;
/// Minimum relative held-out ESS improvement multiplier required to adopt Skew-`t` Edgeworth
/// over an already-admitted symmetric Student-`t` proposal (`1.05` = +5%).
const FROZEN_IMH_SKEW_MIN_ESS_GAIN: f64 = 1.05;
/// Maximum whitened gradient residual `||L^T (grad_pi - grad_q_skew)|| / ||L^T grad_q_skew||`
/// admitted for tilted Skew-`t` proposals at mid-field shell `r = 1.0` (`<= 0.37` on skewed
/// log-Gamma / Skew-Normal; `>= 1.02` on funnel / curved banana traps).
const FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R1: f64 = 0.75;
/// Maximum whitened gradient residual admitted for tilted Skew-`t` proposals at mid-field shell
/// `r = 1.5` (`<= 0.88` on skewed log-Gamma / Skew-Normal; `>= 4.17` on funnel / banana traps).
const FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R15: f64 = 1.25;
/// Maximum gradient evaluations spent by [`passes_skew_midfield_grad_check`] (`2 * min(d, 4) + 8`).
const FROZEN_IMH_SKEW_MIDFIELD_MAX_EVALS: usize = 16;

/// Held-out pilot diagnostics for a candidate [`StudentTMixture`] proposal.
pub(super) struct PilotMetrics {
    pub(super) rel_ess: f64,
    pub(super) imh_accept: f64,
    pub(super) max_lw_excess: f64,
    pub(super) k_hat: f64,
    pub(super) admitted: bool,
    pub(super) all_finite: bool,
}

/// Compute the exact local inverse-Hessian lower Cholesky factor `L` (`L L^T = (-H)^{-1}`) at
/// `mode` via fine central gradient differences (`2 * d` grad evals). Used for light-tailed
/// Skew-`t` Edgeworth proposals where `scout`'s bulk secant Hessian (`H = 0.5 * scale`) is biased
/// by strong skewness.
fn exact_mode_laplace_chol(
    target: &BudgetedTarget<'_>,
    mode: &[f64],
    diag_scale: &[f64],
) -> Option<Vec<f64>> {
    let d = mode.len();
    if d == 0 || diag_scale.len() != d {
        return None;
    }
    let mut x = mode.to_vec();
    let mut gp = vec![0.0_f64; d];
    let mut gm = vec![0.0_f64; d];
    let mut neg_h = vec![0.0_f64; d * d];
    for j in 0..d {
        let step = (1e-4 * diag_scale[j].abs().max(1e-3)).clamp(1e-7, 1e-2);
        x[j] = mode[j] + step;
        let lp_p = target.log_density_grad(&x, &mut gp);
        if target.exhausted() || !lp_p.is_finite() || gp.iter().any(|v| !v.is_finite()) {
            return None;
        }
        x[j] = mode[j] - step;
        let lp_m = target.log_density_grad(&x, &mut gm);
        x[j] = mode[j];
        if target.exhausted() || !lp_m.is_finite() || gm.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let inv_2h = 0.5 / step;
        for i in 0..d {
            let col_ij = -(gp[i] - gm[i]) * inv_2h;
            neg_h[i * d + j] += 0.5 * col_ij;
            neg_h[j * d + i] += 0.5 * col_ij;
        }
    }
    if neg_h.iter().any(|v| !v.is_finite()) {
        return None;
    }
    numenomics_ir::linalg::cholesky_f64(&mut neg_h, d).ok()?;
    let mut cov = crate::linalg::chol_inverse(&neg_h, d);
    if cov.iter().any(|v| !v.is_finite()) {
        return None;
    }
    numenomics_ir::linalg::cholesky_f64(&mut cov, d).ok()?;
    Some(cov)
}

/// Run a cheap antipodal log-density asymmetry prescreen (`x = center +/- r * L u`, 6 scalar
/// `log_density` evals: 1 axis direction at `r = 1.5` plus 2 random unit directions at typical-set
/// radius `r = sqrt(d).max(1.5)`) to filter out symmetric targets before fitting a cubic skewness
/// tensor.
fn has_antipodal_asymmetry(
    target: &BudgetedTarget<'_>,
    center: &[f64],
    chol: &[f64],
    seed: u64,
    stream_id: u64,
) -> bool {
    let d = center.len();
    let mut asym_rng =
        sampling::stream(seed, PhaseDomain::Pilot, stream_id, StreamTag::Proposal, 0);
    let r_rand = (d as f64).sqrt().max(1.5);
    let mut max_asym = 0.0_f64;

    let check_dir = |unit: &[f64], radius: f64| -> Option<f64> {
        let dir = crate::linalg::mul_lower(chol, d, unit);
        let x_pos: Vec<f64> = center
            .iter()
            .zip(&dir)
            .map(|(m, v)| m + radius * v)
            .collect();
        let x_neg: Vec<f64> = center
            .iter()
            .zip(&dir)
            .map(|(m, v)| m - radius * v)
            .collect();
        let lp_pos = target.log_density(&x_pos);
        let lp_neg = target.log_density(&x_neg);
        if target.exhausted() || !lp_pos.is_finite() || !lp_neg.is_finite() {
            return None;
        }
        Some((lp_pos - lp_neg).abs())
    };

    // 1. Coordinate axis `e_0` at `r = 1.5` (immune to cross-coordinate sign cancellation in i.i.d.
    //    skewed targets).
    let mut e0 = vec![0.0_f64; d];
    e0[0] = 1.0;
    let Some(a0) = check_dir(&e0, 1.5) else {
        return false;
    };
    max_asym = max_asym.max(a0);

    // 2. Two random unit directions at typical-set radius `sqrt(d).max(1.5)` to catch off-axis /
    //    cross-term skewness without `d^{-3/2}` radial shrinkage.
    for _ in 0..2 {
        let u = sampling::std_normal_vec(&mut asym_rng, d);
        let nrm = simd::dot(&u, &u).sqrt();
        if !(nrm.is_finite() && nrm > 0.0) {
            continue;
        }
        let unit: Vec<f64> = u.into_iter().map(|v| v / nrm).collect();
        let Some(a) = check_dir(&unit, r_rand) else {
            return false;
        };
        max_asym = max_asym.max(a);
    }
    !target.exhausted() && max_asym.is_finite() && max_asym >= FROZEN_IMH_SKEW_MIN_ASYM_NATS
}

/// Check far-field whitened gradient residuals `||L^T (grad_pi - grad_q)|| / ||L^T grad_q||`
/// across `check_pts` against `grad_ref`.
fn passes_heavy_tail_grad_residual_gate(
    probe_guard: &BudgetedTarget<'_>,
    grad_ref: &StudentTMixture,
    dom_comp_center: &[f64],
    dom_comp_chol: &[f64],
    check_pts: &[(f64, Vec<f64>)],
    r_far: f64,
    is_multimodal: bool,
) -> bool {
    let d = dom_comp_center.len();
    let mut inner_residuals: Vec<f64> = Vec::with_capacity(check_pts.len());
    let mut max_grad_residual = 0.0_f64;
    let mut valid_pts = 0_usize;
    let mut grad_pi = vec![0.0_f64; d];
    for (radius, unit) in check_pts {
        if probe_guard.exhausted() {
            return false;
        }
        let dir = crate::linalg::mul_lower(dom_comp_chol, d, unit);
        let x: Vec<f64> = dom_comp_center
            .iter()
            .zip(dir)
            .map(|(m, v)| m + radius * v)
            .collect();
        let lp_pi = probe_guard.log_density_grad(&x, &mut grad_pi);
        if probe_guard.exhausted() {
            return false;
        }
        if !lp_pi.is_finite() || grad_pi.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let (lp_q, grad_q) = grad_ref.log_density_grad(&x);
        if !lp_q.is_finite() || grad_q.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let diff: Vec<f64> = grad_pi.iter().zip(&grad_q).map(|(a, b)| a - b).collect();
        let lt_diff = crate::linalg::mul_lower_t(dom_comp_chol, d, &diff);
        let lt_q = crate::linalg::mul_lower_t(dom_comp_chol, d, &grad_q);
        let num = simd::dot(&lt_diff, &lt_diff).sqrt();
        let den = simd::dot(&lt_q, &lt_q).sqrt();
        if !num.is_finite() || !den.is_finite() || den <= 1e-12 {
            continue;
        }
        valid_pts += 1;
        let res = num / den;
        if is_multimodal && *radius <= r_far * 1.01 {
            inner_residuals.push(res);
        } else {
            if res > max_grad_residual {
                max_grad_residual = res;
            }
            if max_grad_residual > FROZEN_IMH_MAX_GRAD_RESIDUAL {
                return false;
            }
        }
    }
    if valid_pts < 4 {
        return false;
    }
    if is_multimodal && !inner_residuals.is_empty() {
        inner_residuals.sort_by(f64::total_cmp);
        let med = inner_residuals[inner_residuals.len() / 2];
        if !med.is_finite() || med > FROZEN_IMH_MAX_GRAD_RESIDUAL {
            return false;
        }
    }
    true
}

/// Mid-field tilted gradient-residual shape check for unimodal Skew-`t` Edgeworth proposals.
///
/// Evaluates `||L^T (grad_pi(x) - grad_q(x))|| / ||L^T grad_q(x)||` at `x = center + r * L u`
/// along `+/- e_k` (`k < min(d, 4)`) and 4 random unit directions at `r = 1.0` (must be
/// `<= FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R1`) plus 4 random unit directions at `r = 1.5` (must be
/// `<= FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R15`). Costs at most `16` gradient evaluations, charged
/// cleanly through `guard`, and rejects curved bananas, funnels, and severely non-elliptical traps
/// before the Skew-`t` pilot runs.
fn passes_skew_midfield_grad_check(
    guard: &BudgetedTarget<'_>,
    tilted_proposal: &StudentTMixture,
    seed: u64,
) -> bool {
    let comp = &tilted_proposal.components()[0];
    let d = comp.center.len();
    let center = &comp.center;
    let chol = &comp.chol;

    let mut rng = sampling::stream(seed, PhaseDomain::Pilot, 91, StreamTag::Proposal, 0);
    let mut rand_dirs: Vec<Vec<f64>> = Vec::with_capacity(4);
    for _ in 0..4 {
        let u = sampling::std_normal_vec(&mut rng, d);
        let nrm = simd::dot(&u, &u).sqrt();
        if nrm.is_finite() && nrm > 1e-12 {
            rand_dirs.push(u.into_iter().map(|v| v / nrm).collect());
        }
    }

    let mut grad_pi = vec![0.0_f64; d];
    let mut valid_pts = 0_usize;
    let mut check_point = |unit: &[f64], radius: f64, max_res: f64| -> bool {
        if guard.exhausted() {
            return false;
        }
        let dir = crate::linalg::mul_lower(chol, d, unit);
        let x: Vec<f64> = center
            .iter()
            .zip(dir)
            .map(|(m, v)| m + radius * v)
            .collect();
        let lp_pi = guard.log_density_grad(&x, &mut grad_pi);
        if guard.exhausted() || !lp_pi.is_finite() || grad_pi.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let (lp_q, grad_q) = tilted_proposal.log_density_grad(&x);
        if !lp_q.is_finite() || grad_q.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let diff: Vec<f64> = grad_pi.iter().zip(&grad_q).map(|(a, b)| a - b).collect();
        let lt_diff = crate::linalg::mul_lower_t(chol, d, &diff);
        let lt_q = crate::linalg::mul_lower_t(chol, d, &grad_q);
        let num = simd::dot(&lt_diff, &lt_diff).sqrt();
        let den = simd::dot(&lt_q, &lt_q).sqrt();
        if !num.is_finite() || !den.is_finite() {
            return false;
        }
        if den <= 1e-12 {
            return num <= 1e-6;
        }
        valid_pts += 1;
        (num / den) <= max_res
    };

    let n_axes = d.min(4);
    for k in 0..n_axes {
        let idx = (k * d) / n_axes;
        let mut e_pos = vec![0.0_f64; d];
        e_pos[idx] = 1.0;
        if !check_point(&e_pos, 1.0, FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R1) {
            return false;
        }
        e_pos[idx] = -1.0;
        if !check_point(&e_pos, 1.0, FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R1) {
            return false;
        }
    }
    for unit in &rand_dirs {
        if !check_point(unit, 1.0, FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R1) {
            return false;
        }
        if !check_point(unit, 1.5, FROZEN_IMH_SKEW_MIDFIELD_MAX_RES_R15) {
            return false;
        }
    }
    valid_pts >= 2
}

/// Evaluate a frozen candidate proposal on `FROZEN_IMH_PILOT_DRAWS` independent draws from
/// `pilot_rng` under `pilot_guard`.
///
/// `allow_flat_tied_khat` MUST be `false` for all symmetric or unvalidated proposals so constant
/// tied log-weights (e.g. a symmetric proposal covering only one mode of a mixture) are never
/// bypassed. It may be `true` ONLY for gradient-validated Skew-`t` Edgeworth proposals whose
/// `O(u^5)` mode-jet match can cluster top weights tightly enough (`max_w_ratio <= 1.5`,
/// `rel_ess >= 0.95`, `imh_accept >= 0.90`) to trigger a scale-invariant GPD `k_hat` singularity.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn eval_frozen_imh_pilot(
    proposal: &StudentTMixture,
    pilot_guard: &BudgetedTarget<'_>,
    pilot_rng: &mut numenomics_core::rng::Substream,
    allow_flat_tied_khat: bool,
) -> Option<PilotMetrics> {
    let d = proposal.components()[0].center.len();
    let mut x_buf = vec![0.0_f64; d];
    let mut lws = Vec::with_capacity(FROZEN_IMH_PILOT_DRAWS);
    let mut all_finite = true;
    for _ in 0..FROZEN_IMH_PILOT_DRAWS {
        let lq = proposal.sample_with_log_density_into(pilot_rng, &mut x_buf);
        let lp = pilot_guard.log_density(&x_buf);
        if !lp.is_finite() || !lq.is_finite() {
            all_finite = false;
            if pilot_guard.exhausted() {
                break;
            }
            continue;
        }
        lws.push(lp - lq);
    }
    if pilot_guard.exhausted() || lws.len() < 16 {
        return None;
    }

    let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_mean_w = numenomics_core::special::log_sum_exp(&lws) - (lws.len() as f64).ln();
    let max_lw_excess = lw_max - log_mean_w;
    let max_w_ratio = max_lw_excess.exp();
    let raw_w: Vec<f64> = lws.iter().map(|lw| (lw - lw_max).exp()).collect();
    let sum_w: f64 = raw_w.iter().sum::<f64>().max(1e-300);
    let sum_w2: f64 = raw_w.iter().map(|w| w * w).sum::<f64>().max(1e-300);
    let rel_ess = (sum_w * sum_w / sum_w2) / (lws.len() as f64);
    let k_hat = if lws.len() >= 25 {
        numenomics_diag::psis::compute_hz_psis(
            &lws,
            numenomics_diag::psis::TiedWeightsPolicy::Undefined,
        )
        .k_hat
        .unwrap_or(f64::INFINITY)
    } else {
        0.0
    };

    let imh_accept = empirical_stationary_imh_accept(&lws);
    let emp_acc_milli = (imh_accept.clamp(0.0, 1.0) * 1000.0).floor() as u32;
    let imh_acc_admitted = numenomics_kernels::heavy_tail::imh_admit(
        emp_acc_milli,
        1000,
        FROZEN_IMH_MIN_PILOT_TRIALS,
        FROZEN_IMH_MIN_ACCEPT_MILLI,
        u32::from(pilot_guard.exhausted()),
    ) == 1;
    // Scoped strictly to gradient-validated Skew-`t` Edgeworth proposals (`allow_flat_tied_khat`):
    // an `O(u^5)` mode-jet match can cluster the top tail of `lws` within a few hundredths of a
    // nat (`max_w_ratio <= 1.5`, `rel_ess >= 0.95`, `imh_accept >= 0.90`), triggering scale-invariant
    // GPD `k_hat` blowup on near-constant weights. Never enabled for symmetric proposals.
    let flat_near_exact_weights = allow_flat_tied_khat
        && rel_ess >= 0.95
        && imh_accept >= 0.90
        && max_w_ratio.is_finite()
        && max_w_ratio <= 1.5;
    let k_hat_ok = lws.len() < 25
        || flat_near_exact_weights
        || (k_hat.is_finite() && k_hat <= FROZEN_IMH_MAX_PILOT_KHAT);
    let admitted = all_finite
        && imh_acc_admitted
        && rel_ess >= FROZEN_IMH_MIN_REL_ESS
        && max_w_ratio.is_finite()
        && max_w_ratio <= FROZEN_IMH_MAX_PILOT_W_RATIO
        && k_hat_ok;

    Some(PilotMetrics {
        rel_ess,
        imh_accept,
        max_lw_excess,
        k_hat,
        admitted,
        all_finite,
    })
}

/// Deterministic `O(n log n)` empirical stationary IMH acceptance rate from held-out
/// unnormalized log-weights `lws`:
/// `A_hat = (1 / n) * sum_{k=0}^{n-1} (2 * (n - k) - 1) * w_(k)`
/// where `w_(0) <= ... <= w_(n-1)` are the sorted normalized weights (`sum w_k = 1`).
#[allow(clippy::cast_precision_loss)]
pub(super) fn empirical_stationary_imh_accept(lws: &[f64]) -> f64 {
    let n = lws.len();
    if n == 0 {
        return 0.0;
    }
    let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !lw_max.is_finite() {
        return 0.0;
    }
    let mut w: Vec<f64> = lws.iter().map(|lw| (lw - lw_max).exp()).collect();
    let sum_w: f64 = w.iter().sum();
    if !(sum_w.is_finite() && sum_w > 0.0) {
        return 0.0;
    }
    for wi in &mut w {
        *wi /= sum_w;
    }
    w.sort_by(f64::total_cmp);
    let mut acc_sum = 0.0_f64;
    for (k, &wk) in w.iter().enumerate() {
        let mult = (2 * (n - k) - 1) as f64;
        acc_sum += mult * wk;
    }
    (acc_sum / (n as f64)).clamp(0.0, 1.0)
}

/// Probe elliptical heavy-tail geometry and run a held-out pilot to decide whether to admit
/// [`CascadeKernel::FrozenStudentImh`]. Uses dedicated RNG substreams so non-admitted routes remain
/// bit-identical.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(super) fn try_admit_frozen_student_imh(
    target: &dyn Target,
    basins: &[DiscoveredBasin],
    symmetry: Option<&CoordinateSymmetry>,
    budget: &EvalBudget,
    warm_stop: u64,
    warm_deadline: Option<Deadline>,
    seed: u64,
    forced: bool,
) -> Option<FrozenImhPlan> {
    let d = target.dim();
    if d == 0 || basins.is_empty() {
        return None;
    }
    let valid_basins = |src: &[DiscoveredBasin]| -> Vec<DiscoveredBasin> {
        src.iter()
            .filter(|b| {
                b.mode.len() == d
                    && b.diag_scale.len() == d
                    && b.mode.iter().all(|v| v.is_finite())
                    && b.diag_scale.iter().all(|v| v.is_finite() && *v > 0.0)
            })
            .cloned()
            .collect()
    };
    let valid = valid_basins(basins);
    if valid.is_empty() {
        return None;
    }

    let chol_for = |b: &DiscoveredBasin| -> (Vec<f64>, ChartScale) {
        let has_laplace = u32::from(b.local_chol.is_some());
        let factor_valid = u32::from(b.local_chol.as_ref().is_some_and(|l| {
            l.len() == d * d
                && l.iter().all(|v| v.is_finite())
                && (0..d).all(|i| l[i * d + i] > 0.0)
        }));
        if numenomics_kernels::heavy_tail::tail_geometry_is_laplace(has_laplace, factor_valid) == 1
        {
            (
                b.local_chol.as_ref().expect("checked").clone(),
                ChartScale::LaplacePrecision,
            )
        } else {
            let mut l = vec![0.0_f64; d * d];
            for i in 0..d {
                l[i * d + i] = b.diag_scale[i].max(1e-9);
            }
            (l, ChartScale::StudentScale)
        }
    };

    // 1. Scale-invariant two-radius affine radial score probe on every surviving basin
    //    (capped at `FROZEN_IMH_MAX_PROBED_BASINS`). Every probed basin gets its own
    //    `nu_cons_j`; if any surviving basin fails `probe_routed` (when not forced), decline
    //    `FrozenStudentImh` cleanly so hybrid heavy-tail + trap mixtures are never falsely
    //    admitted.
    let probe_guard = BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
    let n_probe = valid.len().min(FROZEN_IMH_MAX_PROBED_BASINS);
    let mut probed_nu_hats = Vec::with_capacity(n_probe);
    let mut probed_nu_cons = Vec::with_capacity(n_probe);
    let mut light_tail_multimodal = false;
    let mut light_tail_unimodal_skew = false;
    for (j, b) in valid.iter().take(n_probe).enumerate() {
        let (chol_j, scale_j) = chol_for(b);
        let mut probe_rng =
            sampling::stream(seed, PhaseDomain::Pilot, 97, StreamTag::Proposal, j as u64);
        let mut probe =
            probe_affine_radial_score(&probe_guard, &b.mode, &chol_j, scale_j, &mut probe_rng);
        if probe_guard.exhausted() {
            return None;
        }
        // In a heterogeneous multimodal mixture (`valid.len() >= 2`), a narrower/lighter-tailed
        // basin's default outer radius `2 * r1` can cross into a broader/heavier-tailed neighbor,
        // causing `s(2 r1) <= s(r1)` (`random_hits < 3`). Retry once inside basin `j`'s Voronoi
        // cell (`2 * r1_voronoi <= 0.55 * nearest_neighbor_dist`) when not rejected by the
        // product-t guard.
        if !probe.is_elliptical_student_t && !probe.rejected_by_product_t_guard && valid.len() >= 2
        {
            let nearest_dist = valid
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != j)
                .map(|(_, other)| {
                    b.mode
                        .iter()
                        .zip(&other.mode)
                        .map(|(a, c)| (a - c).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            let chol_rms = (chol_j.iter().map(|v| v * v).sum::<f64>() / (d as f64)).sqrt();
            let default_r1 = 3.0 * (d as f64).sqrt().max(2.0);
            let min_r1_for_dim = 1.5 * (d as f64).sqrt().max(2.0);
            if nearest_dist.is_finite() && chol_rms.is_finite() && chol_rms > 1e-12 {
                let r1_voronoi = (0.275 * nearest_dist / chol_rms).min(default_r1 * 0.75);
                if r1_voronoi >= min_r1_for_dim && r1_voronoi < default_r1 * 0.95 {
                    let mut retry_rng = sampling::stream(
                        seed,
                        PhaseDomain::Pilot,
                        95,
                        StreamTag::Proposal,
                        j as u64,
                    );
                    let retry = probe_affine_radial_score_at_radius(
                        &probe_guard,
                        &b.mode,
                        &chol_j,
                        scale_j,
                        Some(r1_voronoi),
                        &mut retry_rng,
                    );
                    if probe_guard.exhausted() {
                        return None;
                    }
                    if retry.is_elliptical_student_t {
                        probe = retry;
                    }
                }
            }
            // If 2 of 4 random directions passed at default_r1 (the other 2 obstructed by
            // neighboring modes in a multi-mode mixture), try one fresh direction draw.
            if !probe.is_elliptical_student_t && probe.random_hits == 2 {
                let mut retry_rng =
                    sampling::stream(seed, PhaseDomain::Pilot, 94, StreamTag::Proposal, j as u64);
                let retry = probe_affine_radial_score(
                    &probe_guard,
                    &b.mode,
                    &chol_j,
                    scale_j,
                    &mut retry_rng,
                );
                if probe_guard.exhausted() {
                    return None;
                }
                if retry.is_elliptical_student_t {
                    probe = retry;
                }
            }
        }
        let probe_routed = numenomics_kernels::heavy_tail::heavy_tail_route(
            u32::from(probe.is_elliptical_student_t),
            1,
            1,
            u32::from(probe_guard.exhausted()),
        ) == 1;
        if probe_guard.exhausted() {
            return None;
        }
        if !forced && !probe_routed {
            // Clean multimodal light-tailed mixtures (`d <= 16`) can still achieve
            // high-acceptance frozen IMH using a high-`nu` (`nu = 30.0`) mixture + 5% defensive
            // `nu = 3.0` component, gated by the per-basin whitened Gaussian gradient check,
            // far-shell dominance check, and 96-draw held-out pilot (`emp_stat_acc >= 0.70`,
            // `ess >= 0.35`, `k_hat <= 0.50`).
            //
            // When `CoordinateSymmetry` folded symmetric copies down to `valid.len() == 1`, check
            // whether `valid[0]` has a non-trivial symmetry orbit (`ln_copies > 1e-6`) before
            // declining, then unfold all symmetric copies in Step 1b with Cholesky-transformed
            // `local_chol` so the full mixture proposal is 100% measure-preserving & unbiased.
            let has_symmetric_orbit = j == 0
                && valid.len() == 1
                && d <= FROZEN_IMH_LIGHT_TAIL_MAX_DIM
                && !probe.is_heavy_tailed
                && !probe.rejected_by_product_t_guard
                && !mode_fixed_at_origin(&valid[0])
                && symmetry.is_some_and(|sym| {
                    sym.ln_copies(&valid[0].mode, |g| {
                        keeps_basin_for_unfold(g, &valid[0], &mut |x| probe_guard.log_density(x))
                    }) > 1e-6
                });
            if probe_guard.exhausted() {
                return None;
            }
            if j == 0
                && (valid.len() >= 2 || has_symmetric_orbit)
                && d <= FROZEN_IMH_LIGHT_TAIL_MAX_DIM
                && !probe.is_heavy_tailed
                && !probe.rejected_by_product_t_guard
            {
                light_tail_multimodal = true;
                break;
            }
            // Conservative unimodal light-tailed Skew-`t` Edgeworth candidate (`1 <= d <= 8`):
            // require a certified Laplace factor, adequate remaining warmup budget, and an
            // immediate 6-eval antipodal asymmetry prescreen so symmetric light-tailed targets
            // (e.g. hyperbolic, high-nu t) decline in 6 scalar evals without fitting a cubic tensor.
            let skew_eval_need = (2 * d * d
                + 1
                + FROZEN_IMH_SKEW_MIDFIELD_MAX_EVALS
                + 2 * FROZEN_IMH_PILOT_DRAWS
                + 256) as u64;
            if j == 0
                && valid.len() == 1
                && !has_symmetric_orbit
                && d <= MAX_SKEW_FIT_DIM
                && !probe.is_heavy_tailed
                && !probe.rejected_by_product_t_guard
                && valid[0].local_chol.is_some()
                && (warm_stop == u64::MAX
                    || warm_stop.saturating_sub(budget.used()) >= skew_eval_need)
                && has_antipodal_asymmetry(&probe_guard, &b.mode, &chol_j, seed, 93)
            {
                light_tail_unimodal_skew = true;
                break;
            }
            if probe_guard.exhausted() {
                return None;
            }
            return None;
        }
        probed_nu_hats.push(probe.nu_hat.unwrap_or(3.0));
        probed_nu_cons.push(probe.nu_conservative.unwrap_or(3.0).clamp(0.5, 30.0));
    }
    let (nu_hat, min_nu_cons, mut valid_with_nu) = if light_tail_multimodal {
        let nu = FROZEN_IMH_LIGHT_TAIL_NU;
        let pairs: Vec<(DiscoveredBasin, f64)> = valid.into_iter().map(|b| (b, nu)).collect();
        (nu, nu, pairs)
    } else if light_tail_unimodal_skew {
        // Scale light-tail Skew-`t` degrees of freedom gently with dimension (`d=1 -> 5.0`,
        // `d=4 -> 9.5`, `d=8 -> 15.0`) so `chi^2(nu)/nu` radial fluctuations stay matched to
        // the `d`-dimensional typical set while preserving polynomial tail dominance.
        let nu = (FROZEN_IMH_SKEW_LIGHT_TAIL_NU + 1.5 * ((d - 1) as f64)).min(15.0);
        let pairs: Vec<(DiscoveredBasin, f64)> = valid.into_iter().map(|b| (b, nu)).collect();
        (nu, nu, pairs)
    } else {
        let nu_hat = probed_nu_hats[0];
        let min_nu_cons = probed_nu_cons
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .clamp(0.5, 30.0);
        let pairs: Vec<(DiscoveredBasin, f64)> = valid
            .into_iter()
            .enumerate()
            .map(|(j, b)| {
                let nu_j = probed_nu_cons.get(j).copied().unwrap_or(min_nu_cons);
                (b, nu_j)
            })
            .collect();
        (nu_hat, min_nu_cons, pairs)
    };

    // 1b. Only after the radial probe passes, unfold symmetry copies if any basin has a
    //     non-trivial orbit (`ln_copies > 1e-6`). Modes fixed at the origin have orbit size 1
    //     and skip unfolding with 0 extra target evaluations. Each symmetry copy inherits its
    //     parent basin's `nu_cons_j`.
    if let Some(sym) = symmetry {
        let all_fixed = valid_with_nu.iter().all(|(b, _)| {
            sym.ln_copies(&b.mode, |g| {
                keeps_basin_for_unfold(g, b, &mut |x| probe_guard.log_density(x))
            }) <= 1e-6
        });
        if probe_guard.exhausted() {
            return None;
        }
        if !all_fixed {
            let mut unfolded_with_nu = Vec::new();
            for (b, nu_j) in &valid_with_nu {
                let copies =
                    with_all_copies(std::slice::from_ref(b), sym, |x| probe_guard.log_density(x))?;
                if probe_guard.exhausted() {
                    return None;
                }
                for copy in valid_basins(&copies) {
                    unfolded_with_nu.push((copy, *nu_j));
                }
                if unfolded_with_nu.len() > 24 {
                    return None;
                }
            }
            if unfolded_with_nu.is_empty() {
                return None;
            }
            valid_with_nu = unfolded_with_nu;
        }
    }
    if light_tail_multimodal && valid_with_nu.len() < 2 {
        return None;
    }
    if light_tail_unimodal_skew && valid_with_nu.len() != 1 {
        return None;
    }

    // 2. Build the frozen Student-t mixture proposal (plus small defensive component if multimodal).
    // If a basin lacked a certified Laplace factor during scout (e.g. d > 32 or multimodal with an
    // unconverged auxiliary cluster), compute its local Laplace Hessian on demand now that the
    // scale-free affine probe has confirmed an elliptical heavy tail.
    let mut mode_comps = Vec::with_capacity(valid_with_nu.len());
    let mut mode_laplace_masses: Vec<Option<f64>> = Vec::with_capacity(valid_with_nu.len());
    let mut mode_raw_elbos: Vec<f64> = Vec::with_capacity(valid_with_nu.len());
    for (b, nu_j) in &valid_with_nu {
        let (l, scale) = if light_tail_unimodal_skew {
            if let Some(exact_l) = exact_mode_laplace_chol(&probe_guard, &b.mode, &b.diag_scale) {
                (exact_l, ChartScale::LaplacePrecision)
            } else if probe_guard.exhausted() {
                return None;
            } else {
                chol_for(b)
            }
        } else if b.local_chol.is_some() {
            chol_for(b)
        } else if d <= 96 && !probe_guard.exhausted() {
            let (_lap_mass, lap_chol, _) =
                scout::laplace_log_mass(&probe_guard, &b.mode, &b.diag_scale, b.mode_lp);
            if probe_guard.exhausted() {
                return None;
            }
            if let Some(lc) = lap_chol
                && numenomics_kernels::heavy_tail::tail_geometry_is_laplace(
                    1,
                    u32::from(
                        lc.len() == d * d
                            && lc.iter().all(|v| v.is_finite())
                            && (0..d).all(|i| lc[i * d + i] > 0.0),
                    ),
                ) == 1
            {
                (lc, ChartScale::LaplacePrecision)
            } else {
                chol_for(b)
            }
        } else {
            chol_for(b)
        };
        let comp_scale = if light_tail_multimodal {
            // For light-tailed targets, the Laplace factor `L_lap` is already the target's local
            // covariance factor (no `sqrt((nu + d) / nu)` inflation, which only applies to true
            // heavy-tailed Student-t mode Hessians).
            ChartScale::StudentScale
        } else {
            scale
        };
        let comp = StudentTComponent::from_scale(b.mode.clone(), l, *nu_j, comp_scale).ok()?;
        let lap_log_mass = (scale == ChartScale::LaplacePrecision && b.mode_lp.is_finite())
            .then(|| b.mode_lp - comp.log_density(&b.mode))
            .filter(|v| v.is_finite());
        mode_comps.push(comp);
        mode_laplace_masses.push(lap_log_mass);
        mode_raw_elbos.push(if b.elbo.is_finite() { b.elbo } else { 0.0 });
    }
    // Use a consistent log-weight basis across ALL basins (never mixing Laplace masses with ELBOs).
    let mode_log_weights: Vec<f64> = if mode_laplace_masses.iter().all(Option::is_some) {
        mode_laplace_masses
            .into_iter()
            .map(|m| m.expect("checked"))
            .collect()
    } else {
        mode_raw_elbos
    };
    let w_modes = crate::num::normalize_log_weights(&mode_log_weights);

    let basin_geom: Vec<(Vec<f64>, Vec<f64>)> = mode_comps
        .iter()
        .map(|c| (c.center.clone(), c.chol.clone()))
        .collect();
    let dom_comp_center = &basin_geom[0].0;
    let dom_comp_chol = &basin_geom[0].1;
    let rescue_scale = 2.38 / (d as f64).sqrt();
    let rescue_chols: Vec<Vec<f64>> = mode_comps
        .iter()
        .map(|c| c.chol.iter().map(|v| v * rescue_scale).collect())
        .collect();
    let rescue_weights = w_modes.clone();
    let fallback_center = valid_with_nu[0].0.mode.clone();

    let (proposal, grad_check_proposal) = if mode_comps.len() == 1 {
        let p = StudentTMixture::new(mode_comps, &[1.0]).ok()?;
        (p, None)
    } else {
        let mode_only = StudentTMixture::new(mode_comps.clone(), &w_modes).ok()?;
        // Compute ELBO-weighted mixture mean and 2x-inflated covariance for a small (5%)
        // defensive component so multimodal tails and weight discrepancies stay well-covered.
        let mut mean = vec![0.0_f64; d];
        for (c, &w) in mode_comps.iter().zip(&w_modes) {
            for (m, &v) in mean.iter_mut().zip(&c.center) {
                *m += w * v;
            }
        }
        let mut cov = vec![0.0_f64; d * d];
        for (c, &w) in mode_comps.iter().zip(&w_modes) {
            for i in 0..d {
                let di = c.center[i] - mean[i];
                for j in 0..d {
                    let dj = c.center[j] - mean[j];
                    let mut c_ij = 0.0_f64;
                    let k_end = i.min(j);
                    for k in 0..=k_end {
                        c_ij += c.chol[i * d + k] * c.chol[j * d + k];
                    }
                    cov[i * d + j] += w * (c_ij + di * dj);
                }
            }
        }
        for v in &mut cov {
            *v *= 2.0;
        }
        for i in 0..d {
            cov[i * d + i] += 1e-9;
        }
        numenomics_ir::linalg::cholesky_f64(&mut cov, d).ok()?;
        let def_comp = StudentTComponent::new(mean, cov, min_nu_cons.clamp(0.5, 3.0)).ok()?;
        let def_w = 0.05;
        let mut comps = Vec::with_capacity(mode_comps.len() + 1);
        comps.push(def_comp);
        comps.extend(mode_comps);
        let mut weights = Vec::with_capacity(comps.len());
        weights.push(def_w);
        weights.extend(w_modes.iter().map(|w| (w * (1.0 - def_w)).max(1e-6)));
        (StudentTMixture::new(comps, &weights).ok()?, Some(mode_only))
    };

    // 2b. Proposal Gradient Residual Gate (Fix A + far-shell checks): verify that the actual
    //     frozen mixture gradient matches the target gradient in the far field along 4 random
    //     directions and coordinate axes at `r_far`, plus 2 random directions at `4.0 * r_far`
    //     and 2 random directions at `16.0 * r_far`. Rejects low-D rotated product-t, Hadamard
    //     product-t, mixed-tail, and contaminated far-tail traps before the pilot ever runs.
    //     For unimodal heavy-tailed skewed targets (`d <= 8`) where the symmetric gradient gate
    //     fails only because of non-zero cubic skewness along zero-contours of `c_3(u)`, retry
    //     once with a fitted `SkewCubicTilt` after verifying antipodal asymmetry.
    let mut prefitted_skew_proposal: Option<StudentTMixture> = None;
    let mut sym_passed_grad_gate = true;
    if !forced {
        let grad_ref = grad_check_proposal.as_ref().unwrap_or(&proposal);
        let r_far = 3.0 * (d as f64).sqrt().max(2.0);
        let mut grad_rng = sampling::stream(seed, PhaseDomain::Pilot, 96, StreamTag::Proposal, 0);
        let mut check_pts: Vec<(f64, Vec<f64>)> = Vec::with_capacity(8 + d.min(20));
        let mut push_rand_dir = |radius: f64| {
            let u = sampling::std_normal_vec(&mut grad_rng, d);
            let nrm = simd::dot(&u, &u).sqrt();
            if nrm.is_finite() && nrm > 0.0 {
                check_pts.push((radius, u.into_iter().map(|v| v / nrm).collect()));
            }
        };
        for _ in 0..4 {
            push_rand_dir(r_far);
        }
        for _ in 0..2 {
            push_rand_dir(4.0 * r_far);
        }
        for _ in 0..2 {
            push_rand_dir(16.0 * r_far);
        }
        let n_axes = if d <= 20 { d } else { 16 };
        for k in 0..n_axes {
            let idx = (k * d) / n_axes;
            let mut e = vec![0.0_f64; d];
            e[idx] = 1.0;
            check_pts.push((r_far, e));
        }

        if light_tail_multimodal || light_tail_unimodal_skew {
            if light_tail_multimodal {
                // 1. Per-basin whitened Gaussian gradient check: in each basin's own whitened chart
                // `x = m + L z`, an exact Gaussian mode satisfies `L^T grad log pi(x) = -z`, so
                // `||L^T grad log pi(x) + z|| / ||z|| <= 0.25`. Check shells `{1, 2, 3} * sqrt(d)`
                // along 6 random directions per basin (skipping points where another basin has higher
                // proposal density), rejecting banana, wide-core, or non-Gaussian secondary basins.
                let sqrt_d = (d as f64).sqrt();
                let mut shape_dirs: Vec<Vec<f64>> = Vec::with_capacity(6);
                for _ in 0..6 {
                    let mut u = sampling::std_normal_vec(&mut grad_rng, d);
                    let nrm = simd::dot(&u, &u).sqrt();
                    if nrm > 1e-12 {
                        for v in &mut u {
                            *v /= nrm;
                        }
                        shape_dirs.push(u);
                    }
                }
                let mut grad_pi = vec![0.0_f64; d];
                let mode_comps_ref = grad_ref.components();
                for (b_idx, (center, chol)) in basin_geom.iter().enumerate() {
                    let mut basin_checked = 0_usize;
                    for &shell_mult in &[1.0_f64, 2.0, 3.0] {
                        let r_shell = shell_mult * sqrt_d;
                        for unit in &shape_dirs {
                            if probe_guard.exhausted() {
                                return None;
                            }
                            let dir = crate::linalg::mul_lower(chol, d, unit);
                            let x: Vec<f64> = center
                                .iter()
                                .zip(dir)
                                .map(|(m, v)| m + r_shell * v)
                                .collect();
                            // Skip points owned by another basin (where mixture overlap bends grad).
                            if b_idx < mode_comps_ref.len() {
                                let self_lp = mode_comps_ref[b_idx].log_density(&x);
                                let owned_by_other = mode_comps_ref
                                    .iter()
                                    .enumerate()
                                    .any(|(k, c)| k != b_idx && c.log_density(&x) + 3.0 > self_lp);
                                if owned_by_other {
                                    continue;
                                }
                            }
                            let lp_pi = probe_guard.log_density_grad(&x, &mut grad_pi);
                            if probe_guard.exhausted() {
                                return None;
                            }
                            if !lp_pi.is_finite() || grad_pi.iter().any(|v| !v.is_finite()) {
                                return None;
                            }
                            let lt_g = crate::linalg::mul_lower_t(chol, d, &grad_pi);
                            let mut res_sq = 0.0_f64;
                            for j in 0..d {
                                let diff = lt_g[j] + r_shell * unit[j];
                                res_sq += diff * diff;
                            }
                            if !res_sq.is_finite() || (res_sq.sqrt() / r_shell) > 0.25 {
                                return None;
                            }
                            basin_checked += 1;
                        }
                    }
                    if basin_checked == 0 {
                        return None;
                    }
                }
            }

            // 2. Far-shell tail-dominance check on every basin: polynomial Student-t tails strictly
            // dominate faster-than-polynomial targets in the far field (`lp_pi - lp_q <= mode_lw + 2.0`).
            let mode_lw = valid_with_nu
                .iter()
                .map(|(b, _)| b.mode_lp - proposal.log_density(&b.mode))
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            if !mode_lw.is_finite() {
                return None;
            }
            for (center, chol) in &basin_geom {
                for (radius, unit) in &check_pts {
                    if probe_guard.exhausted() {
                        return None;
                    }
                    let dir = crate::linalg::mul_lower(chol, d, unit);
                    let x: Vec<f64> = center
                        .iter()
                        .zip(dir)
                        .map(|(m, v)| m + radius * v)
                        .collect();
                    let lp_pi = probe_guard.log_density(&x);
                    if probe_guard.exhausted() || lp_pi.is_nan() {
                        return None;
                    }
                    if lp_pi.is_finite() {
                        let lp_q = proposal.log_density(&x);
                        if !lp_q.is_finite() || (lp_pi - lp_q) > mode_lw + 2.0 {
                            return None;
                        }
                    }
                }
            }
        } else {
            let is_multimodal = grad_check_proposal.is_some();
            if !passes_heavy_tail_grad_residual_gate(
                &probe_guard,
                grad_ref,
                dom_comp_center,
                dom_comp_chol,
                &check_pts,
                r_far,
                is_multimodal,
            ) {
                sym_passed_grad_gate = false;
                let skew_rescue_need = (2 * d * d + 1 + 2 * FROZEN_IMH_PILOT_DRAWS + 256) as u64;
                let can_try_skew_grad_rescue = !is_multimodal
                    && d <= MAX_SKEW_FIT_DIM
                    && proposal.components().len() == 1
                    && !probe_guard.exhausted()
                    && (warm_stop == u64::MAX
                        || warm_stop.saturating_sub(budget.used()) >= skew_rescue_need)
                    && has_antipodal_asymmetry(
                        &probe_guard,
                        dom_comp_center,
                        dom_comp_chol,
                        seed,
                        92,
                    );
                if !can_try_skew_grad_rescue {
                    return None;
                }
                let base_comp = &proposal.components()[0];
                let tilt = fit_skew_cubic_tilt(
                    &probe_guard,
                    &base_comp.center,
                    &base_comp.chol,
                    DEFAULT_SKEW_FIT_EPS,
                    DEFAULT_SKEW_TILT_DELTA,
                    DEFAULT_SKEW_TILT_GAMMA,
                )?;
                if probe_guard.exhausted() {
                    return None;
                }
                let tilted_comp = base_comp.clone().with_skew_tilt(tilt).ok()?;
                let tilted_proposal = StudentTMixture::new(vec![tilted_comp], &[1.0]).ok()?;
                if !passes_heavy_tail_grad_residual_gate(
                    &probe_guard,
                    &tilted_proposal,
                    dom_comp_center,
                    dom_comp_chol,
                    &check_pts,
                    r_far,
                    false,
                ) {
                    return None;
                }
                prefitted_skew_proposal = Some(tilted_proposal);
            }
        }
    }

    probe_guard.flush();

    // 3. Held-out pilot gate (charged to warmup budget). Reserve warmup capacity so a declined
    //    pilot never starves fallback kernels under tight evaluation caps.
    if !forced
        && warm_stop != u64::MAX
        && warm_stop.saturating_sub(budget.used()) < (FROZEN_IMH_PILOT_DRAWS as u64 + 128)
    {
        return None;
    }
    let pilot_guard = BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
    let mut pilot_rng = sampling::stream(seed, PhaseDomain::Pilot, 98, StreamTag::Proposal, 0);
    // Symmetric proposals NEVER use the flat-weight `k_hat` bypass so missed-mode constant-offset
    // mixtures (`lws == ln c` -> tied PSIS `k_hat = +inf`) are always rejected.
    let sym_pilot = eval_frozen_imh_pilot(&proposal, &pilot_guard, &mut pilot_rng, false)?;
    pilot_guard.flush();

    // Fast path: when symmetric Student-`t` passed the gradient gate and is already near-optimal,
    // skip Skew-`t` Edgeworth with zero extra target evaluations.
    let sym_near_optimal = sym_passed_grad_gate
        && sym_pilot.admitted
        && sym_pilot.rel_ess >= FROZEN_IMH_SKEW_NEAR_OPT_ESS
        && sym_pilot.k_hat <= FROZEN_IMH_SKEW_NEAR_OPT_KHAT
        && sym_pilot.imh_accept >= FROZEN_IMH_SKEW_NEAR_OPT_ACCEPT;
    if sym_near_optimal {
        if light_tail_unimodal_skew {
            return None;
        }
        return Some(FrozenImhPlan {
            proposal,
            rescue_chols,
            rescue_weights,
            fallback_center,
            nu_hat,
            nu_cons: min_nu_cons,
            pilot_rel_ess: sym_pilot.rel_ess,
            pilot_imh_accept: sym_pilot.imh_accept,
            pilot_max_lw_excess: sym_pilot.max_lw_excess,
            pilot_k_hat: sym_pilot.k_hat,
            skew_tilted: false,
        });
    }

    // 3b. Self-gated Wang–Boyer–Genton 3rd-order Skew-`t` Edgeworth upgrade (`1 <= d <= 8`,
    //     unimodal single component, symmetric pilot NOT already near-optimal). Fit the whitened
    //     cubic tensor under the warmup budget guard (reusing any tilt already fitted in Step 2b),
    //     validate the tilted proposal with a mid-field gradient-residual check when not already
    //     gradient-validated in Step 2b, and evaluate on a strictly held-out fresh pilot split
    //     (independent substream 99). Adopt ONLY if it passes all admission gates and improves
    //     held-out `rel_ess` meaningfully (or rescues a declined heavy-tail pilot).
    let already_grad_validated = prefitted_skew_proposal.is_some();
    let fit_cost = if already_grad_validated {
        0
    } else {
        2 * d * d + 1 + FROZEN_IMH_SKEW_MIDFIELD_MAX_EVALS
    };
    let skew_eval_need = (fit_cost + FROZEN_IMH_PILOT_DRAWS + 128) as u64;
    let skew_eligible = d <= MAX_SKEW_FIT_DIM
        && proposal.components().len() == 1
        && !light_tail_multimodal
        && (forced
            || warm_stop == u64::MAX
            || warm_stop.saturating_sub(budget.used()) >= skew_eval_need);
    if skew_eligible {
        let maybe_tilted_proposal = if let Some(p) = prefitted_skew_proposal {
            Some(p)
        } else {
            let skew_fit_guard =
                BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
            let base_comp = &proposal.components()[0];
            let maybe_tilt = fit_skew_cubic_tilt(
                &skew_fit_guard,
                &base_comp.center,
                &base_comp.chol,
                DEFAULT_SKEW_FIT_EPS,
                DEFAULT_SKEW_TILT_DELTA,
                DEFAULT_SKEW_TILT_GAMMA,
            );
            let fit_exhausted = skew_fit_guard.exhausted();
            skew_fit_guard.flush();
            if !fit_exhausted
                && let Some(tilt) = maybe_tilt
                && let Ok(tilted_comp) = base_comp.clone().with_skew_tilt(tilt)
                && let Ok(tilted_proposal) = StudentTMixture::new(vec![tilted_comp], &[1.0])
            {
                Some(tilted_proposal)
            } else {
                None
            }
        };
        if let Some(tilted_proposal) = maybe_tilted_proposal {
            let skew_grad_validated = if already_grad_validated {
                true
            } else if forced {
                false
            } else {
                let skew_grad_guard =
                    BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
                let ok = passes_skew_midfield_grad_check(&skew_grad_guard, &tilted_proposal, seed);
                let grad_exhausted = skew_grad_guard.exhausted();
                skew_grad_guard.flush();
                ok && !grad_exhausted
            };
            if !light_tail_unimodal_skew || skew_grad_validated {
                let skew_pilot_guard =
                    BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
                let mut skew_rng =
                    sampling::stream(seed, PhaseDomain::Pilot, 99, StreamTag::Proposal, 0);
                let maybe_skew_pilot = eval_frozen_imh_pilot(
                    &tilted_proposal,
                    &skew_pilot_guard,
                    &mut skew_rng,
                    skew_grad_validated,
                );
                skew_pilot_guard.flush();
                if let Some(skew_pilot) = maybe_skew_pilot {
                    let ess_improved = skew_pilot.rel_ess.is_finite()
                        && skew_pilot.rel_ess > sym_pilot.rel_ess * FROZEN_IMH_SKEW_MIN_ESS_GAIN;
                    let sym_usable = sym_passed_grad_gate && sym_pilot.admitted;
                    let adopt_skew = if light_tail_unimodal_skew {
                        skew_pilot.admitted && ess_improved
                    } else {
                        (skew_pilot.admitted || (forced && skew_pilot.all_finite))
                            && (!sym_usable || ess_improved)
                    };
                    if adopt_skew {
                        return Some(FrozenImhPlan {
                            proposal: tilted_proposal,
                            rescue_chols,
                            rescue_weights,
                            fallback_center,
                            nu_hat,
                            nu_cons: min_nu_cons,
                            pilot_rel_ess: skew_pilot.rel_ess,
                            pilot_imh_accept: skew_pilot.imh_accept,
                            pilot_max_lw_excess: skew_pilot.max_lw_excess,
                            pilot_k_hat: skew_pilot.k_hat,
                            skew_tilted: true,
                        });
                    }
                }
            }
        }
    }

    if light_tail_unimodal_skew || !sym_passed_grad_gate || (!forced && !sym_pilot.admitted) {
        return None;
    }

    Some(FrozenImhPlan {
        proposal,
        rescue_chols,
        rescue_weights,
        fallback_center,
        nu_hat,
        nu_cons: min_nu_cons,
        pilot_rel_ess: sym_pilot.rel_ess,
        pilot_imh_accept: sym_pilot.imh_accept,
        pilot_max_lw_excess: sym_pilot.max_lw_excess,
        pilot_k_hat: sym_pilot.k_hat,
        skew_tilted: false,
    })
}

/// Per-chain output for [`run_frozen_student_imh`].
struct ImhChainRun {
    draws: Vec<Vec<f64>>,
    prop_lws: Vec<f64>,
    imh_acc: usize,
    imh_try: usize,
    rw_acc: usize,
    rw_try: usize,
    init_failed: bool,
}

/// Frozen pilot-calibrated thinning stride for [`CascadeKernel::FrozenStudentImh`]
/// (`CrossFitBridgeAndImhThin.lean`: `markov_pow_invariant`, `imh_thinned_iat_le_two`,
/// `imh_thinned_iat_le_five_fourths`).
///
/// Computed strictly from held-out Round-1 pilot diagnostics (`pilot_imh_accept`,
/// `pilot_rel_ess`, `pilot_max_lw_excess`) BEFORE production sampling starts, preserving
/// exact `pi`-invariance.
#[allow(clippy::cast_precision_loss)]
pub(super) fn frozen_imh_thinning_stride(
    pilot_imh_accept: f64,
    pilot_rel_ess: f64,
    pilot_max_lw_excess: f64,
    n_draws: usize,
    per_chain_evals: u64,
) -> usize {
    let acc = pilot_imh_accept.clamp(0.01, 1.0);
    let rho_avg = (1.0 - acc).clamp(0.0, 0.99);
    // Bulk mixing (`imh_thinned_iat_le_five_fourths`): keep `thin = 1` when `rho_avg <= 1/9`,
    // otherwise choose `k` with `rho_avg^k <= 1/32` (`<= 1/9`, giving `IAT <= 33/31 <= 5/4`
    // and near-i.i.d. `ESS >= 0.94 * N`).
    let thin_from_acc = if rho_avg <= 1.0 / 9.0 {
        1_usize
    } else {
        ((1.0_f64 / 32.0_f64).ln() / rho_avg.ln()).ceil().max(1.0) as usize
    };
    // Tail persistence (`imh_thinned_iat_le_two`): Mengersen-Tweedie spectral rate
    // `rho_tail = 1 - 1/M` where `M = exp(pilot_max_lw_excess)`; target `rho_tail^k <= 1/3`
    // => tail `IAT <= 2`.
    let thin_from_tail = if pilot_max_lw_excess.is_finite() && pilot_max_lw_excess > 0.0 {
        let inv_m = (-pilot_max_lw_excess).exp().clamp(0.05, 1.0);
        let rho_tail = (1.0 - inv_m).clamp(0.0, 0.95);
        if rho_tail <= 1.0 / 3.0 {
            1_usize
        } else {
            ((1.0_f64 / 3.0_f64).ln() / rho_tail.ln()).ceil().max(1.0) as usize
        }
    } else {
        1_usize
    };
    let thin_from_ess = if pilot_rel_ess.is_finite() && pilot_rel_ess > 0.0 && pilot_rel_ess < 0.85
    {
        (1.0 / pilot_rel_ess).ceil().max(1.0) as usize
    } else {
        1_usize
    };
    let desired = thin_from_acc
        .max(thin_from_tail)
        .max(thin_from_ess)
        .clamp(1, 8);
    if per_chain_evals == u64::MAX {
        desired
    } else {
        let usable = per_chain_evals.saturating_sub(32);
        let max_affordable = (usable / (n_draws.max(1) as u64)).max(1) as usize;
        desired.min(max_affordable).max(1)
    }
}

/// Production [`CascadeKernel::FrozenStudentImh`] sampler: cached IMH transitions (1 `log_density`
/// eval and 0 gradients per step, with frozen pilot-calibrated thinning) interleaved with a
/// strictly state-independent fixed-schedule mixture-of-basins symmetric RWMH rescue step every
/// `FROZEN_IMH_RESCUE_STRIDE` internal steps. Returns `None` if any chain fails to find a finite
/// initial point so the caller can fall back cleanly to `MultiChartBridge` / `AdaptiveWalnuts`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub(super) fn run_frozen_student_imh<T: Target + Sync>(
    target: &T,
    plan: &FrozenImhPlan,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    diag: &mut CascadeDiagnostics,
) -> Option<(Vec<Vec<Vec<f64>>>, Option<Vec<f64>>, Option<String>)> {
    let d = target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let warmup_evals_end = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    let warmup_secs = clock.elapsed();
    let cap = budget.cap();
    let per_chain_evals = if cap == u64::MAX {
        u64::MAX
    } else {
        budget.remaining() / (c as u64)
    };
    let thin = frozen_imh_thinning_stride(
        plan.pilot_imh_accept,
        plan.pilot_rel_ess,
        plan.pilot_max_lw_excess,
        n,
        per_chain_evals,
    );
    let target_burnin = 16_usize.saturating_mul(thin).min(128);
    let burnin_steps = if per_chain_evals == u64::MAX {
        target_burnin
    } else {
        let avail_for_burnin = per_chain_evals
            .saturating_sub(16)
            .saturating_sub((n as u64).saturating_mul(thin as u64));
        let min_burnin = 16_usize.min((per_chain_evals.saturating_sub(3) / 2) as usize);
        target_burnin.min(avail_for_burnin as usize).max(min_burnin)
    };
    let run_one_chain = |c_idx: usize| -> ImhChainRun {
        let guard = LocalBudgetGuard::new(target, budget, cap, per_chain_evals, deadline);
        let mut local_eval = target.spawn_local_eval();
        let mut eval_lp = |pt: &[f64]| -> f64 {
            if !guard.take() {
                return f64::NEG_INFINITY;
            }
            if let Some(ev) = local_eval.as_deref_mut() {
                ev.log_density(pt)
            } else {
                target.log_density(pt)
            }
        };
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Production,
            c_idx as u64,
            StreamTag::Proposal,
            0,
        );
        let mut chain_evals = 0_u64;
        let chain_done = |used: u64| guard.exhausted() || used >= per_chain_evals;

        // Initialize chain state `(x, lp_cur, lq_cur)` with reusable per-chain scratch buffers
        // (zero inner-loop heap allocations for proposals and RWMH rescue moves).
        let mut x = plan.fallback_center.clone();
        let mut x_prop = vec![0.0_f64; d];
        let mut z_buf = vec![0.0_f64; d];
        let mut delta_buf = vec![0.0_f64; d];
        let mut lp_cur = f64::NEG_INFINITY;
        let mut lq_cur = f64::NEG_INFINITY;
        for _ in 0..16 {
            if chain_done(chain_evals) {
                break;
            }
            let lq = plan
                .proposal
                .sample_with_log_density_into(&mut rng, &mut x_prop);
            let lp = eval_lp(&x_prop);
            chain_evals += 1;
            if lp.is_finite() && lq.is_finite() {
                core::mem::swap(&mut x, &mut x_prop);
                lp_cur = lp;
                lq_cur = lq;
                break;
            }
        }
        if !lp_cur.is_finite() && !chain_done(chain_evals) {
            lp_cur = eval_lp(&x);
            chain_evals += 1;
            lq_cur = plan.proposal.log_density(&x);
        }
        if !lp_cur.is_finite() || !lq_cur.is_finite() || guard.exhausted() {
            return ImhChainRun {
                draws: Vec::new(),
                prop_lws: Vec::new(),
                imh_acc: 0,
                imh_try: 0,
                rw_acc: 0,
                rw_try: 0,
                init_failed: true,
            };
        }

        // Tiny burn-in so chains start well into the stationary regime.
        for _ in 0..burnin_steps {
            if chain_done(chain_evals) {
                break;
            }
            let lq_prop = plan
                .proposal
                .sample_with_log_density_into(&mut rng, &mut x_prop);
            let lp_prop = eval_lp(&x_prop);
            chain_evals += 1;
            if !lp_prop.is_finite() || !lq_prop.is_finite() {
                continue;
            }
            let log_alpha = (lp_prop - lq_prop) - (lp_cur - lq_cur);
            if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                core::mem::swap(&mut x, &mut x_prop);
                lp_cur = lp_prop;
                lq_cur = lq_prop;
            }
        }

        let mut draws = Vec::with_capacity(n);
        let mut prop_lws = Vec::with_capacity(n.saturating_mul(thin));
        let (mut imh_acc, mut imh_try) = (0_usize, 0_usize);
        let (mut rw_acc, mut rw_try) = (0_usize, 0_usize);
        'draw_loop: for draw_idx in 0..n {
            for sub in 0..thin {
                if chain_done(chain_evals) {
                    break 'draw_loop;
                }
                // Run the strictly state-independent periodic RWMH rescue step on `sub == 0`
                // every `FROZEN_IMH_RESCUE_STRIDE` draws so when `thin >= 2` it is always
                // followed by `thin - 1` global IMH transitions before recording `draws`.
                if sub == 0
                    && numenomics_kernels::heavy_tail::rescue_due(
                        (draw_idx + 1) as u32,
                        FROZEN_IMH_RESCUE_STRIDE as u32,
                    ) == 1
                {
                    // Strictly state-independent mixture-of-basins symmetric RWMH rescue step
                    // (pi-invariant, 1 log_density eval, 0 gradients).
                    rw_try += 1;
                    let rescue_idx = if plan.rescue_chols.len() <= 1 {
                        0
                    } else {
                        let u = rng.uniform_f64();
                        let mut cdf = 0.0_f64;
                        let mut chosen = plan.rescue_chols.len() - 1;
                        for (k, &w) in plan.rescue_weights.iter().enumerate() {
                            cdf += w;
                            if u < cdf {
                                chosen = k;
                                break;
                            }
                        }
                        chosen
                    };
                    rng.fill_normal_f64(&mut z_buf);
                    crate::linalg::mul_lower_into(
                        &plan.rescue_chols[rescue_idx],
                        d,
                        &z_buf,
                        &mut delta_buf,
                    );
                    for i in 0..d {
                        x_prop[i] = x[i] + delta_buf[i];
                    }
                    let lp_prop = eval_lp(&x_prop);
                    chain_evals += 1;
                    if guard.exhausted() {
                        break 'draw_loop;
                    }
                    if lp_prop.is_finite() {
                        let log_alpha = lp_prop - lp_cur;
                        if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                            let lq_prop = plan.proposal.log_density(&x_prop);
                            if lq_prop.is_finite() {
                                core::mem::swap(&mut x, &mut x_prop);
                                lp_cur = lp_prop;
                                lq_cur = lq_prop;
                                rw_acc += 1;
                            }
                        }
                    }
                } else {
                    // Cached Student-t IMH transition (1 log_density eval, 0 gradients).
                    imh_try += 1;
                    let lq_prop = plan
                        .proposal
                        .sample_with_log_density_into(&mut rng, &mut x_prop);
                    let lp_prop = eval_lp(&x_prop);
                    chain_evals += 1;
                    if guard.exhausted() {
                        break 'draw_loop;
                    }
                    if lp_prop.is_finite() && lq_prop.is_finite() {
                        let lw_prop = lp_prop - lq_prop;
                        prop_lws.push(lw_prop);
                        let log_alpha = lw_prop - (lp_cur - lq_cur);
                        if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                            core::mem::swap(&mut x, &mut x_prop);
                            lp_cur = lp_prop;
                            lq_cur = lq_prop;
                            imh_acc += 1;
                        }
                    }
                }
            }
            draws.push(x.clone());
        }
        ImhChainRun {
            draws,
            prop_lws,
            imh_acc,
            imh_try,
            rw_acc,
            rw_try,
            init_failed: false,
        }
    };
    let chain_results = if cfg.parallel_chains {
        par_map(c, run_one_chain)
    } else {
        (0..c).map(run_one_chain).collect()
    };

    if chain_results.iter().any(|r| r.init_failed) {
        diag.notes.push(
            "FrozenStudentImh: chain failed to find a finite initial point; falling back"
                .to_owned(),
        );
        return None;
    }

    let min_draws = chain_results
        .iter()
        .map(|r| r.draws.len())
        .min()
        .unwrap_or(0);

    // Zero-cost diagnostic Pareto-k_hat over all independent IMH proposals (strictly diagnostic;
    // never rejects post-production, avoiding selection bias and short-run PSIS floor rejections).
    let prop_lws: Vec<f64> = chain_results
        .iter()
        .flat_map(|r| r.prop_lws.iter().copied())
        .collect();
    let prod_k_hat = if prop_lws.len() >= 25 {
        numenomics_diag::psis::compute_hz_psis(
            &prop_lws,
            numenomics_diag::psis::TiedWeightsPolicy::Undefined,
        )
        .k_hat
        .unwrap_or(f64::NAN)
    } else {
        f64::NAN
    };

    let total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    let total_secs = clock.elapsed();

    diag.kernel = Some(CascadeKernel::FrozenStudentImh);
    diag.thin = thin;
    diag.step_size = 2.38 / (d as f64).sqrt();
    diag.warmup_evals = warmup_evals_end;
    diag.kernel_warmup_evals = warmup_evals_end.saturating_sub(diag.scout_evals);
    diag.sampling_evals = total_evals.saturating_sub(warmup_evals_end);
    diag.total_evals = total_evals;
    diag.warmup_seconds = warmup_secs;
    diag.kernel_warmup_seconds = warmup_secs;
    diag.sampling_seconds = (total_secs - warmup_secs).max(0.0);
    diag.total_seconds = total_secs;

    let tot_imh_acc: usize = chain_results.iter().map(|r| r.imh_acc).sum();
    let tot_imh_try: usize = chain_results.iter().map(|r| r.imh_try).sum();
    let tot_rw_acc: usize = chain_results.iter().map(|r| r.rw_acc).sum();
    let tot_rw_try: usize = chain_results.iter().map(|r| r.rw_try).sum();
    let prod_imh_acc = if tot_imh_try > 0 {
        tot_imh_acc as f64 / tot_imh_try as f64
    } else {
        0.0
    };
    let prod_rw_acc = if tot_rw_try > 0 {
        tot_rw_acc as f64 / tot_rw_try as f64
    } else {
        0.0
    };
    diag.notes.push(format!(
        "FrozenStudentImh: nu_hat={:.2}, nu_cons={:.2}, skew_t={}, pilot_ess={:.2}, pilot_acc={:.2}, \
         pilot_k_hat={:.2}, max_lw_excess={:.2}, prod_imh_acc={:.3}, prod_rw_acc={:.3}, \
         prod_k_hat={:.2}",
        plan.nu_hat,
        plan.nu_cons,
        plan.skew_tilted,
        plan.pilot_rel_ess,
        plan.pilot_imh_accept,
        plan.pilot_k_hat,
        plan.pilot_max_lw_excess,
        prod_imh_acc,
        prod_rw_acc,
        prod_k_hat
    ));

    if min_draws < 2 {
        diag.n_chains = 0;
        diag.draws_per_chain = 0;
        return Some((
            Vec::new(),
            None,
            Some("FrozenStudentImh: budget exhausted before 2 draws per chain completed".into()),
        ));
    }

    let chains: Vec<Vec<Vec<f64>>> = chain_results
        .into_iter()
        .map(|mut r| {
            r.draws.truncate(min_draws);
            r.draws
        })
        .collect();
    diag.n_chains = chains.len();
    diag.draws_per_chain = min_draws;
    Some((chains, None, None))
}

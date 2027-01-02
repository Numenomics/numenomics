//! Lockstep `W = 4` SIMD Adjusted MAMS (`run_mams_lockstep4`) over [`Batch4GradEvaluator`].
//!
//! Runs 4 MAMS chains in lockstep in `AoSoA` `[dim][4]` layout so every gradient and log-density
//! evaluation invokes `log_density_grad_4wide` / `log_density_4wide` once per 4 chains,
//! sharing constant model observation data in L1/L2 cache while preserving exact
//! $K^{\otimes 4}$ product invariance during production:
//! - strictly per-lane independent MH accept/reject (`Philox4x32` independent substreams)
//! - symmetric divergence guard (`|delta_e| <= MAX_DELTA_E`, matching `V010MamsGuard`)
//! - symmetric rapidity guard (`|eta| <= MAX_KICK_RAPIDITY`, matching `V010MamsGuard`)
//! - strictly per-lane independent partial spherical momentum refresh
//! - strict per-lane outside-support / NaN / divergence isolation
//! - exact 5-stage palindromic `MN2` (`D-K-D-K-D`) isokinetic macro-step composition.
//!
//! Supports both independent-lane warmup ([`LockstepWarmupMode::Independent`]) and
//! Margossian et al. (2024) nested-$\widehat{R}$ shared-frozen-warmup superchain mode
//! ([`LockstepWarmupMode::SharedSuperchain`]), as well as direct frozen-parameter production
//! ([`run_mams_lockstep4_frozen`]).

use numenomics_core::oracle::{GradEvaluator, OracleError};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};

use crate::mams::{
    DualAveraging, LAMBDA_MN2, MAX_DELTA_E, MAX_KICK_RAPIDITY, MID_MN2, MamsChainOutput,
    MamsConfig, MamsWorkspace, POLE_HALF_TOL, POLE_PERP_TOL, SlowWindowAction, adapt_n_leapfrog,
    adapt_refresh_rate, build_warmup_schedule, compute_whitened_rms_radius, draw_unit_sphere,
    find_reasonable_step_size_with_abort, initialize_state, is_ulp_pole,
    isokinetic_kick_from_stats, jitter_even_steps, mn2_macro_steps,
    partial_spherical_refresh_signed, refresh_trig,
};
use crate::nuts::{LowRankDiagMetric, PairedMetricAdapter, all_finite, metric_scale_ratio};

/// Threshold on `|cos_angle|` above which even small-`delta` kicks route through the exact
/// hyperbolic rapidity guard so `|eta_start| <= MAX_KICK_RAPIDITY` and
/// `|eta_prime| <= MAX_KICK_RAPIDITY` are always enforced symmetrically.
const NEAR_POLE_COS_THRESHOLD: f64 = 0.999_999_999_999;

/// Exact upper bound on initialization + `find_reasonable_step_size` probe evaluations across
/// `total_chains` lockstep lanes for nominal `n_leapfrog` (`1` initial evaluation plus up to
/// `1 + 32 = 33` probes costing `2 * mn2_macro_steps(n_leapfrog) + 1` evaluations each).
#[must_use]
pub const fn max_lockstep_init_evals(total_chains: usize, n_leapfrog: usize) -> u64 {
    let probe_evals = (2 * (mn2_macro_steps(n_leapfrog) as u64)) + 1;
    (total_chains as u64).saturating_mul(1 + 33 * probe_evals)
}

/// Exact upper bound on per-draw gradient/density evaluations across `total_chains` lockstep
/// lanes for a nominal `n_leapfrog` step count, accounting for `jitter_even_steps`, `MN2`
/// macro-step rounding, and the end-of-trajectory log-density evaluation.
#[must_use]
pub const fn max_lockstep_evals_per_draw(total_chains: usize, n_leapfrog: usize) -> u64 {
    let half = n_leapfrog / 2;
    let lo_raw = n_leapfrog.saturating_sub(half);
    let lo = if lo_raw < 2 { 2 } else { lo_raw };
    let hi_raw = n_leapfrog.saturating_add(half);
    let hi = if hi_raw < 2 { 2 } else { hi_raw };
    let m_min_raw = lo.div_ceil(2);
    let m_min = if m_min_raw < 1 { 1 } else { m_min_raw };
    let m_max_raw = hi / 2;
    let m_max = if m_max_raw < m_min { m_min } else { m_max_raw };
    let max_l_steps = 2 * m_max;
    (total_chains as u64).saturating_mul((max_l_steps as u64) + 1)
}

/// Warmup adaptation mode for lockstep `W = 4` MAMS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LockstepWarmupMode {
    /// Each of the 4 lanes adapts its own `(eps, metric, refresh_rate)` independently during
    /// warmup, freezing a shared even step count `L` (upper median) before production.
    #[default]
    Independent,
    /// Shared-frozen-warmup superchain mode (Margossian et al. 2024 nested-$\widehat{R}$):
    /// pools warmup adaptation across all 4 lanes to select one shared `(eps, metric, L,
    /// refresh_rate)` frozen identically across all 4 lanes before production, while keeping
    /// every production transition strictly lane-independent ($K^{\otimes 4}$).
    SharedSuperchain,
}

/// 4-wide lockstep batch evaluator for `AoSoA` `[dim][4]` coordinates, paired with scalar
/// [`GradEvaluator`] support for initialization probes.
pub trait Batch4GradEvaluator: GradEvaluator {
    /// Evaluate `log p(theta)` for 4 chains stored in `AoSoA` `[dim][4]` layout.
    /// Non-finite or out-of-support lanes return `f64::NEG_INFINITY`.
    fn log_density_4wide(&mut self, theta4: &[[f64; 4]]) -> [f64; 4];

    /// Evaluate `(log p(theta), grad log p(theta))` for 4 chains in `AoSoA` `[dim][4]` layout.
    /// Non-finite or out-of-support lanes return `f64::NEG_INFINITY` with zeroed lane gradient.
    fn log_density_grad_4wide(&mut self, theta4: &[[f64; 4]], grad4: &mut [[f64; 4]]) -> [f64; 4];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneStatus {
    Active,
    Finished,
    OutsideSupport,
    Divergent,
}

/// Validate that all 4 lockstep lanes use distinct `chain_ids` so their `Philox4x32`
/// substreams are strictly independent (`K^{\otimes 4}` product invariance).
fn validate_distinct_chain_ids(chain_ids: [u32; 4]) -> Result<(), OracleError> {
    for i in 0..4 {
        for j in (i + 1)..4 {
            if chain_ids[i] == chain_ids[j] {
                return Err(OracleError::DomainError {
                    message: format!(
                        "Lockstep W=4 MAMS requires 4 distinct chain_ids, got duplicate {} at lanes {i} and {j}",
                        chain_ids[i]
                    ),
                });
            }
        }
    }
    Ok(())
}

struct MamsWorkspace4 {
    dim: usize,
    x_cur: Vec<[f64; 4]>,
    u_cur: Vec<[f64; 4]>,
    theta_cur: Vec<[f64; 4]>,
    grad_cur: Vec<[f64; 4]>,
    x_prop: Vec<[f64; 4]>,
    u_prop: Vec<[f64; 4]>,
    theta_prop: Vec<[f64; 4]>,
    /// Masked evaluation buffer used when a subset of lanes are finished/inactive so
    /// finished lanes' `theta_prop` are never overwritten.
    theta_eval: Vec<[f64; 4]>,
    grad_prop: Vec<[f64; 4]>,
    force_x: Vec<[f64; 4]>,
    /// Cached diagonal whitening scales `diag_scales[j][w]` when all 4 lanes are diagonal.
    diag_scales: Vec<[f64; 4]>,
    /// Reusable per-lane scalar scratch (zero inner-loop allocations).
    s_x: Vec<f64>,
    s_u: Vec<f64>,
    s_theta: Vec<f64>,
    s_grad: Vec<f64>,
    s_force: Vec<f64>,
    s_unit: Vec<f64>,
    s_xi: Vec<f64>,
}

impl MamsWorkspace4 {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            x_cur: vec![[0.0; 4]; dim],
            u_cur: vec![[0.0; 4]; dim],
            theta_cur: vec![[0.0; 4]; dim],
            grad_cur: vec![[0.0; 4]; dim],
            x_prop: vec![[0.0; 4]; dim],
            u_prop: vec![[0.0; 4]; dim],
            theta_prop: vec![[0.0; 4]; dim],
            theta_eval: vec![[0.0; 4]; dim],
            grad_prop: vec![[0.0; 4]; dim],
            force_x: vec![[0.0; 4]; dim],
            diag_scales: vec![[1.0; 4]; dim],
            s_x: vec![0.0; dim],
            s_u: vec![0.0; dim],
            s_theta: vec![0.0; dim],
            s_grad: vec![0.0; dim],
            s_force: vec![0.0; dim],
            s_unit: vec![0.0; dim],
            s_xi: vec![0.0; dim],
        }
    }

    fn sync_diag_scales(&mut self, metrics: &[LowRankDiagMetric; 4]) -> bool {
        let all_diag = metrics.iter().all(LowRankDiagMetric::is_diagonal);
        if all_diag {
            for (w, m) in metrics.iter().enumerate() {
                let sc = m.diag_scales();
                for j in 0..self.dim {
                    self.diag_scales[j][w] = sc[j];
                }
            }
        }
        all_diag
    }

    #[inline]
    fn pack_lane(dst: &mut [[f64; 4]], lane: usize, src: &[f64]) {
        for (d, &v) in dst.iter_mut().zip(src) {
            d[lane] = v;
        }
    }

    #[inline]
    fn unpack_lane(src: &[[f64; 4]], lane: usize, dst: &mut [f64]) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = s[lane];
        }
    }
}

/// Exact hyperbolic isokinetic velocity kick with symmetric rapidity guard
/// `|eta_start| <= MAX_KICK_RAPIDITY && |eta_prime| <= MAX_KICK_RAPIDITY` for both
/// `delta > 1.0` and near-pole small-`delta` configurations.
#[allow(clippy::cast_precision_loss)]
fn isokinetic_kick_guarded(
    u: &mut [f64],
    force: &[f64],
    unit_force: &mut [f64],
    force_sq: f64,
    dot_fu: f64,
    eps: f64,
    delta: f64,
) -> f64 {
    if delta > 1.0 {
        return isokinetic_kick_from_stats(u, force, unit_force, force_sq, dot_fu, eps);
    }
    let dim = u.len();
    let force_norm = force_sq.sqrt();
    if !force_norm.is_finite() || force_norm == 0.0 {
        return if force_norm == 0.0 { 0.0 } else { f64::NAN };
    }
    let inv_fn = 1.0 / force_norm;
    let cos_angle = (dot_fu * inv_fn).clamp(-1.0, 1.0);
    let mut sum_plus_sq = 0.0_f64;
    let mut sum_minus_sq = 0.0_f64;
    let mut perp_sq = 0.0_f64;
    for i in 0..dim {
        let ei = force[i] * inv_fn;
        unit_force[i] = ei;
        let sp = u[i] + ei;
        let sm = u[i] - ei;
        let pj = u[i] - cos_angle * ei;
        sum_plus_sq += sp * sp;
        sum_minus_sq += sm * sm;
        perp_sq += pj * pj;
    }
    let a_half = 0.25 * sum_plus_sq;
    let b_half = 0.25 * sum_minus_sq;
    let perp_norm = perp_sq.sqrt();
    if !a_half.is_finite() || !b_half.is_finite() || !perp_norm.is_finite() {
        return f64::NAN;
    }
    let d_minus_1 = (dim - 1) as f64;
    // Exact or floating-point-rounded poles (e.g. `u = [0.6, 0.8]` on `force = [3.0, 4.0]`,
    // where `3.0 * (1.0 / 5.0) = 0.6000000000000001 != 0.6` bitwise): `POLE_PERP_TOL = 1e-12`
    // and `POLE_HALF_TOL = 1e-24` catch ULP-level pole rounding (~1e-15 / ~1e-30) while keeping
    // the `|eta| <= MAX_KICK_RAPIDITY = 16` guard intact (`b_half ~ 1.3e-14`, `perp_norm ~ 2.2e-7`).
    if a_half <= POLE_HALF_TOL || b_half <= POLE_HALF_TOL || perp_norm <= POLE_PERP_TOL {
        if cos_angle > 0.0 && is_ulp_pole(u, unit_force, 1.0) {
            u.copy_from_slice(unit_force);
            return -d_minus_1 * delta;
        }
        if cos_angle < 0.0 && is_ulp_pole(u, unit_force, -1.0) {
            for (uj, &ej) in u.iter_mut().zip(unit_force.iter()) {
                *uj = -ej;
            }
            return d_minus_1 * delta;
        }
        return f64::NAN;
    }
    let eta_start = 0.5 * (a_half / b_half).ln();
    let eta_prime = eta_start + delta;
    if !eta_start.is_finite()
        || !eta_prime.is_finite()
        || eta_start.abs() > MAX_KICK_RAPIDITY
        || eta_prime.abs() > MAX_KICK_RAPIDITY
    {
        return f64::NAN;
    }
    let c_prime = eta_prime.tanh();
    let s_prime = 1.0 / eta_prime.cosh();
    let scale_perp = s_prime / perp_norm;
    let mut u_sq = 0.0_f64;
    for i in 0..dim {
        let v = scale_perp * (u[i] - cos_angle * unit_force[i]) + c_prime * unit_force[i];
        u[i] = v;
        u_sq += v * v;
    }
    let u_norm = u_sq.sqrt();
    if !u_norm.is_finite() || u_norm == 0.0 {
        return f64::NAN;
    }
    let inv_u = 1.0 / u_norm;
    for uj in u.iter_mut() {
        *uj *= inv_u;
    }
    let x1 = a_half.ln() + delta;
    let x2 = b_half.ln() - delta;
    let m = x1.max(x2);
    let log_d = m + (-(x1 - x2).abs()).exp().ln_1p();
    -d_minus_1 * log_d
}

/// Fused `x_prop = x_cur + drift * u_prop`, `theta_prop = S x_prop`, and per-lane finiteness.
#[inline]
fn init_drift_and_whiten_4wide(
    metrics: &[LowRankDiagMetric; 4],
    all_diag: bool,
    drift: [f64; 4],
    ws: &mut MamsWorkspace4,
    status: &mut [LaneStatus; 4],
) {
    let dim = ws.dim;
    if all_diag {
        let mut ok = [true; 4];
        for j in 0..dim {
            let xc = ws.x_cur[j];
            let up = ws.u_prop[j];
            let sc = ws.diag_scales[j];
            let mut xp = [0.0_f64; 4];
            let mut tp = [0.0_f64; 4];
            for w in 0..4 {
                let x = xc[w] + drift[w] * up[w];
                let t = sc[w] * x;
                xp[w] = x;
                tp[w] = t;
                if !t.is_finite() {
                    ok[w] = false;
                }
            }
            ws.x_prop[j] = xp;
            ws.theta_prop[j] = tp;
        }
        for w in 0..4 {
            if !ok[w] {
                status[w] = LaneStatus::Divergent;
            }
        }
    } else {
        for w in 0..4 {
            for j in 0..dim {
                let x = ws.x_cur[j][w] + drift[w] * ws.u_prop[j][w];
                ws.x_prop[j][w] = x;
                ws.s_x[j] = x;
            }
            metrics[w].apply_whiten_forward(&ws.s_x, &mut ws.s_theta);
            if !all_finite(&ws.s_theta) {
                status[w] = LaneStatus::Divergent;
            }
            MamsWorkspace4::pack_lane(&mut ws.theta_prop, w, &ws.s_theta);
        }
    }
}

/// Fused `x_prop += drift * u_prop`, `theta_prop = S x_prop`, and per-lane finiteness
/// across `Active` lanes only (never modifying `Finished`, `OutsideSupport`, or `Divergent` lanes).
#[inline]
fn drift_and_whiten_4wide(
    metrics: &[LowRankDiagMetric; 4],
    all_diag: bool,
    drift: [f64; 4],
    ws: &mut MamsWorkspace4,
    status: &mut [LaneStatus; 4],
) {
    let dim = ws.dim;
    if all_diag {
        let mut ok = [true; 4];
        if *status == [LaneStatus::Active; 4] {
            for j in 0..dim {
                let mut xp = ws.x_prop[j];
                let up = ws.u_prop[j];
                let sc = ws.diag_scales[j];
                let mut tp = [0.0_f64; 4];
                for w in 0..4 {
                    let x = xp[w] + drift[w] * up[w];
                    let t = sc[w] * x;
                    xp[w] = x;
                    tp[w] = t;
                    if !t.is_finite() {
                        ok[w] = false;
                    }
                }
                ws.x_prop[j] = xp;
                ws.theta_prop[j] = tp;
            }
        } else {
            for j in 0..dim {
                let mut xp = ws.x_prop[j];
                let up = ws.u_prop[j];
                let sc = ws.diag_scales[j];
                let mut tp = ws.theta_prop[j];
                for w in 0..4 {
                    if status[w] == LaneStatus::Active {
                        let x = xp[w] + drift[w] * up[w];
                        let t = sc[w] * x;
                        xp[w] = x;
                        tp[w] = t;
                        if !t.is_finite() {
                            ok[w] = false;
                        }
                    }
                }
                ws.x_prop[j] = xp;
                ws.theta_prop[j] = tp;
            }
        }
        for w in 0..4 {
            if status[w] == LaneStatus::Active && !ok[w] {
                status[w] = LaneStatus::Divergent;
            }
        }
    } else {
        for w in 0..4 {
            if status[w] != LaneStatus::Active {
                continue;
            }
            for j in 0..dim {
                let x = ws.x_prop[j][w] + drift[w] * ws.u_prop[j][w];
                ws.x_prop[j][w] = x;
                ws.s_x[j] = x;
            }
            metrics[w].apply_whiten_forward(&ws.s_x, &mut ws.s_theta);
            if all_finite(&ws.s_theta) {
                MamsWorkspace4::pack_lane(&mut ws.theta_prop, w, &ws.s_theta);
            } else {
                status[w] = LaneStatus::Divergent;
            }
        }
    }
}

/// Evaluate 4-wide gradient at `ws.theta_prop` (masking non-`Active` lanes to `ws.theta_cur`
/// in `ws.theta_eval` without mutating `Finished` lanes' `ws.theta_prop`), pull back whitened
/// force `force_x = S^T grad_prop`, and apply exact spherical isokinetic kicks on `S^{d-1}`
/// across all `Active` lanes with strict per-lane isolation.
#[inline]
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn eval_and_kick_4wide<E: Batch4GradEvaluator>(
    eval: &mut E,
    metrics: &[LowRankDiagMetric; 4],
    all_diag: bool,
    eps: [f64; 4],
    ws: &mut MamsWorkspace4,
    status: &mut [LaneStatus; 4],
    log_jac: &mut [f64; 4],
    eval_counts: &mut [u64; 4],
) {
    let dim = ws.dim;
    let lps = if *status == [LaneStatus::Active; 4] {
        eval.log_density_grad_4wide(&ws.theta_prop, &mut ws.grad_prop)
    } else {
        // Mask non-Active lanes to `theta_cur` in `theta_eval` so `Finished` lanes retain
        // their exact frozen `theta_prop` while inactive lanes never trigger slow traps.
        ws.theta_eval.copy_from_slice(&ws.theta_prop);
        for w in 0..4 {
            if status[w] != LaneStatus::Active {
                for j in 0..dim {
                    ws.theta_eval[j][w] = ws.theta_cur[j][w];
                }
            }
        }
        eval.log_density_grad_4wide(&ws.theta_eval, &mut ws.grad_prop)
    };
    for w in 0..4 {
        if status[w] == LaneStatus::Active {
            eval_counts[w] += 1;
            if lps[w] == f64::NEG_INFINITY {
                status[w] = LaneStatus::OutsideSupport;
            } else if !lps[w].is_finite() {
                status[w] = LaneStatus::Divergent;
            }
        }
    }

    if !status.contains(&LaneStatus::Active) {
        return;
    }

    // Pull back force_x = S^T grad_prop and compute force_sq = ||force_x||^2, dot_fu = <force_x, u_prop>.
    let mut grad_ok = [true; 4];
    let mut force_sq = [0.0_f64; 4];
    let mut dot_fu = [0.0_f64; 4];

    if all_diag {
        let mut fs0 = [0.0_f64; 4];
        let mut fs1 = [0.0_f64; 4];
        let mut df0 = [0.0_f64; 4];
        let mut df1 = [0.0_f64; 4];
        let mut j = 0_usize;
        while j + 2 <= dim {
            let g0 = ws.grad_prop[j];
            let g1 = ws.grad_prop[j + 1];
            let s0 = ws.diag_scales[j];
            let s1 = ws.diag_scales[j + 1];
            let u0 = ws.u_prop[j];
            let u1 = ws.u_prop[j + 1];
            let mut f0 = [0.0_f64; 4];
            let mut f1 = [0.0_f64; 4];
            for w in 0..4 {
                let fx0 = s0[w] * g0[w];
                let fx1 = s1[w] * g1[w];
                f0[w] = fx0;
                f1[w] = fx1;
                fs0[w] += fx0 * fx0;
                fs1[w] += fx1 * fx1;
                df0[w] += fx0 * u0[w];
                df1[w] += fx1 * u1[w];
                if !fx0.is_finite() || !fx1.is_finite() {
                    grad_ok[w] = false;
                }
            }
            ws.force_x[j] = f0;
            ws.force_x[j + 1] = f1;
            j += 2;
        }
        if j < dim {
            let g0 = ws.grad_prop[j];
            let s0 = ws.diag_scales[j];
            let u0 = ws.u_prop[j];
            let mut f0 = [0.0_f64; 4];
            for w in 0..4 {
                let fx0 = s0[w] * g0[w];
                f0[w] = fx0;
                fs0[w] += fx0 * fx0;
                df0[w] += fx0 * u0[w];
                if !fx0.is_finite() {
                    grad_ok[w] = false;
                }
            }
            ws.force_x[j] = f0;
        }
        for w in 0..4 {
            force_sq[w] = fs0[w] + fs1[w];
            dot_fu[w] = df0[w] + df1[w];
        }
    } else {
        for w in 0..4 {
            if status[w] != LaneStatus::Active {
                continue;
            }
            MamsWorkspace4::unpack_lane(&ws.grad_prop, w, &mut ws.s_grad);
            MamsWorkspace4::unpack_lane(&ws.u_prop, w, &mut ws.s_u);
            let (ok, fsq, dfu) =
                metrics[w].whiten_force_with_stats(&ws.s_grad, &ws.s_u, &mut ws.s_force);
            grad_ok[w] = ok;
            force_sq[w] = fsq;
            dot_fu[w] = dfu;
            MamsWorkspace4::pack_lane(&mut ws.force_x, w, &ws.s_force);
        }
    }

    let d_minus_1 = (dim - 1) as f64;
    let mut delta = [0.0_f64; 4];
    let mut force_norm = [0.0_f64; 4];
    let mut use_fast_kick = [false; 4];
    let mut use_exact_kick = [false; 4];
    let mut coeff_f = [0.0_f64; 4];
    let mut inv_denom = [1.0_f64; 4];
    let mut step_lj = [0.0_f64; 4];

    for w in 0..4 {
        if status[w] != LaneStatus::Active {
            continue;
        }
        let fn_w = force_sq[w].sqrt();
        if !grad_ok[w] || !fn_w.is_finite() {
            status[w] = LaneStatus::Divergent;
            continue;
        }
        force_norm[w] = fn_w;
        if fn_w == 0.0 {
            continue;
        }
        let d_w = (eps[w] * fn_w) / d_minus_1;
        if !d_w.is_finite() {
            status[w] = LaneStatus::Divergent;
            continue;
        }
        delta[w] = d_w;
        if d_w == 0.0 {
            continue;
        }
        let inv_fn = 1.0 / fn_w;
        let cos_angle = (dot_fu[w] * inv_fn).clamp(-1.0, 1.0);
        if d_w <= 1.0 && cos_angle.abs() <= NEAR_POLE_COS_THRESHOLD {
            let sinh_d = d_w.sinh();
            let half_sinh = (0.5 * d_w).sinh();
            let cosh_m1 = 2.0 * half_sinh * half_sinh;
            let denom = 1.0 + cosh_m1 + cos_angle * sinh_d;
            coeff_f[w] = (sinh_d + cos_angle * cosh_m1) * inv_fn;
            inv_denom[w] = 1.0 / denom;
            step_lj[w] = -d_minus_1 * (cosh_m1 + cos_angle * sinh_d).ln_1p();
            use_fast_kick[w] = true;
        } else {
            use_exact_kick[w] = true;
        }
    }

    // Fast path executes the exact same arithmetic per fast lane regardless of whether another
    // lane is inactive or routed to `use_exact_kick`, preserving bit-for-bit lane isolation.
    if use_fast_kick.iter().all(|&f| f) {
        let mut u_sq = [0.0_f64; 4];
        for j in 0..dim {
            let mut u = ws.u_prop[j];
            let f = ws.force_x[j];
            for w in 0..4 {
                let v = (u[w] + coeff_f[w] * f[w]) * inv_denom[w];
                u[w] = v;
                u_sq[w] += v * v;
            }
            ws.u_prop[j] = u;
        }
        let mut inv_u = [1.0_f64; 4];
        for w in 0..4 {
            let un = u_sq[w].sqrt();
            if !un.is_finite() || un == 0.0 || !step_lj[w].is_finite() {
                status[w] = LaneStatus::Divergent;
            } else {
                inv_u[w] = 1.0 / un;
                log_jac[w] += step_lj[w];
            }
        }
        for u in ws.u_prop.iter_mut().take(dim) {
            for w in 0..4 {
                u[w] *= inv_u[w];
            }
        }
    } else {
        if use_fast_kick.iter().any(|&f| f) {
            let mut u_sq = [0.0_f64; 4];
            for j in 0..dim {
                let mut u = ws.u_prop[j];
                let f = ws.force_x[j];
                for w in 0..4 {
                    if use_fast_kick[w] {
                        let v = (u[w] + coeff_f[w] * f[w]) * inv_denom[w];
                        u[w] = v;
                        u_sq[w] += v * v;
                    }
                }
                ws.u_prop[j] = u;
            }
            let mut inv_u = [1.0_f64; 4];
            for w in 0..4 {
                if !use_fast_kick[w] {
                    continue;
                }
                let un = u_sq[w].sqrt();
                if !un.is_finite() || un == 0.0 || !step_lj[w].is_finite() {
                    status[w] = LaneStatus::Divergent;
                } else {
                    inv_u[w] = 1.0 / un;
                    log_jac[w] += step_lj[w];
                }
            }
            for u in ws.u_prop.iter_mut().take(dim) {
                for w in 0..4 {
                    if use_fast_kick[w] {
                        u[w] *= inv_u[w];
                    }
                }
            }
        }

        // Exact per-lane hyperbolic kick with symmetric `|eta| <= MAX_KICK_RAPIDITY` guard.
        for w in 0..4 {
            if !use_exact_kick[w] {
                continue;
            }
            MamsWorkspace4::unpack_lane(&ws.u_prop, w, &mut ws.s_u);
            MamsWorkspace4::unpack_lane(&ws.force_x, w, &mut ws.s_force);
            let lj = isokinetic_kick_guarded(
                &mut ws.s_u,
                &ws.s_force,
                &mut ws.s_unit,
                force_sq[w],
                dot_fu[w],
                eps[w],
                delta[w],
            );
            if lj.is_finite() {
                log_jac[w] += lj;
                MamsWorkspace4::pack_lane(&mut ws.u_prop, w, &ws.s_u);
            } else {
                status[w] = LaneStatus::Divergent;
            }
        }
    }
}

/// Integrate per-lane `macro_steps[w] = ceil(max(l_steps[w], 2) / 2)` palindromic `MN2`
/// (`D-K-D-K-D`) macro-steps across 4 chains in lockstep (`dim >= 2`).
///
/// Each lane freezes its exact proposed `(x_prop, u_prop, theta_prop, log_jac)` upon
/// completing `macro_steps[w]` so staggered per-lane step counts preserve exact
/// product invariance `(E_L[K_L])^{otimes 4}` and bit-for-bit lane isolation.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn integrate_isokinetic_4wide<E: Batch4GradEvaluator>(
    eval: &mut E,
    metrics: &[LowRankDiagMetric; 4],
    all_diag: bool,
    eps: [f64; 4],
    l_steps: [usize; 4],
    need_end_grad: bool,
    ws: &mut MamsWorkspace4,
    eval_counts: &mut [u64; 4],
) -> ([LaneStatus; 4], [f64; 4], [f64; 4]) {
    let macro_steps: [usize; 4] = core::array::from_fn(|w| mn2_macro_steps(l_steps[w]));
    let max_macro = macro_steps.iter().copied().max().unwrap_or(0);
    let mut drift_edge = [0.0_f64; 4];
    let mut drift_mid = [0.0_f64; 4];
    let mut drift_merge = [0.0_f64; 4];
    for w in 0..4 {
        let eps_macro = 2.0 * eps[w];
        drift_edge[w] = LAMBDA_MN2 * eps_macro;
        drift_mid[w] = MID_MN2 * eps_macro;
        drift_merge[w] = (2.0 * LAMBDA_MN2) * eps_macro;
    }

    ws.u_prop.copy_from_slice(&ws.u_cur);
    let mut status = [LaneStatus::Active; 4];
    let mut log_jac = [0.0_f64; 4];

    init_drift_and_whiten_4wide(metrics, all_diag, drift_edge, ws, &mut status);

    for step in 0..max_macro {
        if !status.contains(&LaneStatus::Active) {
            break;
        }
        eval_and_kick_4wide(
            eval,
            metrics,
            all_diag,
            eps,
            ws,
            &mut status,
            &mut log_jac,
            eval_counts,
        );
        if !status.contains(&LaneStatus::Active) {
            break;
        }

        drift_and_whiten_4wide(metrics, all_diag, drift_mid, ws, &mut status);
        if !status.contains(&LaneStatus::Active) {
            break;
        }

        eval_and_kick_4wide(
            eval,
            metrics,
            all_diag,
            eps,
            ws,
            &mut status,
            &mut log_jac,
            eval_counts,
        );
        if !status.contains(&LaneStatus::Active) {
            break;
        }

        let mut drift_step = [0.0_f64; 4];
        for w in 0..4 {
            drift_step[w] = if step + 1 < macro_steps[w] {
                drift_merge[w]
            } else {
                drift_edge[w]
            };
        }
        drift_and_whiten_4wide(metrics, all_diag, drift_step, ws, &mut status);

        for w in 0..4 {
            if status[w] == LaneStatus::Active && step + 1 == macro_steps[w] {
                status[w] = LaneStatus::Finished;
            }
        }
    }

    let mut lp_prop = [f64::NEG_INFINITY; 4];
    if status.contains(&LaneStatus::Finished) {
        let end_lps = if status == [LaneStatus::Finished; 4] {
            if need_end_grad {
                eval.log_density_grad_4wide(&ws.theta_prop, &mut ws.grad_prop)
            } else {
                eval.log_density_4wide(&ws.theta_prop)
            }
        } else {
            ws.theta_eval.copy_from_slice(&ws.theta_prop);
            for w in 0..4 {
                if status[w] != LaneStatus::Finished {
                    for j in 0..ws.dim {
                        ws.theta_eval[j][w] = ws.theta_cur[j][w];
                    }
                }
            }
            if need_end_grad {
                eval.log_density_grad_4wide(&ws.theta_eval, &mut ws.grad_prop)
            } else {
                eval.log_density_4wide(&ws.theta_eval)
            }
        };
        for w in 0..4 {
            if status[w] == LaneStatus::Finished {
                eval_counts[w] += 1;
                if end_lps[w] == f64::NEG_INFINITY {
                    status[w] = LaneStatus::OutsideSupport;
                } else if !end_lps[w].is_finite() {
                    status[w] = LaneStatus::Divergent;
                } else {
                    lp_prop[w] = end_lps[w];
                }
            }
        }
    }

    (status, lp_prop, log_jac)
}

/// Execute one lockstep `W = 4` MAMS transition across 4 chains with strictly per-lane
/// independent step counts `l_steps`, MH accept/reject, symmetric divergence guard
/// (`|delta_e| <= MAX_DELTA_E`), and independent per-lane partial spherical velocity refreshes.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn mams_transition_4wide<E: Batch4GradEvaluator>(
    eval: &mut E,
    lp_cur: &mut [f64; 4],
    metrics: &[LowRankDiagMetric; 4],
    all_diag: bool,
    eps: [f64; 4],
    refresh_rate: [f64; 4],
    need_end_grad: bool,
    l_steps: [usize; 4],
    step_rngs: &mut [Substream; 4],
    ws: &mut MamsWorkspace4,
    eval_counts: &mut [u64; 4],
) -> ([f64; 4], [bool; 4], [bool; 4]) {
    let actual_steps: [usize; 4] = core::array::from_fn(|w| 2 * mn2_macro_steps(l_steps[w]));

    let (status, lp_prop, log_jac) = integrate_isokinetic_4wide(
        eval,
        metrics,
        all_diag,
        eps,
        actual_steps,
        need_end_grad,
        ws,
        eval_counts,
    );

    let mut accept_probs = [0.0_f64; 4];
    let mut accepted = [false; 4];
    let mut divergent = [false; 4];

    for w in 0..4 {
        match status[w] {
            LaneStatus::Finished => {
                let log_alpha = (lp_prop[w] - lp_cur[w]) + log_jac[w];
                let delta_e = -log_alpha;
                // Symmetric divergence guard `|Delta H| <= MAX_DELTA_E` (`V010MamsGuard`):
                // a one-sided `Delta H <= B` guard breaks detailed balance when `Delta H < -B`.
                if !log_alpha.is_finite() || delta_e.abs() > MAX_DELTA_E {
                    divergent[w] = true;
                } else {
                    let prob = if log_alpha >= 0.0 {
                        1.0
                    } else {
                        log_alpha.exp().min(1.0)
                    };
                    accept_probs[w] = prob;
                    if step_rngs[w].uniform_f64() < prob {
                        accepted[w] = true;
                        lp_cur[w] = lp_prop[w];
                    }
                }
            }
            LaneStatus::OutsideSupport => {}
            LaneStatus::Active | LaneStatus::Divergent => {
                divergent[w] = true;
            }
        }
    }

    // Commit accepted lanes into `cur`.
    let dim = ws.dim;
    if accepted.iter().all(|&a| a) {
        core::mem::swap(&mut ws.x_cur, &mut ws.x_prop);
        core::mem::swap(&mut ws.u_cur, &mut ws.u_prop);
        core::mem::swap(&mut ws.theta_cur, &mut ws.theta_prop);
        if need_end_grad {
            core::mem::swap(&mut ws.grad_cur, &mut ws.grad_prop);
        }
    } else if accepted.iter().any(|&a| a) {
        for j in 0..dim {
            for w in 0..4 {
                if accepted[w] {
                    ws.x_cur[j][w] = ws.x_prop[j][w];
                    ws.u_cur[j][w] = ws.u_prop[j][w];
                    ws.theta_cur[j][w] = ws.theta_prop[j][w];
                    if need_end_grad {
                        ws.grad_cur[j][w] = ws.grad_prop[j][w];
                    }
                }
            }
        }
    }

    // Exact per-chain persistent partial spherical velocity refresh (keep u on accept,
    // flip u <- -u on reject), using each lane's own trajectory length `eps[w] * actual_steps[w]`.
    for w in 0..4 {
        let traj_len = eps[w] * (actual_steps[w] as f64);
        let (cos_gamma, sin_gamma) = refresh_trig(traj_len, refresh_rate[w]);
        let signed_cos = if cos_gamma <= 0.0 {
            0.0
        } else if accepted[w] {
            cos_gamma
        } else {
            -cos_gamma
        };
        MamsWorkspace4::unpack_lane(&ws.u_cur, w, &mut ws.s_u);
        partial_spherical_refresh_signed(
            &mut ws.s_u,
            &mut ws.s_xi,
            signed_cos,
            sin_gamma,
            &mut step_rngs[w],
        );
        MamsWorkspace4::pack_lane(&mut ws.u_cur, w, &ws.s_u);
    }

    (accept_probs, accepted, divergent)
}

/// Shared frozen-parameter production loop executing `n_draws` lockstep
/// `(E_L[K_L])^{otimes 4}` transitions with strictly per-lane independent
/// `Philox4x32` jitter and MH/refresh substreams.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::needless_range_loop
)]
fn run_frozen_production_4wide<E: Batch4GradEvaluator>(
    eval: &mut E,
    lp_cur: &mut [f64; 4],
    metrics: [LowRankDiagMetric; 4],
    all_diag: bool,
    eps: [f64; 4],
    n_leapfrog: [usize; 4],
    refresh_rate: [f64; 4],
    n_draws: usize,
    seed: u64,
    chain_ids: [u32; 4],
    ws4: &mut MamsWorkspace4,
    eval_counts: &mut [u64; 4],
    should_abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<[MamsChainOutput; 4], OracleError> {
    let dim = ws4.dim;
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    let mut jitter_rngs: [Substream; 4] =
        core::array::from_fn(|w| Substream::from_phase_key(prod_key, chain_ids[w], u64::MAX - 7));
    let mut draws: [Vec<f64>; 4] = core::array::from_fn(|_| vec![0.0_f64; n_draws * dim]);
    let mut log_densities: [Vec<f64>; 4] = core::array::from_fn(|_| vec![0.0_f64; n_draws]);
    let mut n_accepted = [0_u64; 4];
    let mut n_divergent = [0_u64; 4];

    for draw_idx in 0..n_draws {
        if should_abort.is_some_and(|f| f()) {
            return Err(OracleError::DomainError {
                message: "budget exceeded during lockstep W=4 MAMS production".to_owned(),
            });
        }
        let l_steps: [usize; 4] =
            core::array::from_fn(|w| jitter_even_steps(n_leapfrog[w], &mut jitter_rngs[w]));
        let mut step_rngs: [Substream; 4] = core::array::from_fn(|w| {
            Substream::from_phase_key(prod_key, chain_ids[w], draw_idx as u64)
        });
        let (_ap, accepted, divergent) = mams_transition_4wide(
            eval,
            lp_cur,
            &metrics,
            all_diag,
            eps,
            refresh_rate,
            false,
            l_steps,
            &mut step_rngs,
            ws4,
            eval_counts,
        );
        let base = draw_idx * dim;
        for w in 0..4 {
            if accepted[w] {
                n_accepted[w] += 1;
            }
            if divergent[w] {
                n_divergent[w] += 1;
            }
            log_densities[w][draw_idx] = lp_cur[w];
            let dst = &mut draws[w][base..base + dim];
            for j in 0..dim {
                dst[j] = ws4.theta_cur[j][w];
            }
        }
    }

    let mut draws_it = draws.into_iter();
    let mut lds_it = log_densities.into_iter();
    let mut metrics_it = metrics.into_iter();
    Ok(core::array::from_fn(|w| {
        let accept_rate = if n_draws > 0 {
            (n_accepted[w] as f64) / (n_draws as f64)
        } else {
            0.0
        };
        let m = metrics_it.next().expect("4 metrics");
        MamsChainOutput {
            draws: draws_it.next().expect("4 draws"),
            log_densities: lds_it.next().expect("4 log_densities"),
            accept_rate,
            n_divergent: n_divergent[w],
            step_size: eps[w],
            scales: m.diag_scales().to_vec(),
            eval_count: eval_counts[w],
            n_leapfrog: n_leapfrog[w],
        }
    }))
}

/// Run 4 independent Adjusted MAMS chains in lockstep (`W = 4` SIMD) through full independent
/// warmup adaptation and production sampling.
///
/// Equivalent to calling [`run_mams_lockstep4_with_mode`] with
/// [`LockstepWarmupMode::Independent`].
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration, `dim < 2`, dimension mismatch, or failed
/// finite initialization.
pub fn run_mams_lockstep4<E: Batch4GradEvaluator>(
    eval: &mut E,
    initial_thetas: [&[f64]; 4],
    config: &MamsConfig,
    seed: u64,
    chain_ids: [u32; 4],
) -> Result<[MamsChainOutput; 4], OracleError> {
    run_mams_lockstep4_with_mode(
        eval,
        initial_thetas,
        config,
        seed,
        chain_ids,
        LockstepWarmupMode::Independent,
    )
}

/// Frozen superchain warmup state returned by [`run_mams_lockstep4_warmup`], ready to launch
/// zero-warmup frozen production chunks via [`run_mams_lockstep4_frozen`].
#[derive(Clone, Debug)]
pub struct MamsLockstep4WarmupState {
    /// Shared adapted diagonal-plus-low-rank metric frozen across all 4 lanes.
    pub metric: LowRankDiagMetric,
    /// Pooled position mean frozen from the slow metric-adaptation window (strictly disjoint from
    /// terminal `thetas` produced after the terminal fast step-size window).
    pub warmup_mean: Vec<f64>,
    /// Shared adapted step size frozen across all 4 lanes.
    pub step_size: f64,
    /// Shared adapted nominal leapfrog/MN2 step count frozen across all 4 lanes.
    pub n_leapfrog: usize,
    /// Shared adapted partial velocity refresh rate frozen across all 4 lanes.
    pub refresh_rate: f64,
    /// Terminal warmed-up positions for the 4 lanes.
    pub thetas: [Vec<f64>; 4],
    /// Divergence rate across the terminal diagnostic warmup window in `[0, 1]`.
    pub div_rate: f64,
    /// Mean Metropolis acceptance rate across the terminal diagnostic warmup window in `[0, 1]`.
    pub accept_rate: f64,
    /// Total oracle evaluations consumed per lane during warmup.
    pub eval_counts: [u64; 4],
}

impl MamsLockstep4WarmupState {
    /// Self-certifying geometric health check indicating whether warmup was smooth and
    /// well-conditioned for lockstep `W = 4` MAMS production sampling.
    #[must_use]
    pub fn is_smooth_for_lockstep(&self) -> bool {
        self.step_size.is_finite()
            && self.step_size > 0.0
            && self.refresh_rate.is_finite()
            && self.refresh_rate >= 0.0
            && self.div_rate.is_finite()
            && self.accept_rate.is_finite()
            && self.div_rate <= 0.02
            && self.accept_rate >= 0.45
    }
}

struct Lockstep4WarmupInternal {
    lp_cur: [f64; 4],
    metrics: [LowRankDiagMetric; 4],
    warmup_mean: Vec<f64>,
    all_diag: bool,
    eps: [f64; 4],
    adapted_ls: [usize; 4],
    refresh_rate: [f64; 4],
    ws4: MamsWorkspace4,
    eval_counts: [u64; 4],
    div_rate: f64,
    accept_rate: f64,
}

#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn run_mams_lockstep4_warmup_internal<E: Batch4GradEvaluator>(
    eval: &mut E,
    initial_thetas: [&[f64]; 4],
    config: &MamsConfig,
    seed: u64,
    chain_ids: [u32; 4],
    warmup_mode: LockstepWarmupMode,
    should_abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Lockstep4WarmupInternal, OracleError> {
    let dim = eval.dim();
    if dim < 2 {
        return Err(OracleError::DomainError {
            message: "Lockstep W=4 MAMS requires dim >= 2".to_owned(),
        });
    }
    for th in &initial_thetas {
        if th.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: th.len(),
            });
        }
    }
    validate_distinct_chain_ids(chain_ids)?;
    config.validate()?;

    let nom_n_leapfrog = config.effective_n_leapfrog(dim);
    let mut refresh_rate = [config.effective_refresh_rate(dim); 4];
    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);

    let mut ws4 = MamsWorkspace4::new(dim);
    let mut scalar_ws = MamsWorkspace::new(dim);
    let mut eval_counts = [0_u64; 4];
    let mut lp_cur = [0.0_f64; 4];
    let mut eps = [0.0_f64; 4];
    let mut inv_mass: [Vec<f64>; 4] = core::array::from_fn(|_| vec![1.0_f64; dim]);
    let mut metrics: [LowRankDiagMetric; 4] =
        core::array::from_fn(|w| LowRankDiagMetric::diagonal(&inv_mass[w]));

    // 1. Per-lane initialization + initial step-size probe.
    for w in 0..4 {
        if should_abort.is_some_and(|f| f()) {
            return Err(OracleError::DomainError {
                message: "budget exceeded during lockstep W=4 MAMS warmup initialization"
                    .to_owned(),
            });
        }
        let mut init_rng = Substream::from_phase_key(pilot_key, chain_ids[w], 0);
        lp_cur[w] = initialize_state(
            eval,
            initial_thetas[w],
            &mut init_rng,
            &mut scalar_ws,
            &mut eval_counts[w],
        )?;
        metrics[w].apply_sqrt_mass_transpose(&scalar_ws.theta_cur, &mut scalar_ws.x_cur);
        eps[w] = find_reasonable_step_size_with_abort(
            eval,
            lp_cur[w],
            &metrics[w],
            nom_n_leapfrog,
            &mut init_rng,
            &mut scalar_ws,
            &mut eval_counts[w],
            should_abort,
        )?;
        draw_unit_sphere(&mut scalar_ws.u_cur, &mut init_rng);

        MamsWorkspace4::pack_lane(&mut ws4.theta_cur, w, &scalar_ws.theta_cur);
        MamsWorkspace4::pack_lane(&mut ws4.grad_cur, w, &scalar_ws.grad_cur);
        MamsWorkspace4::pack_lane(&mut ws4.x_cur, w, &scalar_ws.x_cur);
        MamsWorkspace4::pack_lane(&mut ws4.u_cur, w, &scalar_ws.u_cur);
    }
    if warmup_mode == LockstepWarmupMode::SharedSuperchain {
        let shared_eps0 = (0.25 * eps.iter().map(|e| e.ln()).sum::<f64>())
            .exp()
            .clamp(1e-6, 50.0);
        eps = [shared_eps0; 4];
    }
    let mut all_diag = ws4.sync_diag_scales(&metrics);

    let mut r_eff = [1.0_f64; 4];
    let mut has_slow_spread = [false; 4];
    let mut warmup_mean = vec![0.0_f64; dim];
    let mut diag_steps = 0_u64;
    let mut diag_divs = 0_u64;
    let mut diag_accept_sum = 0.0_f64;

    // 2. Lockstep warmup phase.
    if config.n_warmup > 0 {
        let (slow_start, slow_end, schedule) =
            build_warmup_schedule(config.n_warmup, config.adapt_scales);
        let diag_start = if slow_end < config.n_warmup {
            let term_len = config.n_warmup - slow_end;
            slow_end + (term_len / 2)
        } else {
            config.n_warmup / 2
        };

        match warmup_mode {
            LockstepWarmupMode::Independent => {
                let mut da: [DualAveraging; 4] =
                    core::array::from_fn(|w| DualAveraging::new(eps[w], config.target_accept));
                let mut adapters: [PairedMetricAdapter; 4] =
                    core::array::from_fn(|_| PairedMetricAdapter::new(dim));

                for (step, &action) in schedule.iter().enumerate().take(config.n_warmup) {
                    if should_abort.is_some_and(|f| f()) {
                        return Err(OracleError::DomainError {
                            message: "budget exceeded during lockstep W=4 MAMS warmup".to_owned(),
                        });
                    }
                    let mut step_rngs: [Substream; 4] = core::array::from_fn(|w| {
                        Substream::from_phase_key(pilot_key, chain_ids[w], (step + 1) as u64)
                    });
                    let in_slow_window = step >= slow_start && step < slow_end;

                    if step == slow_start {
                        let lps_sync =
                            eval.log_density_grad_4wide(&ws4.theta_cur, &mut ws4.grad_prop);
                        for w in 0..4 {
                            eval_counts[w] += 1;
                            if lps_sync[w].is_finite()
                                && (0..dim).all(|j| ws4.grad_prop[j][w].is_finite())
                            {
                                lp_cur[w] = lps_sync[w];
                                for j in 0..dim {
                                    ws4.grad_cur[j][w] = ws4.grad_prop[j][w];
                                }
                            }
                        }
                    }

                    let (accept_probs, _accepted, divergent) = mams_transition_4wide(
                        eval,
                        &mut lp_cur,
                        &metrics,
                        all_diag,
                        eps,
                        refresh_rate,
                        in_slow_window,
                        [nom_n_leapfrog; 4],
                        &mut step_rngs,
                        &mut ws4,
                        &mut eval_counts,
                    );

                    if step >= diag_start {
                        diag_steps += 4;
                        for w in 0..4 {
                            diag_divs += u64::from(divergent[w]);
                            diag_accept_sum += accept_probs[w];
                        }
                    }

                    if in_slow_window {
                        for w in 0..4 {
                            MamsWorkspace4::unpack_lane(&ws4.theta_cur, w, &mut ws4.s_theta);
                            MamsWorkspace4::unpack_lane(&ws4.grad_cur, w, &mut ws4.s_grad);
                            adapters[w].push(&ws4.s_theta, &ws4.s_grad, divergent[w]);
                        }
                    }

                    if step < diag_start {
                        for w in 0..4 {
                            eps[w] = da[w].update(accept_probs[w]);
                            if step + 1 == diag_start {
                                eps[w] = da[w].final_step_size();
                            }
                        }
                    }

                    match action {
                        SlowWindowAction::None => {}
                        SlowWindowAction::RefreshKeep => {
                            for w in 0..4 {
                                let old_log_det = metrics[w].log_det_inv_mass();
                                adapters[w].write_fisher_inv_mass(&mut inv_mass[w]);
                                metrics[w] = LowRankDiagMetric::fit_from_history(
                                    adapters[w].pos_hist(),
                                    adapters[w].grad_hist(),
                                    &inv_mass[w],
                                );
                                MamsWorkspace4::unpack_lane(&ws4.theta_cur, w, &mut ws4.s_theta);
                                metrics[w].apply_sqrt_mass_transpose(&ws4.s_theta, &mut ws4.s_x);
                                MamsWorkspace4::pack_lane(&mut ws4.x_cur, w, &ws4.s_x);
                                let scale_ratio = metric_scale_ratio(
                                    old_log_det,
                                    metrics[w].log_det_inv_mass(),
                                    dim,
                                )
                                .clamp(0.5, 2.0);
                                eps[w] = (eps[w] * scale_ratio).clamp(1e-6, 50.0);
                                da[w].shift_scale(scale_ratio);
                            }
                            all_diag = ws4.sync_diag_scales(&metrics);
                        }
                        SlowWindowAction::InstallAndReset => {
                            for w in 0..4 {
                                let old_log_det = metrics[w].log_det_inv_mass();
                                adapters[w].write_fisher_inv_mass(&mut inv_mass[w]);
                                metrics[w] = LowRankDiagMetric::fit_from_history(
                                    adapters[w].pos_hist(),
                                    adapters[w].grad_hist(),
                                    &inv_mass[w],
                                );
                                r_eff[w] = compute_whitened_rms_radius(
                                    adapters[w].pos_hist(),
                                    &metrics[w],
                                    &mut ws4.s_x,
                                );
                                has_slow_spread[w] = true;
                                if step + 1 == slow_end && config.refresh_rate == 0.0 {
                                    refresh_rate[w] = adapt_refresh_rate(r_eff[w], dim);
                                }
                                adapters[w].reset();
                                MamsWorkspace4::unpack_lane(&ws4.theta_cur, w, &mut ws4.s_theta);
                                metrics[w].apply_sqrt_mass_transpose(&ws4.s_theta, &mut ws4.s_x);
                                MamsWorkspace4::pack_lane(&mut ws4.x_cur, w, &ws4.s_x);

                                let raw_ratio = metric_scale_ratio(
                                    old_log_det,
                                    metrics[w].log_det_inv_mass(),
                                    dim,
                                );
                                if (0.4..=2.5).contains(&raw_ratio) {
                                    eps[w] = (eps[w] * raw_ratio).clamp(1e-6, 50.0);
                                    da[w].soft_recenter(eps[w]);
                                } else {
                                    scalar_ws.theta_cur.copy_from_slice(&ws4.s_theta);
                                    scalar_ws.x_cur.copy_from_slice(&ws4.s_x);
                                    let refreshed_eps = find_reasonable_step_size_with_abort(
                                        eval,
                                        lp_cur[w],
                                        &metrics[w],
                                        nom_n_leapfrog,
                                        &mut step_rngs[w],
                                        &mut scalar_ws,
                                        &mut eval_counts[w],
                                        should_abort,
                                    )?;
                                    da[w].reset(refreshed_eps);
                                    eps[w] = refreshed_eps;
                                }
                                draw_unit_sphere(&mut ws4.s_u, &mut step_rngs[w]);
                                MamsWorkspace4::pack_lane(&mut ws4.u_cur, w, &ws4.s_u);
                            }
                            all_diag = ws4.sync_diag_scales(&metrics);
                        }
                    }
                }

                for w in 0..4 {
                    eps[w] = da[w].final_step_size();
                }
            }
            LockstepWarmupMode::SharedSuperchain => {
                // Single shared DualAveraging + PairedMetricAdapter pooled across all 4 subchains
                // so the entire superchain freezes one shared `(eps, metric, L, refresh_rate)`.
                let mut da_shared = DualAveraging::new(eps[0], config.target_accept);
                let mut adapter_shared = PairedMetricAdapter::new(dim);
                let mut shared_inv_mass = vec![1.0_f64; dim];

                for (step, &action) in schedule.iter().enumerate().take(config.n_warmup) {
                    if should_abort.is_some_and(|f| f()) {
                        return Err(OracleError::DomainError {
                            message: "budget exceeded during lockstep W=4 MAMS warmup".to_owned(),
                        });
                    }
                    let mut step_rngs: [Substream; 4] = core::array::from_fn(|w| {
                        Substream::from_phase_key(pilot_key, chain_ids[w], (step + 1) as u64)
                    });
                    let in_slow_window = step >= slow_start && step < slow_end;

                    if step == slow_start {
                        let lps_sync =
                            eval.log_density_grad_4wide(&ws4.theta_cur, &mut ws4.grad_prop);
                        for w in 0..4 {
                            eval_counts[w] += 1;
                            if lps_sync[w].is_finite()
                                && (0..dim).all(|j| ws4.grad_prop[j][w].is_finite())
                            {
                                lp_cur[w] = lps_sync[w];
                                for j in 0..dim {
                                    ws4.grad_cur[j][w] = ws4.grad_prop[j][w];
                                }
                            }
                        }
                    }

                    let (accept_probs, _accepted, divergent) = mams_transition_4wide(
                        eval,
                        &mut lp_cur,
                        &metrics,
                        all_diag,
                        eps,
                        refresh_rate,
                        in_slow_window,
                        [nom_n_leapfrog; 4],
                        &mut step_rngs,
                        &mut ws4,
                        &mut eval_counts,
                    );

                    if step >= diag_start {
                        diag_steps += 4;
                        for w in 0..4 {
                            diag_divs += u64::from(divergent[w]);
                            diag_accept_sum += accept_probs[w];
                        }
                    }

                    if in_slow_window {
                        for (w, &div_w) in divergent.iter().enumerate() {
                            MamsWorkspace4::unpack_lane(&ws4.theta_cur, w, &mut ws4.s_theta);
                            MamsWorkspace4::unpack_lane(&ws4.grad_cur, w, &mut ws4.s_grad);
                            adapter_shared.push(&ws4.s_theta, &ws4.s_grad, div_w);
                        }
                    }

                    if step < diag_start {
                        let mean_ap = 0.25 * accept_probs.iter().sum::<f64>();
                        let next_eps = da_shared.update(mean_ap);
                        let eps_step = if step + 1 == diag_start {
                            da_shared.final_step_size()
                        } else {
                            next_eps
                        };
                        eps = [eps_step; 4];
                    }

                    match action {
                        SlowWindowAction::None => {}
                        SlowWindowAction::RefreshKeep => {
                            let old_log_det = metrics[0].log_det_inv_mass();
                            if adapter_shared.pos_count() > 0 {
                                warmup_mean.copy_from_slice(adapter_shared.pos_mean());
                            }
                            adapter_shared.write_fisher_inv_mass(&mut shared_inv_mass);
                            let shared_metric = LowRankDiagMetric::fit_from_history(
                                adapter_shared.pos_hist(),
                                adapter_shared.grad_hist(),
                                &shared_inv_mass,
                            );
                            let scale_ratio = metric_scale_ratio(
                                old_log_det,
                                shared_metric.log_det_inv_mass(),
                                dim,
                            )
                            .clamp(0.5, 2.0);
                            let new_eps = (eps[0] * scale_ratio).clamp(1e-6, 50.0);
                            da_shared.shift_scale(scale_ratio);
                            eps = [new_eps; 4];
                            for (w, metric_w) in metrics.iter_mut().enumerate() {
                                *metric_w = shared_metric.clone();
                                MamsWorkspace4::unpack_lane(&ws4.theta_cur, w, &mut ws4.s_theta);
                                metric_w.apply_sqrt_mass_transpose(&ws4.s_theta, &mut ws4.s_x);
                                MamsWorkspace4::pack_lane(&mut ws4.x_cur, w, &ws4.s_x);
                            }
                            all_diag = ws4.sync_diag_scales(&metrics);
                        }
                        SlowWindowAction::InstallAndReset => {
                            let old_log_det = metrics[0].log_det_inv_mass();
                            if adapter_shared.pos_count() > 0 {
                                warmup_mean.copy_from_slice(adapter_shared.pos_mean());
                            }
                            adapter_shared.write_fisher_inv_mass(&mut shared_inv_mass);
                            let shared_metric = LowRankDiagMetric::fit_from_history(
                                adapter_shared.pos_hist(),
                                adapter_shared.grad_hist(),
                                &shared_inv_mass,
                            );
                            let shared_r_eff = compute_whitened_rms_radius(
                                adapter_shared.pos_hist(),
                                &shared_metric,
                                &mut ws4.s_x,
                            );
                            r_eff = [shared_r_eff; 4];
                            has_slow_spread = [true; 4];
                            if step + 1 == slow_end && config.refresh_rate == 0.0 {
                                refresh_rate = [adapt_refresh_rate(shared_r_eff, dim); 4];
                            }
                            adapter_shared.reset();

                            let raw_ratio = metric_scale_ratio(
                                old_log_det,
                                shared_metric.log_det_inv_mass(),
                                dim,
                            );
                            for (w, metric_w) in metrics.iter_mut().enumerate() {
                                *metric_w = shared_metric.clone();
                                MamsWorkspace4::unpack_lane(&ws4.theta_cur, w, &mut ws4.s_theta);
                                metric_w.apply_sqrt_mass_transpose(&ws4.s_theta, &mut ws4.s_x);
                                MamsWorkspace4::pack_lane(&mut ws4.x_cur, w, &ws4.s_x);
                            }
                            if (0.4..=2.5).contains(&raw_ratio) {
                                let new_eps = (eps[0] * raw_ratio).clamp(1e-6, 50.0);
                                da_shared.soft_recenter(new_eps);
                                eps = [new_eps; 4];
                            } else {
                                MamsWorkspace4::unpack_lane(&ws4.theta_cur, 0, &mut ws4.s_theta);
                                MamsWorkspace4::unpack_lane(&ws4.x_cur, 0, &mut ws4.s_x);
                                scalar_ws.theta_cur.copy_from_slice(&ws4.s_theta);
                                scalar_ws.x_cur.copy_from_slice(&ws4.s_x);
                                let refreshed_eps = find_reasonable_step_size_with_abort(
                                    eval,
                                    lp_cur[0],
                                    &metrics[0],
                                    nom_n_leapfrog,
                                    &mut step_rngs[0],
                                    &mut scalar_ws,
                                    &mut eval_counts[0],
                                    should_abort,
                                )?;
                                da_shared.reset(refreshed_eps);
                                eps = [refreshed_eps; 4];
                            }
                            for (w, rng_w) in step_rngs.iter_mut().enumerate() {
                                draw_unit_sphere(&mut ws4.s_u, rng_w);
                                MamsWorkspace4::pack_lane(&mut ws4.u_cur, w, &ws4.s_u);
                            }
                            all_diag = ws4.sync_diag_scales(&metrics);
                        }
                    }
                }

                let final_eps = da_shared.final_step_size();
                eps = [final_eps; 4];
            }
        }
    }

    // Freeze adapted `(n_leapfrog, refresh_rate)` per lane before production (identical across
    // all 4 lanes in `SharedSuperchain`; independent per lane in `Independent`).
    let mut adapted_ls = [nom_n_leapfrog; 4];
    for w in 0..4 {
        if config.n_leapfrog_steps > 0 {
            adapted_ls[w] = config.n_leapfrog_steps;
        } else if config.n_warmup > 0 && has_slow_spread[w] {
            adapted_ls[w] = adapt_n_leapfrog(r_eff[w], dim, eps[w], nom_n_leapfrog);
        }
        if config.refresh_rate > 0.0 {
            refresh_rate[w] = config.refresh_rate;
        } else if config.n_warmup > 0 && has_slow_spread[w] {
            refresh_rate[w] = adapt_refresh_rate(r_eff[w], dim);
        }
    }

    let div_rate = if diag_steps > 0 {
        diag_divs as f64 / diag_steps as f64
    } else {
        0.0
    };
    let accept_rate = if diag_steps > 0 {
        diag_accept_sum / diag_steps as f64
    } else {
        config.target_accept
    };

    Ok(Lockstep4WarmupInternal {
        lp_cur,
        metrics,
        warmup_mean,
        all_diag,
        eps,
        adapted_ls,
        refresh_rate,
        ws4,
        eval_counts,
        div_rate,
        accept_rate,
    })
}

/// Run lockstep `W = 4` MAMS warmup in [`LockstepWarmupMode::SharedSuperchain`] mode and return
/// the frozen shared superchain hyperparameters and terminal lane positions.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration, `dim < 2`, dimension mismatch, duplicate
/// `chain_ids`, or failed finite initialization.
pub fn run_mams_lockstep4_warmup<E: Batch4GradEvaluator>(
    eval: &mut E,
    initial_thetas: [&[f64]; 4],
    config: &MamsConfig,
    seed: u64,
    chain_ids: [u32; 4],
) -> Result<MamsLockstep4WarmupState, OracleError> {
    run_mams_lockstep4_warmup_with_abort(eval, initial_thetas, config, seed, chain_ids, None)
}

/// Run lockstep `W = 4` MAMS warmup in [`LockstepWarmupMode::SharedSuperchain`] mode with an
/// optional mid-phase abort predicate (e.g., shared `max_evals` / `max_seconds` deadline).
///
/// If `should_abort` returns `true` before initialization or before any warmup step, warmup
/// aborts cleanly with `Err(OracleError::DomainError { .. })`.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration, `dim < 2`, dimension mismatch, duplicate
/// `chain_ids`, failed finite initialization, or mid-phase budget abort.
pub fn run_mams_lockstep4_warmup_with_abort<E: Batch4GradEvaluator>(
    eval: &mut E,
    initial_thetas: [&[f64]; 4],
    config: &MamsConfig,
    seed: u64,
    chain_ids: [u32; 4],
    should_abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<MamsLockstep4WarmupState, OracleError> {
    let dim = eval.dim();
    let warm = run_mams_lockstep4_warmup_internal(
        eval,
        initial_thetas,
        config,
        seed,
        chain_ids,
        LockstepWarmupMode::SharedSuperchain,
        should_abort,
    )?;
    let thetas: [Vec<f64>; 4] = core::array::from_fn(|w| {
        let mut t = vec![0.0_f64; dim];
        MamsWorkspace4::unpack_lane(&warm.ws4.theta_cur, w, &mut t);
        t
    });
    Ok(MamsLockstep4WarmupState {
        metric: warm.metrics[0].clone(),
        warmup_mean: warm.warmup_mean,
        step_size: warm.eps[0],
        n_leapfrog: warm.adapted_ls[0],
        refresh_rate: warm.refresh_rate[0],
        thetas,
        div_rate: warm.div_rate,
        accept_rate: warm.accept_rate,
        eval_counts: warm.eval_counts,
    })
}

/// Run 4 Adjusted MAMS chains in lockstep (`W = 4` SIMD) with explicit [`LockstepWarmupMode`]
/// (`Independent` per-lane warmup or `SharedSuperchain` pooled warmup for Margossian et al.
/// 2024 nested-$\widehat{R}$).
///
/// During production, topology, metric(s), step size(s), and refresh rate(s) are strictly
/// frozen and every transition preserves exact $K^{\otimes 4}$ product invariance.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration, `dim < 2`, dimension mismatch, or failed
/// finite initialization.
pub fn run_mams_lockstep4_with_mode<E: Batch4GradEvaluator>(
    eval: &mut E,
    initial_thetas: [&[f64]; 4],
    config: &MamsConfig,
    seed: u64,
    chain_ids: [u32; 4],
    warmup_mode: LockstepWarmupMode,
) -> Result<[MamsChainOutput; 4], OracleError> {
    let mut warm = run_mams_lockstep4_warmup_internal(
        eval,
        initial_thetas,
        config,
        seed,
        chain_ids,
        warmup_mode,
        None,
    )?;

    // 3. Frozen lockstep production phase (exact (\mathbb{E}_L K_L)^{\otimes 4} product invariance).
    run_frozen_production_4wide(
        eval,
        &mut warm.lp_cur,
        warm.metrics,
        warm.all_diag,
        warm.eps,
        warm.adapted_ls,
        warm.refresh_rate,
        config.n_draws,
        seed,
        chain_ids,
        &mut warm.ws4,
        &mut warm.eval_counts,
        None,
    )
}

/// Run 4 lockstep `W = 4` MAMS production chains directly under caller-supplied frozen
/// hyperparameters `(metric, step_size, n_leapfrog, refresh_rate)` with zero warmup.
///
/// Designed for Margossian et al. (2024) nested-$\widehat{R}$ superchains and chunked
/// target-ESS production (`#392` Part 2), guaranteeing exact $K^{\otimes 4}$ product
/// invariance and strict per-lane isolation.
///
/// # Errors
/// Returns [`OracleError`] on invalid hyperparameters, `dim < 2`, dimension mismatch, or
/// failed finite initialization.
#[allow(clippy::too_many_arguments)]
pub fn run_mams_lockstep4_frozen<E: Batch4GradEvaluator>(
    eval: &mut E,
    initial_thetas: [&[f64]; 4],
    metric: &LowRankDiagMetric,
    step_size: f64,
    n_leapfrog: usize,
    refresh_rate: f64,
    n_draws: usize,
    seed: u64,
    chain_ids: [u32; 4],
) -> Result<[MamsChainOutput; 4], OracleError> {
    run_mams_lockstep4_frozen_with_abort(
        eval,
        initial_thetas,
        metric,
        step_size,
        n_leapfrog,
        refresh_rate,
        n_draws,
        seed,
        chain_ids,
        None,
    )
}

/// Run 4 lockstep `W = 4` MAMS production chains under caller-supplied frozen hyperparameters
/// with an optional mid-phase abort predicate (e.g., shared `max_evals` / `max_seconds` deadline).
///
/// If `should_abort` returns `true` before initialization or before any draw, execution aborts
/// cleanly with `Err(OracleError::DomainError { .. })` so no truncated/mid-chunk-peeked draws
/// are ever returned.
///
/// # Errors
/// Returns [`OracleError`] on invalid hyperparameters, `dim < 2`, dimension mismatch, failed
/// finite initialization, or mid-phase budget abort.
#[allow(clippy::too_many_arguments)]
pub fn run_mams_lockstep4_frozen_with_abort<E: Batch4GradEvaluator>(
    eval: &mut E,
    initial_thetas: [&[f64]; 4],
    metric: &LowRankDiagMetric,
    step_size: f64,
    n_leapfrog: usize,
    refresh_rate: f64,
    n_draws: usize,
    seed: u64,
    chain_ids: [u32; 4],
    should_abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<[MamsChainOutput; 4], OracleError> {
    let dim = eval.dim();
    if dim < 2 {
        return Err(OracleError::DomainError {
            message: "Lockstep W=4 MAMS requires dim >= 2".to_owned(),
        });
    }
    validate_distinct_chain_ids(chain_ids)?;
    if metric.dim() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: metric.dim(),
        });
    }
    if !step_size.is_finite() || step_size <= 0.0 {
        return Err(OracleError::DomainError {
            message: format!("step_size must be positive and finite, got {step_size}"),
        });
    }
    if !refresh_rate.is_finite() || refresh_rate < 0.0 {
        return Err(OracleError::DomainError {
            message: format!("refresh_rate must be non-negative and finite, got {refresh_rate}"),
        });
    }
    for th in &initial_thetas {
        if th.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: th.len(),
            });
        }
    }

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let mut ws4 = MamsWorkspace4::new(dim);
    let mut scalar_ws = MamsWorkspace::new(dim);
    let mut eval_counts = [0_u64; 4];
    let mut lp_cur = [0.0_f64; 4];
    let metrics: [LowRankDiagMetric; 4] = core::array::from_fn(|_| metric.clone());

    for w in 0..4 {
        if should_abort.is_some_and(|f| f()) {
            return Err(OracleError::DomainError {
                message: "budget exceeded during lockstep W=4 MAMS initialization".to_owned(),
            });
        }
        let mut init_rng = Substream::from_phase_key(pilot_key, chain_ids[w], 0);
        lp_cur[w] = initialize_state(
            eval,
            initial_thetas[w],
            &mut init_rng,
            &mut scalar_ws,
            &mut eval_counts[w],
        )?;
        metrics[w].apply_sqrt_mass_transpose(&scalar_ws.theta_cur, &mut scalar_ws.x_cur);
        draw_unit_sphere(&mut scalar_ws.u_cur, &mut init_rng);

        MamsWorkspace4::pack_lane(&mut ws4.theta_cur, w, &scalar_ws.theta_cur);
        MamsWorkspace4::pack_lane(&mut ws4.grad_cur, w, &scalar_ws.grad_cur);
        MamsWorkspace4::pack_lane(&mut ws4.x_cur, w, &scalar_ws.x_cur);
        MamsWorkspace4::pack_lane(&mut ws4.u_cur, w, &scalar_ws.u_cur);
    }
    let all_diag = ws4.sync_diag_scales(&metrics);
    let shared_n_leapfrog = n_leapfrog.max(2);

    run_frozen_production_4wide(
        eval,
        &mut lp_cur,
        metrics,
        all_diag,
        [step_size; 4],
        [shared_n_leapfrog; 4],
        [refresh_rate; 4],
        n_draws,
        seed,
        chain_ids,
        &mut ws4,
        &mut eval_counts,
        should_abort,
    )
}

#[cfg(test)]
mod tests {
    use numenomics_core::oracle::{DensityEvaluator, EvalOutcome};

    use super::*;
    use crate::mams::run_mams_chain;

    /// 10D correlated Gaussian `N(mu, Sigma)` where `Sigma = D R D` with AR(1) correlation `rho`
    /// and anisotropic marginal scales `stds`.
    struct CorrelatedGaussianEval {
        dim: usize,
        means: Vec<f64>,
        /// Row-major `dim x dim` precision matrix `P = Sigma^{-1}`.
        prec: Vec<f64>,
        /// Row-major `dim x dim` covariance matrix `Sigma` (for analytic moment assertions).
        cov: Vec<f64>,
    }

    impl CorrelatedGaussianEval {
        fn ar1(dim: usize, rho: f64, stds: &[f64], means: &[f64]) -> Self {
            assert_eq!(stds.len(), dim);
            assert_eq!(means.len(), dim);
            // Exact closed-form tridiagonal inverse of AR(1) correlation matrix:
            // R_inv[i, i] = (1 + rho^2)/(1 - rho^2) for interior, 1/(1 - rho^2) for endpoints,
            // R_inv[i, i±1] = -rho/(1 - rho^2).
            let mut cov = vec![0.0_f64; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let dist = i32::try_from(i.abs_diff(j)).expect("small dim");
                    cov[i * dim + j] = stds[i] * stds[j] * rho.powi(dist);
                }
            }
            let denom = 1.0 - rho * rho;
            let mut prec = vec![0.0_f64; dim * dim];
            for i in 0..dim {
                let diag = if i == 0 || i + 1 == dim {
                    1.0 / denom
                } else {
                    (1.0 + rho * rho) / denom
                };
                prec[i * dim + i] = diag / (stds[i] * stds[i]);
                if i + 1 < dim {
                    let off = (-rho / denom) / (stds[i] * stds[i + 1]);
                    prec[i * dim + (i + 1)] = off;
                    prec[(i + 1) * dim + i] = off;
                }
            }
            Self {
                dim,
                means: means.to_vec(),
                prec,
                cov,
            }
        }

        fn eval_scalar(&self, theta: &[f64], grad: Option<&mut [f64]>) -> f64 {
            let d = self.dim;
            let mut quad = 0.0_f64;
            if let Some(g) = grad {
                for i in 0..d {
                    let row = &self.prec[i * d..(i + 1) * d];
                    let mut p_diff = 0.0_f64;
                    for j in 0..d {
                        p_diff += row[j] * (theta[j] - self.means[j]);
                    }
                    g[i] = -p_diff;
                    quad += (theta[i] - self.means[i]) * p_diff;
                }
            } else {
                for i in 0..d {
                    let row = &self.prec[i * d..(i + 1) * d];
                    let mut p_diff = 0.0_f64;
                    for j in 0..d {
                        p_diff += row[j] * (theta[j] - self.means[j]);
                    }
                    quad += (theta[i] - self.means[i]) * p_diff;
                }
            }
            -0.5 * quad
        }
    }

    impl DensityEvaluator for CorrelatedGaussianEval {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let lp = self.eval_scalar(theta, None);
            Ok(if lp.is_finite() {
                EvalOutcome::Finite(lp)
            } else {
                EvalOutcome::OutsideSupport
            })
        }
    }

    impl GradEvaluator for CorrelatedGaussianEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let lp = self.eval_scalar(theta, Some(grad_out));
            Ok(if lp.is_finite() {
                EvalOutcome::Finite(lp)
            } else {
                grad_out.fill(0.0);
                EvalOutcome::OutsideSupport
            })
        }
    }

    impl Batch4GradEvaluator for CorrelatedGaussianEval {
        fn log_density_4wide(&mut self, theta4: &[[f64; 4]]) -> [f64; 4] {
            let d = self.dim;
            let mut quad = [0.0_f64; 4];
            for i in 0..d {
                let row = &self.prec[i * d..(i + 1) * d];
                let mut p_diff = [0.0_f64; 4];
                for j in 0..d {
                    let pij = row[j];
                    let mj = self.means[j];
                    for w in 0..4 {
                        p_diff[w] += pij * (theta4[j][w] - mj);
                    }
                }
                let mi = self.means[i];
                for w in 0..4 {
                    quad[w] += (theta4[i][w] - mi) * p_diff[w];
                }
            }
            [
                -0.5 * quad[0],
                -0.5 * quad[1],
                -0.5 * quad[2],
                -0.5 * quad[3],
            ]
        }

        fn log_density_grad_4wide(
            &mut self,
            theta4: &[[f64; 4]],
            grad4: &mut [[f64; 4]],
        ) -> [f64; 4] {
            let d = self.dim;
            let mut quad = [0.0_f64; 4];
            for i in 0..d {
                let row = &self.prec[i * d..(i + 1) * d];
                let mut p_diff = [0.0_f64; 4];
                for j in 0..d {
                    let pij = row[j];
                    let mj = self.means[j];
                    for w in 0..4 {
                        p_diff[w] += pij * (theta4[j][w] - mj);
                    }
                }
                let mi = self.means[i];
                for w in 0..4 {
                    grad4[i][w] = -p_diff[w];
                    quad[w] += (theta4[i][w] - mi) * p_diff[w];
                }
            }
            [
                -0.5 * quad[0],
                -0.5 * quad[1],
                -0.5 * quad[2],
                -0.5 * quad[3],
            ]
        }
    }

    /// Wrapper that poisons ONLY lane 1 in 4-wide calls (alternating `OutsideSupport`, `NaN`,
    /// and extreme gradient triggering `delta > 1.0` / divergence) to prove strict bit-for-bit
    /// isolation of lanes 0, 2, and 3.
    struct PoisonLane1Eval {
        inner: CorrelatedGaussianEval,
        poison_enabled: bool,
        call_idx: usize,
    }

    impl DensityEvaluator for PoisonLane1Eval {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            self.inner.log_density(theta)
        }
    }

    impl GradEvaluator for PoisonLane1Eval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            self.inner.log_density_grad(theta, grad_out)
        }
    }

    impl Batch4GradEvaluator for PoisonLane1Eval {
        fn log_density_4wide(&mut self, theta4: &[[f64; 4]]) -> [f64; 4] {
            let mut lps = self.inner.log_density_4wide(theta4);
            if self.poison_enabled {
                self.call_idx += 1;
                match self.call_idx % 3 {
                    0 => lps[1] = f64::NEG_INFINITY,
                    1 => lps[1] = f64::NAN,
                    _ => lps[1] += 5_000.0, // forces `|delta_e| > MAX_DELTA_E`
                }
            }
            lps
        }

        fn log_density_grad_4wide(
            &mut self,
            theta4: &[[f64; 4]],
            grad4: &mut [[f64; 4]],
        ) -> [f64; 4] {
            let mut lps = self.inner.log_density_grad_4wide(theta4, grad4);
            if self.poison_enabled {
                self.call_idx += 1;
                match self.call_idx % 4 {
                    0 => {
                        lps[1] = f64::NEG_INFINITY;
                        for g in grad4.iter_mut() {
                            g[1] = 0.0;
                        }
                    }
                    1 => {
                        lps[1] = f64::NAN;
                        for g in grad4.iter_mut() {
                            g[1] = f64::NAN;
                        }
                    }
                    2 => {
                        // Huge finite gradient on lane 1 -> triggers `delta[1] > 1.0` exact
                        // hyperbolic branch & rapidity guard while lanes 0, 2, 3 stay small-delta!
                        for g in grad4.iter_mut() {
                            g[1] = 1e6;
                        }
                    }
                    _ => {
                        // Moderate large gradient (`delta[1] ~ 2.0`) that stays finite so lane 1
                        // exercises the exact hyperbolic branch without immediately aborting.
                        for g in grad4.iter_mut() {
                            g[1] = 25.0;
                        }
                    }
                }
            }
            lps
        }
    }

    /// Non-centered hierarchical normal model (`D = 12`: `mu, log_tau, z[0..10]`) for
    /// posterior moment parity against scalar MAMS.
    struct HierarchicalNormalEval {
        y: Vec<f64>,
        sigma_y: f64,
    }

    impl HierarchicalNormalEval {
        fn new() -> Self {
            Self {
                y: vec![1.8, 0.4, 2.3, -0.2, 1.1, 0.9, 1.5, 2.0, 0.2, 1.4],
                sigma_y: 0.75,
            }
        }

        fn eval_scalar(&self, theta: &[f64], grad: Option<&mut [f64]>) -> f64 {
            let j = self.y.len();
            let mu = theta[0];
            let log_tau = theta[1];
            let tau = log_tau.exp();
            if !tau.is_finite() || tau == 0.0 {
                if let Some(g) = grad {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }
            let inv_sy2 = 1.0 / (self.sigma_y * self.sigma_y);
            // Priors: mu ~ N(0, 2^2), log_tau ~ N(0, 1^2), z_i ~ N(0, 1)
            let mut lp = -0.5 * (mu * mu) / 4.0 - 0.5 * (log_tau * log_tau);
            let mut g_mu = -mu / 4.0;
            let mut g_lt = -log_tau;
            if let Some(g) = grad {
                for i in 0..j {
                    let zi = theta[2 + i];
                    let eta = mu + tau * zi;
                    let r = self.y[i] - eta;
                    lp += -0.5 * zi * zi - 0.5 * r * r * inv_sy2;
                    let dr = r * inv_sy2;
                    g_mu += dr;
                    g_lt += dr * tau * zi;
                    g[2 + i] = -zi + dr * tau;
                }
                g[0] = g_mu;
                g[1] = g_lt;
            } else {
                for i in 0..j {
                    let zi = theta[2 + i];
                    let eta = mu + tau * zi;
                    let r = self.y[i] - eta;
                    lp += -0.5 * zi * zi - 0.5 * r * r * inv_sy2;
                }
            }
            lp
        }
    }

    impl DensityEvaluator for HierarchicalNormalEval {
        fn dim(&self) -> usize {
            2 + self.y.len()
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let lp = self.eval_scalar(theta, None);
            Ok(if lp.is_finite() {
                EvalOutcome::Finite(lp)
            } else {
                EvalOutcome::OutsideSupport
            })
        }
    }

    impl GradEvaluator for HierarchicalNormalEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let lp = self.eval_scalar(theta, Some(grad_out));
            Ok(if lp.is_finite() {
                EvalOutcome::Finite(lp)
            } else {
                grad_out.fill(0.0);
                EvalOutcome::OutsideSupport
            })
        }
    }

    impl Batch4GradEvaluator for HierarchicalNormalEval {
        fn log_density_4wide(&mut self, theta4: &[[f64; 4]]) -> [f64; 4] {
            let mut lps = [0.0; 4];
            let mut th = vec![0.0; self.dim()];
            for w in 0..4 {
                for j in 0..self.dim() {
                    th[j] = theta4[j][w];
                }
                lps[w] = self.eval_scalar(&th, None);
            }
            lps
        }

        fn log_density_grad_4wide(
            &mut self,
            theta4: &[[f64; 4]],
            grad4: &mut [[f64; 4]],
        ) -> [f64; 4] {
            let mut lps = [0.0; 4];
            let mut th = vec![0.0; self.dim()];
            let mut g = vec![0.0; self.dim()];
            for w in 0..4 {
                for j in 0..self.dim() {
                    th[j] = theta4[j][w];
                }
                lps[w] = self.eval_scalar(&th, Some(&mut g));
                for j in 0..self.dim() {
                    grad4[j][w] = g[j];
                }
            }
            lps
        }
    }

    #[test]
    fn lane_isolation_bit_for_bit_under_outside_support_and_divergence() {
        let dim = 10;
        let stds = vec![0.6, 0.8, 1.0, 1.2, 1.5, 0.7, 1.1, 0.9, 1.3, 1.0];
        let means = vec![0.5, -0.3, 1.0, 0.0, -0.8, 0.2, 0.7, -0.4, 0.9, -0.1];
        let metric = LowRankDiagMetric::diagonal(&stds);
        let inits: [Vec<f64>; 4] = [
            vec![0.1; dim],
            vec![-0.2; dim],
            vec![0.3; dim],
            vec![-0.1; dim],
        ];
        let refs: [&[f64]; 4] = [&inits[0], &inits[1], &inits[2], &inits[3]];

        let mut clean_eval = PoisonLane1Eval {
            inner: CorrelatedGaussianEval::ar1(dim, 0.65, &stds, &means),
            poison_enabled: false,
            call_idx: 0,
        };
        let mut poison_eval = PoisonLane1Eval {
            inner: CorrelatedGaussianEval::ar1(dim, 0.65, &stds, &means),
            poison_enabled: true,
            call_idx: 0,
        };

        let clean_out = run_mams_lockstep4_frozen(
            &mut clean_eval,
            refs,
            &metric,
            0.35,
            6,
            0.25,
            120,
            20_270_102,
            [0, 1, 2, 3],
        )
        .expect("clean frozen lockstep4");
        let poison_out = run_mams_lockstep4_frozen(
            &mut poison_eval,
            refs,
            &metric,
            0.35,
            6,
            0.25,
            120,
            20_270_102,
            [0, 1, 2, 3],
        )
        .expect("poisoned frozen lockstep4");

        // Lane 1 MUST have observed divergences/rejections under poisoning.
        assert!(
            poison_out[1].n_divergent > 0,
            "expected poisoned lane 1 to record divergences"
        );
        // Lanes 0, 2, 3 MUST be bit-for-bit identical to the clean run!
        for w in [0, 2, 3] {
            assert_eq!(
                poison_out[w].draws.len(),
                clean_out[w].draws.len(),
                "lane {w} draw length mismatch"
            );
            for (idx, (&a, &b)) in poison_out[w]
                .draws
                .iter()
                .zip(&clean_out[w].draws)
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "lane {w} draw[{idx}] drifted under lane-1 poison: {a} vs {b}"
                );
            }
            for (idx, (&a, &b)) in poison_out[w]
                .log_densities
                .iter()
                .zip(&clean_out[w].log_densities)
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "lane {w} log_density[{idx}] drifted under lane-1 poison"
                );
            }
            assert_eq!(
                poison_out[w].accept_rate.to_bits(),
                clean_out[w].accept_rate.to_bits()
            );
            assert_eq!(poison_out[w].n_divergent, clean_out[w].n_divergent);
            assert_eq!(poison_out[w].eval_count, clean_out[w].eval_count);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn symmetric_divergence_and_rapidity_guards_reject_both_signs_per_lane() {
        // 1. Symmetric divergence guard `|delta_e| <= MAX_DELTA_E`:
        //    Inject `lp_prop - lp_cur = +2000` (delta_e = -2000 < -MAX_DELTA_E) on lane 1 and
        //    `lp_prop - lp_cur = -2000` (delta_e = +2000 > +MAX_DELTA_E) on lane 2; BOTH must be
        //    rejected as divergent while lanes 0 and 3 remain non-divergent.
        struct EnergyJumpEval {
            jump: [f64; 4],
        }
        impl DensityEvaluator for EnergyJumpEval {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&mut self, _: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
                Ok(EvalOutcome::Finite(0.0))
            }
        }
        impl GradEvaluator for EnergyJumpEval {
            fn log_density_grad(
                &mut self,
                _: &[f64],
                g: &mut [f64],
            ) -> Result<EvalOutcome<f64>, OracleError> {
                g.fill(0.0);
                Ok(EvalOutcome::Finite(0.0))
            }
        }
        impl Batch4GradEvaluator for EnergyJumpEval {
            fn log_density_4wide(&mut self, _: &[[f64; 4]]) -> [f64; 4] {
                self.jump
            }
            fn log_density_grad_4wide(
                &mut self,
                _: &[[f64; 4]],
                grad4: &mut [[f64; 4]],
            ) -> [f64; 4] {
                grad4.fill([0.0; 4]);
                [0.0; 4]
            }
        }

        let mut eval = EnergyJumpEval {
            jump: [0.0, 2_000.0, -2_000.0, 0.0],
        };
        let metrics = core::array::from_fn(|_| LowRankDiagMetric::diagonal(&[1.0, 1.0]));
        let mut ws = MamsWorkspace4::new(2);
        ws.u_cur[0] = [1.0; 4];
        ws.u_cur[1] = [0.0; 4];
        let mut lp_cur = [0.0; 4];
        let mut eval_counts = [0_u64; 4];
        let key = Philox4x32::derive_phase_key(42, PhaseDomain::Production);
        let mut rngs = core::array::from_fn(|w| {
            Substream::from_phase_key(key, u32::try_from(w).expect("lane id"), 0)
        });

        let (ap, acc, div) = mams_transition_4wide(
            &mut eval,
            &mut lp_cur,
            &metrics,
            true,
            [0.1; 4],
            [0.1; 4],
            false,
            [2; 4],
            &mut rngs,
            &mut ws,
            &mut eval_counts,
        );
        assert!(
            !div[0] && !div[3],
            "lanes 0 and 3 must not diverge: div={div:?}"
        );
        assert!(
            div[1] && !acc[1] && ap[1] == 0.0,
            "negative delta_e = -2000 MUST be rejected symmetrically: ap={}, acc={}, div={}",
            ap[1],
            acc[1],
            div[1]
        );
        assert!(
            div[2] && !acc[2] && ap[2] == 0.0,
            "positive delta_e = +2000 MUST be rejected symmetrically: ap={}, acc={}, div={}",
            ap[2],
            acc[2],
            div[2]
        );

        // 2. Symmetric rapidity guard `|eta| <= MAX_KICK_RAPIDITY` for BOTH `delta > 1.0`
        //    and small `delta <= 1.0` near pole.
        let mut u_near_pole = [1.0_f64, 1e-8];
        let un = (u_near_pole[0] * u_near_pole[0] + u_near_pole[1] * u_near_pole[1]).sqrt();
        u_near_pole[0] /= un;
        u_near_pole[1] /= un;
        let force = [1.0, 0.0];
        let mut unit = [0.0; 2];
        // `eta_start ~ ln(2 / 1e-8) ~ 19.1 > 16.0` even for `delta = 0.2 <= 1.0`!
        let lj_small_d = isokinetic_kick_guarded(
            &mut u_near_pole.clone(),
            &force,
            &mut unit,
            1.0,
            u_near_pole[0],
            0.2,
            0.2,
        );
        assert!(
            lj_small_d.is_nan(),
            "small-delta near-pole rapidity |eta_start| > 16 MUST fail closed with NaN, got {lj_small_d}"
        );
        let lj_large_d = isokinetic_kick_guarded(
            &mut [0.0, 1.0],
            &[20.0, 0.0],
            &mut unit,
            400.0,
            0.0,
            1.0,
            20.0,
        );
        assert!(
            lj_large_d.is_nan(),
            "large-delta rapidity |eta_prime| = 20 > 16 MUST fail closed with NaN, got {lj_large_d}"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn posterior_moment_parity_10d_correlated_gaussian_independent_and_superchain() {
        let dim = 10;
        let stds = vec![0.5, 0.7, 0.9, 1.1, 1.4, 1.8, 0.6, 1.2, 0.8, 1.5];
        let means = vec![-1.2, 0.8, 0.3, -0.5, 1.5, -0.9, 0.4, 1.1, -0.7, 0.2];
        let rho = 0.72;
        let target = CorrelatedGaussianEval::ar1(dim, rho, &stds, &means);
        let inits: [Vec<f64>; 4] = [
            vec![0.0; dim],
            vec![0.25; dim],
            vec![-0.25; dim],
            vec![0.1; dim],
        ];
        let refs: [&[f64]; 4] = [&inits[0], &inits[1], &inits[2], &inits[3]];
        let config = MamsConfig {
            n_warmup: 400,
            n_draws: 1200,
            target_accept: 0.75,
            n_leapfrog_steps: 0,
            refresh_rate: 0.0,
            adapt_scales: true,
        };

        for mode in [
            LockstepWarmupMode::Independent,
            LockstepWarmupMode::SharedSuperchain,
        ] {
            let mut eval = CorrelatedGaussianEval::ar1(dim, rho, &stds, &means);
            let out = run_mams_lockstep4_with_mode(
                &mut eval,
                refs,
                &config,
                20_270_392,
                [0, 1, 2, 3],
                mode,
            )
            .expect("lockstep4 correlated gaussian");

            if mode == LockstepWarmupMode::SharedSuperchain {
                // Superchain contract: all 4 lanes share identical frozen `(eps, scales, L)`.
                for w in 1..4 {
                    assert_eq!(out[w].step_size.to_bits(), out[0].step_size.to_bits());
                    assert_eq!(out[w].scales, out[0].scales);
                    assert_eq!(out[w].n_leapfrog, out[0].n_leapfrog);
                }
            }

            let total_draws = (4 * config.n_draws) as f64;
            let mut est_means = vec![0.0_f64; dim];
            for ch in &out {
                assert_eq!(ch.n_divergent, 0, "{mode:?}: unexpected divergences");
                for d in 0..config.n_draws {
                    for j in 0..dim {
                        est_means[j] += ch.draws[d * dim + j];
                    }
                }
            }
            for m in &mut est_means {
                *m /= total_draws;
            }

            let mut est_cov = vec![0.0_f64; dim * dim];
            for ch in &out {
                for d in 0..config.n_draws {
                    let row = &ch.draws[d * dim..(d + 1) * dim];
                    for i in 0..dim {
                        let di = row[i] - est_means[i];
                        for j in 0..dim {
                            est_cov[i * dim + j] += di * (row[j] - est_means[j]);
                        }
                    }
                }
            }
            for c in &mut est_cov {
                *c /= total_draws - 1.0;
            }

            for j in 0..dim {
                let mean_z = (est_means[j] - means[j]).abs() / stds[j];
                assert!(
                    mean_z < 0.12,
                    "{mode:?} dim {j}: mean mismatch est={} true={} (z={mean_z:.3})",
                    est_means[j],
                    means[j]
                );
                let est_sd = est_cov[j * dim + j].sqrt();
                let sd_rel = (est_sd - stds[j]).abs() / stds[j];
                assert!(
                    sd_rel < 0.12,
                    "{mode:?} dim {j}: sd mismatch est={est_sd} true={} (rel={sd_rel:.3})",
                    stds[j]
                );
            }
            // Check nearest-neighbor correlation `rho = 0.72`.
            for i in 0..dim - 1 {
                let est_corr = est_cov[i * dim + (i + 1)]
                    / (est_cov[i * dim + i] * est_cov[(i + 1) * dim + (i + 1)]).sqrt();
                let true_corr = target.cov[i * dim + (i + 1)] / (stds[i] * stds[i + 1]);
                assert!(
                    (est_corr - true_corr).abs() < 0.12,
                    "{mode:?} corr({i},{}): est={est_corr:.3} vs true={true_corr:.3}",
                    i + 1
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn posterior_moment_parity_hierarchical_model_vs_scalar_mams() {
        let dim = 12;
        let inits: [Vec<f64>; 4] = [
            vec![0.1; dim],
            vec![-0.1; dim],
            vec![0.2; dim],
            vec![-0.2; dim],
        ];
        let refs: [&[f64]; 4] = [&inits[0], &inits[1], &inits[2], &inits[3]];
        let config = MamsConfig {
            n_warmup: 400,
            n_draws: 1000,
            target_accept: 0.75,
            n_leapfrog_steps: 0,
            refresh_rate: 0.0,
            adapt_scales: true,
        };

        let mut scalar_eval = HierarchicalNormalEval::new();
        let mut scalar_chains = Vec::with_capacity(4);
        for (c, init) in inits.iter().enumerate() {
            scalar_chains.push(
                run_mams_chain(
                    &mut scalar_eval,
                    init,
                    &config,
                    20_270_777,
                    u32::try_from(c).expect("chain id"),
                )
                .expect("scalar hierarchical"),
            );
        }

        let mut lock_eval = HierarchicalNormalEval::new();
        let lock_chains = run_mams_lockstep4_with_mode(
            &mut lock_eval,
            refs,
            &config,
            20_270_777,
            [0, 1, 2, 3],
            LockstepWarmupMode::SharedSuperchain,
        )
        .expect("lockstep4 hierarchical");

        let n_tot = (4 * config.n_draws) as f64;
        for j in 0..dim {
            let s_mean: f64 = scalar_chains
                .iter()
                .flat_map(|c| (0..config.n_draws).map(move |d| c.draws[d * dim + j]))
                .sum::<f64>()
                / n_tot;
            let s_sd = (scalar_chains
                .iter()
                .flat_map(|c| (0..config.n_draws).map(move |d| c.draws[d * dim + j]))
                .map(|x| (x - s_mean) * (x - s_mean))
                .sum::<f64>()
                / (n_tot - 1.0))
                .sqrt();
            let l_mean: f64 = lock_chains
                .iter()
                .flat_map(|c| (0..config.n_draws).map(move |d| c.draws[d * dim + j]))
                .sum::<f64>()
                / n_tot;
            let l_sd = (lock_chains
                .iter()
                .flat_map(|c| (0..config.n_draws).map(move |d| c.draws[d * dim + j]))
                .map(|x| (x - l_mean) * (x - l_mean))
                .sum::<f64>()
                / (n_tot - 1.0))
                .sqrt();
            let z = (l_mean - s_mean).abs() / s_sd.max(1e-9);
            assert!(
                z < 0.15,
                "hierarchical param {j}: lockstep mean={l_mean:.4} vs scalar mean={s_mean:.4} (z={z:.3})"
            );
            let sd_rel = (l_sd - s_sd).abs() / s_sd.max(1e-9);
            assert!(
                sd_rel < 0.18,
                "hierarchical param {j}: lockstep sd={l_sd:.4} vs scalar sd={s_sd:.4} (rel={sd_rel:.3})"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn per_lane_independent_jitter_matches_independent_chain_bit_for_bit() {
        // Verify exact (\mathbb{E}_L K_L)^{\otimes 4} product invariance:
        // lane 0 with `n_leapfrog = 4` and `chain_id = 0` must produce BIT-FOR-BIT identical
        // draws, log_densities, accept_rate, n_divergent, and eval_count regardless of whether
        // lanes 1..3 have different `n_leapfrog` (`[14, 2, 10]` vs `[4, 4, 4]`), different
        // starting points, or different `chain_ids` (`[101, 202, 303]` vs `[1, 2, 3]`).
        let dim = 8;
        let stds = vec![0.6, 0.9, 1.1, 0.8, 1.3, 0.7, 1.2, 1.0];
        let means = vec![0.4, -0.5, 0.9, -0.2, 0.7, -0.8, 0.3, -0.1];
        let metric = LowRankDiagMetric::diagonal(&stds);
        let seed = 20_270_427;
        let n_draws = 80;

        let init0 = vec![0.15; dim];
        let run_case = |inits: [&[f64]; 4],
                        n_leapfrogs: [usize; 4],
                        chain_ids: [u32; 4]|
         -> [MamsChainOutput; 4] {
            let mut eval = CorrelatedGaussianEval::ar1(dim, 0.6, &stds, &means);
            let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
            let mut ws4 = MamsWorkspace4::new(dim);
            let mut scalar_ws = MamsWorkspace::new(dim);
            let mut eval_counts = [0_u64; 4];
            let mut lp_cur = [0.0_f64; 4];
            let metrics: [LowRankDiagMetric; 4] = core::array::from_fn(|_| metric.clone());
            for w in 0..4 {
                let mut init_rng = Substream::from_phase_key(pilot_key, chain_ids[w], 0);
                lp_cur[w] = initialize_state(
                    &mut eval,
                    inits[w],
                    &mut init_rng,
                    &mut scalar_ws,
                    &mut eval_counts[w],
                )
                .expect("init");
                metrics[w].apply_sqrt_mass_transpose(&scalar_ws.theta_cur, &mut scalar_ws.x_cur);
                draw_unit_sphere(&mut scalar_ws.u_cur, &mut init_rng);
                MamsWorkspace4::pack_lane(&mut ws4.theta_cur, w, &scalar_ws.theta_cur);
                MamsWorkspace4::pack_lane(&mut ws4.grad_cur, w, &scalar_ws.grad_cur);
                MamsWorkspace4::pack_lane(&mut ws4.x_cur, w, &scalar_ws.x_cur);
                MamsWorkspace4::pack_lane(&mut ws4.u_cur, w, &scalar_ws.u_cur);
            }
            let all_diag = ws4.sync_diag_scales(&metrics);
            run_frozen_production_4wide(
                &mut eval,
                &mut lp_cur,
                metrics,
                all_diag,
                [0.3; 4],
                n_leapfrogs,
                [0.2; 4],
                n_draws,
                seed,
                chain_ids,
                &mut ws4,
                &mut eval_counts,
                None,
            )
            .expect("frozen production without abort succeeds")
        };

        let init_a1 = vec![-0.2; dim];
        let init_a2 = vec![0.4; dim];
        let init_a3 = vec![-0.3; dim];
        let out_uniform = run_case(
            [&init0, &init_a1, &init_a2, &init_a3],
            [4, 4, 4, 4],
            [0, 1, 2, 3],
        );

        let init_b1 = vec![2.5; dim];
        let init_b2 = vec![-3.1; dim];
        let init_b3 = vec![1.7; dim];
        let out_staggered = run_case(
            [&init0, &init_b1, &init_b2, &init_b3],
            [4, 14, 2, 10],
            [0, 101, 202, 303],
        );

        // Lane 0 MUST be bit-for-bit identical across both runs!
        assert_eq!(out_uniform[0].n_leapfrog, out_staggered[0].n_leapfrog);
        assert_eq!(out_uniform[0].eval_count, out_staggered[0].eval_count);
        assert_eq!(out_uniform[0].n_divergent, out_staggered[0].n_divergent);
        assert_eq!(
            out_uniform[0].accept_rate.to_bits(),
            out_staggered[0].accept_rate.to_bits()
        );
        for (i, (&a, &b)) in out_uniform[0]
            .draws
            .iter()
            .zip(&out_staggered[0].draws)
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "lane 0 draw[{i}] differed when sibling lanes had staggered n_leapfrog: {a} vs {b}"
            );
        }
        for (i, (&a, &b)) in out_uniform[0]
            .log_densities
            .iter()
            .zip(&out_staggered[0].log_densities)
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "lane 0 log_density[{i}] differed when sibling lanes had staggered n_leapfrog"
            );
        }

        // Also confirm the 4 lanes in `out_uniform` drew independent jittered step counts
        // (not all identical eval_counts across 80 draws with n_leapfrog = 4 -> {2, 4, 6}).
        assert!(
            out_uniform
                .iter()
                .any(|c| c.eval_count != out_uniform[0].eval_count),
            "expected independent per-lane jitter to produce distinct eval_counts across lanes: {:?}",
            out_uniform.iter().map(|c| c.eval_count).collect::<Vec<_>>()
        );
    }

    #[test]
    #[allow(clippy::similar_names)]
    fn time_reversal_and_log_jac_antisymmetry_mixed_fast_and_exact_kicks() {
        let dim = 6;
        let stds = vec![0.7, 1.1, 0.9, 1.3, 0.8, 1.2];
        let means = vec![0.3, -0.4, 0.6, -0.2, 0.5, -0.1];
        let mut eval = CorrelatedGaussianEval::ar1(dim, 0.55, &stds, &means);
        let metrics: [LowRankDiagMetric; 4] =
            core::array::from_fn(|_| LowRankDiagMetric::diagonal(&stds));
        let mut ws = MamsWorkspace4::new(dim);
        let all_diag = ws.sync_diag_scales(&metrics);

        // Staggered per-lane step counts AND mixed small-delta fast kicks (lanes 0, 2) with
        // large-delta exact hyperbolic kicks (lanes 1, 3, where `delta > 1.0`).
        let l_steps = [2_usize, 4, 6, 8];
        let eps = [0.15_f64, 1.8, 0.20, 2.2];

        let key = Philox4x32::derive_phase_key(20_270_555, PhaseDomain::Pilot);
        let mut x0 = vec![[0.0_f64; 4]; dim];
        let mut u0 = vec![[0.0_f64; 4]; dim];
        for (w, metric_w) in metrics.iter().enumerate() {
            let mut rng = Substream::from_phase_key(key, u32::try_from(w).expect("lane"), 0);
            let mut xw = vec![0.0_f64; dim];
            rng.fill_normal_f64(&mut xw);
            for v in &mut xw {
                *v *= 1.5;
            }
            let mut uw = vec![0.0_f64; dim];
            draw_unit_sphere(&mut uw, &mut rng);
            let mut thw = vec![0.0_f64; dim];
            metric_w.apply_whiten_forward(&xw, &mut thw);
            MamsWorkspace4::pack_lane(&mut x0, w, &xw);
            MamsWorkspace4::pack_lane(&mut u0, w, &uw);
            MamsWorkspace4::pack_lane(&mut ws.x_cur, w, &xw);
            MamsWorkspace4::pack_lane(&mut ws.u_cur, w, &uw);
            MamsWorkspace4::pack_lane(&mut ws.theta_cur, w, &thw);
        }

        // Forward integration: `(x0, u0) -> (x1, u1, log_jac_fwd)`.
        let mut eval_counts = [0_u64; 4];
        let (st_fwd, _lp_fwd, lj_fwd) = integrate_isokinetic_4wide(
            &mut eval,
            &metrics,
            all_diag,
            eps,
            l_steps,
            false,
            &mut ws,
            &mut eval_counts,
        );
        assert_eq!(st_fwd, [LaneStatus::Finished; 4]);
        for w in 0..4 {
            assert_eq!(
                eval_counts[w],
                (l_steps[w] + 1) as u64,
                "lane {w} eval_count mismatch"
            );
        }

        // Reverse integration from `(x1, -u1)` back to `(x_back, u_back, log_jac_bwd)`.
        ws.x_cur.copy_from_slice(&ws.x_prop);
        ws.theta_cur.copy_from_slice(&ws.theta_prop);
        for j in 0..dim {
            for w in 0..4 {
                ws.u_cur[j][w] = -ws.u_prop[j][w];
            }
        }
        let mut eval_counts_bwd = [0_u64; 4];
        let (st_bwd, _lp_bwd, lj_bwd) = integrate_isokinetic_4wide(
            &mut eval,
            &metrics,
            all_diag,
            eps,
            l_steps,
            false,
            &mut ws,
            &mut eval_counts_bwd,
        );
        assert_eq!(st_bwd, [LaneStatus::Finished; 4]);

        for w in 0..4 {
            let mut max_x_err = 0.0_f64;
            let mut max_u_err = 0.0_f64;
            for j in 0..dim {
                max_x_err = max_x_err.max((ws.x_prop[j][w] - x0[j][w]).abs());
                max_u_err = max_u_err.max((-ws.u_prop[j][w] - u0[j][w]).abs());
            }
            let lj_sum = (lj_fwd[w] + lj_bwd[w]).abs();
            let lj_tol = 1e-11 * lj_fwd[w].abs().max(1.0);
            assert!(
                max_x_err < 1e-11,
                "lane {w} (L={}, eps={}) position time-reversal error={max_x_err:.3e}",
                l_steps[w],
                eps[w]
            );
            assert!(
                max_u_err < 1e-11,
                "lane {w} (L={}, eps={}) velocity time-reversal error={max_u_err:.3e}",
                l_steps[w],
                eps[w]
            );
            assert!(
                lj_sum < lj_tol,
                "lane {w} (L={}, eps={}) log_jac antisymmetry error={lj_sum:.3e} >= {lj_tol:.3e} (fwd={}, bwd={})",
                l_steps[w],
                eps[w],
                lj_fwd[w],
                lj_bwd[w]
            );
        }
    }

    #[test]
    fn duplicate_chain_ids_rejected_at_all_public_entry_points() {
        let dim = 4;
        let stds = vec![1.0; dim];
        let means = vec![0.0; dim];
        let mut eval = CorrelatedGaussianEval::ar1(dim, 0.3, &stds, &means);
        let metric = LowRankDiagMetric::diagonal(&stds);
        let init = vec![0.0; dim];
        let refs: [&[f64]; 4] = [&init, &init, &init, &init];
        let config = MamsConfig {
            n_warmup: 4,
            n_draws: 4,
            ..MamsConfig::default()
        };

        for dup_ids in [[0, 1, 1, 3], [7, 7, 7, 7], [5, 2, 3, 5]] {
            assert!(
                matches!(
                    run_mams_lockstep4(&mut eval, refs, &config, 42, dup_ids),
                    Err(OracleError::DomainError { .. })
                ),
                "run_mams_lockstep4 must reject duplicate chain_ids={dup_ids:?}"
            );
            assert!(
                matches!(
                    run_mams_lockstep4_with_mode(
                        &mut eval,
                        refs,
                        &config,
                        42,
                        dup_ids,
                        LockstepWarmupMode::SharedSuperchain
                    ),
                    Err(OracleError::DomainError { .. })
                ),
                "run_mams_lockstep4_with_mode must reject duplicate chain_ids={dup_ids:?}"
            );
            assert!(
                matches!(
                    run_mams_lockstep4_frozen(
                        &mut eval, refs, &metric, 0.2, 4, 0.2, 4, 42, dup_ids
                    ),
                    Err(OracleError::DomainError { .. })
                ),
                "run_mams_lockstep4_frozen must reject duplicate chain_ids={dup_ids:?}"
            );
        }
    }

    #[test]
    fn isokinetic_kick_guarded_handles_ulp_rounded_exact_pole() {
        // P2-4 regression: `3.0 * (1.0 / 5.0) = 0.6000000000000001 != 0.6` bitwise.
        // Both `delta <= 1.0` (`0.1`) and `delta > 1.0` (`2.0`) must handle ULP-rounded positive
        // and negative poles without returning `NaN`, across both `dim < 16` (`dim = 2`) and
        // vectorized `dim >= 16` (`dim = 20`) branches.
        let force = [3.0_f64, 4.0_f64];
        let force_sq = 25.0_f64;
        let mut unit = [0.0_f64; 2];

        for delta in [0.1_f64, 2.0_f64] {
            let eps = delta / 5.0; // (d - 1) = 1 -> delta = eps * force_norm

            let mut u_pos = [0.6_f64, 0.8_f64];
            let lj_pos =
                isokinetic_kick_guarded(&mut u_pos, &force, &mut unit, force_sq, 5.0, eps, delta);
            assert!(
                lj_pos.is_finite(),
                "delta={delta}: positive ULP-rounded pole must not return NaN"
            );
            assert!(
                (lj_pos - (-delta)).abs() < 1e-12,
                "delta={delta}: expected {}, got {lj_pos}",
                -delta
            );
            assert!((u_pos[0] - 0.6).abs() < 1e-12 && (u_pos[1] - 0.8).abs() < 1e-12);

            let mut u_neg = [-0.6_f64, -0.8_f64];
            let lj_neg =
                isokinetic_kick_guarded(&mut u_neg, &force, &mut unit, force_sq, -5.0, eps, delta);
            assert!(
                lj_neg.is_finite(),
                "delta={delta}: negative ULP-rounded pole must not return NaN"
            );
            assert!(
                (lj_neg - delta).abs() < 1e-12,
                "delta={delta}: expected +{delta}, got {lj_neg}"
            );
            assert!((u_neg[0] + 0.6).abs() < 1e-12 && (u_neg[1] + 0.8).abs() < 1e-12);
        }

        // Vectorized `dim >= 16` branch (`dim = 20`, both `delta = 0.1` and `delta = 2.0`).
        let mut force20 = vec![0.0_f64; 20];
        force20[0] = 3.0;
        force20[1] = 4.0;
        let mut unit20 = vec![0.0_f64; 20];
        for delta20 in [0.1_f64, 2.0_f64] {
            let eps20 = (delta20 * 19.0) / 5.0;

            let mut u20_pos = vec![0.0_f64; 20];
            u20_pos[0] = 0.6;
            u20_pos[1] = 0.8;
            let lj20_pos = isokinetic_kick_guarded(
                &mut u20_pos,
                &force20,
                &mut unit20,
                force_sq,
                5.0,
                eps20,
                delta20,
            );
            assert!(
                (lj20_pos - (-19.0 * delta20)).abs() < 1e-11,
                "dim=20 delta={delta20} pos pole: expected {}, got {lj20_pos}",
                -19.0 * delta20
            );

            let mut u20_neg = vec![0.0_f64; 20];
            u20_neg[0] = -0.6;
            u20_neg[1] = -0.8;
            let lj20_neg = isokinetic_kick_guarded(
                &mut u20_neg,
                &force20,
                &mut unit20,
                force_sq,
                -5.0,
                eps20,
                delta20,
            );
            assert!(
                (lj20_neg - (19.0 * delta20)).abs() < 1e-11,
                "dim=20 delta={delta20} neg pole: expected {}, got {lj20_neg}",
                19.0 * delta20
            );
        }

        // Small-`delta` non-collinear near-pole velocity `u = (-1, 5e-16, 0, 0)` on
        // `force = (2, 0, 0, 0)` MUST NOT snap to the pole; it must hit the rapidity guard
        // and return `NaN` (matching `delta > 1.0` scalar MAMS).
        let axis_force = [2.0_f64, 0.0, 0.0, 0.0];
        let mut unit4 = [0.0_f64; 4];
        let mut u_near = [-1.0_f64, 5e-16, 0.0, 0.0];
        let delta_small = 0.1_f64;
        let eps_small = (delta_small * 3.0) / 2.0;
        let lj_near = isokinetic_kick_guarded(
            &mut u_near,
            &axis_force,
            &mut unit4,
            4.0,
            -2.0,
            eps_small,
            delta_small,
        );
        assert!(
            lj_near.is_nan(),
            "small-delta non-collinear near-pole velocity must return NaN, got {lj_near}"
        );
    }

    #[test]
    fn warmup_and_frozen_abort_mid_phase_with_strictly_fewer_evals() {
        use core::sync::atomic::{AtomicU64, Ordering};

        struct CountingBatch4Eval {
            inner: CorrelatedGaussianEval,
            calls: AtomicU64,
        }

        impl DensityEvaluator for CountingBatch4Eval {
            fn dim(&self) -> usize {
                self.inner.dim()
            }
            fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.log_density(theta)
            }
        }

        impl GradEvaluator for CountingBatch4Eval {
            fn log_density_grad(
                &mut self,
                theta: &[f64],
                grad_out: &mut [f64],
            ) -> Result<EvalOutcome<f64>, OracleError> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.log_density_grad(theta, grad_out)
            }
        }

        impl Batch4GradEvaluator for CountingBatch4Eval {
            fn log_density_4wide(&mut self, theta4: &[[f64; 4]]) -> [f64; 4] {
                self.calls.fetch_add(4, Ordering::Relaxed);
                self.inner.log_density_4wide(theta4)
            }
            fn log_density_grad_4wide(
                &mut self,
                theta4: &[[f64; 4]],
                grad4: &mut [[f64; 4]],
            ) -> [f64; 4] {
                self.calls.fetch_add(4, Ordering::Relaxed);
                self.inner.log_density_grad_4wide(theta4, grad4)
            }
        }

        let dim = 4;
        let stds = vec![1.0; dim];
        let means = vec![0.0; dim];
        let init = vec![0.1; dim];
        let refs: [&[f64]; 4] = [&init, &init, &init, &init];
        let cfg = MamsConfig {
            n_warmup: 120,
            n_draws: 50,
            ..MamsConfig::default()
        };

        // Full un-aborted warmup eval count.
        let mut full_eval = CountingBatch4Eval {
            inner: CorrelatedGaussianEval::ar1(dim, 0.2, &stds, &means),
            calls: AtomicU64::new(0),
        };
        let warm_state =
            run_mams_lockstep4_warmup(&mut full_eval, refs, &cfg, 42, [0, 1, 2, 3]).unwrap();
        let full_warm_calls = full_eval.calls.load(Ordering::Relaxed);

        // Mid-probe / mid-warmup abort after 25 calls must stop immediately.
        let cap = AtomicU64::new(0);
        let mut abort_eval = CountingBatch4Eval {
            inner: CorrelatedGaussianEval::ar1(dim, 0.2, &stds, &means),
            calls: AtomicU64::new(0),
        };
        let abort_pred = || cap.fetch_add(1, Ordering::Relaxed) >= 4;
        let res_warm = run_mams_lockstep4_warmup_with_abort(
            &mut abort_eval,
            refs,
            &cfg,
            42,
            [0, 1, 2, 3],
            Some(&abort_pred),
        );
        assert!(res_warm.is_err(), "expected mid-warmup/probe abort error");
        let aborted_warm_calls = abort_eval.calls.load(Ordering::Relaxed);
        assert!(
            aborted_warm_calls < full_warm_calls / 4,
            "aborted warmup ({aborted_warm_calls}) must spend strictly fewer evals than full warmup ({full_warm_calls})"
        );

        // Mid-production abort after 3 draws must stop immediately with far fewer evals than 50 draws.
        let prod_ticks = AtomicU64::new(0);
        let mut prod_abort_eval = CountingBatch4Eval {
            inner: CorrelatedGaussianEval::ar1(dim, 0.2, &stds, &means),
            calls: AtomicU64::new(0),
        };
        let prod_pred = || prod_ticks.fetch_add(1, Ordering::Relaxed) >= 7; // 4 lane inits + 3 draws
        let res_prod = run_mams_lockstep4_frozen_with_abort(
            &mut prod_abort_eval,
            refs,
            &warm_state.metric,
            warm_state.step_size,
            warm_state.n_leapfrog,
            warm_state.refresh_rate,
            50,
            42,
            [0, 1, 2, 3],
            Some(&prod_pred),
        );
        assert!(res_prod.is_err(), "expected mid-production abort error");
        assert!(
            prod_abort_eval.calls.load(Ordering::Relaxed) < 200,
            "aborted 50-draw production spent too many evals: {}",
            prod_abort_eval.calls.load(Ordering::Relaxed)
        );
    }
}

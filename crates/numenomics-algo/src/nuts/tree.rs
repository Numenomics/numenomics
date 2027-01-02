//! Multinomial NUTS binary trajectory tree construction, generalized momentum-sum U-turn
//! checks, single-step transitions, and finite starting-state initialization.

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::Substream;
use numenomics_core::simd;
use numenomics_core::special::log_add_exp;

use super::integrator::{
    NutsWorkspace, OrbitId, OrbitPool, SubTree, WalnutsStepOutcome, walnuts_energy_guard_f64,
    walnuts_leapfrog_step_with_h,
};
use super::metric::LowRankDiagMetric;
#[cfg(test)]
use super::metric::{LR_TILE, MAX_DENSE_SPD_DIM, MAX_LOW_RANK_DIRECTIONS, MAX_SPD_BLOCK_SIZE};
use super::{NutsConfig, SymplecticIntegrator};

/// Generalized momentum-sum U-turn criterion (Betancourt 2017; Stan / `nuts-rs`):
/// with cumulative momentum sum `rho = sum_{i in subtree} p_i`,
/// returns `rho . (M^{-1} p_minus) >= 0 && rho . (M^{-1} p_plus) >= 0`.
///
/// Strictly invariant under orbit reversal `(rho, p_minus, p_plus) -> (-rho, -p_plus, -p_minus)`.
/// Executes in `O(k d)` time with zero heap allocations.
#[cfg(test)]
#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub(super) fn no_u_turn_rho(
    rho: &[f64],
    p_minus: &[f64],
    p_plus: &[f64],
    metric: &LowRankDiagMetric,
) -> bool {
    let n = rho.len();
    assert_eq!(p_minus.len(), n);
    assert_eq!(p_plus.len(), n);
    assert_eq!(metric.inv_mass_diag.len(), n);
    let r_sl = &rho[..n];
    let p_lo = &p_minus[..n];
    let p_hi = &p_plus[..n];

    if let Some(dc) = &metric.dense {
        let mut m_inv_rho = [0.0_f64; MAX_DENSE_SPD_DIM];
        let v = &mut m_inv_rho[..n];
        simd::gemv_row_major(&dc.inv_mass_full, n, n, r_sl, v);
        let (dot_minus, dot_plus) = simd::dot2(v, p_lo, p_hi);
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }

    if let Some(pl) = &metric.plate {
        let mut v_buf = vec![0.0_f64; n];
        pl.apply_inv_mass_scaled(r_sl, &metric.sqrt_inv_mass[..n], &mut v_buf);
        let (dot_minus, dot_plus) = simd::dot2(&v_buf, p_lo, p_hi);
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }

    if metric.is_diagonal() {
        let (dot_minus, dot_plus) = simd::diag_uturn_dots(r_sl, p_lo, p_hi, &metric.inv_mass_diag);
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }

    let k = metric.basis.len();
    let scales = &metric.sqrt_inv_mass[..n];
    if k == 0 {
        let (mut dot_minus, mut dot_plus) =
            simd::diag_uturn_dots(r_sl, p_lo, p_hi, &metric.inv_mass_diag);
        for blk in &metric.blocks {
            let b = blk.indices.len();
            let mut d_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            for (r, &idx) in blk.indices.iter().enumerate() {
                let si = scales[idx];
                d_rt[r] = si * r_sl[idx];
                d_pm[r] = si * p_lo[idx];
                d_pp[r] = si * p_hi[idx];
            }
            for j in 0..b {
                let dr = d_rt[j];
                let dm = d_pm[j];
                let dp = d_pp[j];
                let row = j * b;
                for i in 0..=j {
                    let lji = blk.chol_inv_mass[row + i];
                    lt_rt[i] += lji * dr;
                    lt_pm[i] += lji * dm;
                    lt_pp[i] += lji * dp;
                }
            }
            for i in 0..b {
                dot_minus += lt_rt[i] * lt_pm[i] - d_rt[i] * d_pm[i];
                dot_plus += lt_rt[i] * lt_pp[i] - d_rt[i] * d_pp[i];
            }
        }
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }
    let basis_flat = &metric.basis_flat[..k * n];
    let mut dot_minus = 0.0_f64;
    let mut dot_plus = 0.0_f64;
    let mut proj_rt = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut proj_minus = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut proj_plus = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];

    let mut w_rt_buf = [0.0_f64; LR_TILE];
    let mut w_minus_buf = [0.0_f64; LR_TILE];
    let mut w_plus_buf = [0.0_f64; LR_TILE];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let w_rt = &mut w_rt_buf[..len];
        let w_minus = &mut w_minus_buf[..len];
        let w_plus = &mut w_plus_buf[..len];
        let (s_c, s_r) = scales[start..end].as_chunks::<4>();
        let (r_c, r_r) = r_sl[start..end].as_chunks::<4>();
        let (p_lo_c, p_lo_r) = p_lo[start..end].as_chunks::<4>();
        let (p_hi_c, p_hi_r) = p_hi[start..end].as_chunks::<4>();
        let (wrt_c, wrt_r) = w_rt.as_chunks_mut::<4>();
        let (w_lo_c, w_lo_r) = w_minus.as_chunks_mut::<4>();
        let (w_hi_c, w_hi_r) = w_plus.as_chunks_mut::<4>();
        let mut dm0 = 0.0_f64;
        let mut dm1 = 0.0_f64;
        let mut dm2 = 0.0_f64;
        let mut dm3 = 0.0_f64;
        let mut dp0 = 0.0_f64;
        let mut dp1 = 0.0_f64;
        let mut dp2 = 0.0_f64;
        let mut dp3 = 0.0_f64;
        for ((((((xs, xr), xpm), xpp), xwrt), xwm), xwp) in s_c
            .iter()
            .zip(r_c)
            .zip(p_lo_c)
            .zip(p_hi_c)
            .zip(wrt_c.iter_mut())
            .zip(w_lo_c.iter_mut())
            .zip(w_hi_c.iter_mut())
        {
            let d0 = xs[0] * xr[0];
            let d1 = xs[1] * xr[1];
            let d2 = xs[2] * xr[2];
            let d3 = xs[3] * xr[3];
            let m0 = xs[0] * xpm[0];
            let m1 = xs[1] * xpm[1];
            let m2 = xs[2] * xpm[2];
            let m3 = xs[3] * xpm[3];
            let p0 = xs[0] * xpp[0];
            let p1 = xs[1] * xpp[1];
            let p2 = xs[2] * xpp[2];
            let p3 = xs[3] * xpp[3];
            xwrt[0] = d0;
            xwrt[1] = d1;
            xwrt[2] = d2;
            xwrt[3] = d3;
            xwm[0] = m0;
            xwm[1] = m1;
            xwm[2] = m2;
            xwm[3] = m3;
            xwp[0] = p0;
            xwp[1] = p1;
            xwp[2] = p2;
            xwp[3] = p3;
            dm0 += d0 * m0;
            dm1 += d1 * m1;
            dm2 += d2 * m2;
            dm3 += d3 * m3;
            dp0 += d0 * p0;
            dp1 += d1 * p1;
            dp2 += d2 * p2;
            dp3 += d3 * p3;
        }
        let mut dmt = 0.0_f64;
        let mut dpt = 0.0_f64;
        for ((((((&si, &ri), &pmi), &ppi), ort), om), op) in s_r
            .iter()
            .zip(r_r)
            .zip(p_lo_r)
            .zip(p_hi_r)
            .zip(wrt_r.iter_mut())
            .zip(w_lo_r.iter_mut())
            .zip(w_hi_r.iter_mut())
        {
            let dv = si * ri;
            let mv = si * pmi;
            let pv = si * ppi;
            *ort = dv;
            *om = mv;
            *op = pv;
            dmt += dv * mv;
            dpt += dv * pv;
        }
        dot_minus += ((dm0 + dm1) + (dm2 + dm3)) + dmt;
        dot_plus += ((dp0 + dp1) + (dp2 + dp3)) + dpt;

        for m in 0..k {
            let (art, am, ap) = simd::dot3(
                &basis_flat[m * n + start..m * n + end],
                w_rt,
                w_minus,
                w_plus,
            );
            proj_rt[m] += art;
            proj_minus[m] += am;
            proj_plus[m] += ap;
        }
        start = end;
    }
    if !metric.blocks.is_empty() {
        for blk in &metric.blocks {
            let b = blk.indices.len();
            let mut d_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            for (r, &idx) in blk.indices.iter().enumerate() {
                let si = scales[idx];
                d_rt[r] = si * r_sl[idx];
                d_pm[r] = si * p_lo[idx];
                d_pp[r] = si * p_hi[idx];
            }
            for i in 0..b {
                let mut srt = 0.0_f64;
                let mut spm = 0.0_f64;
                let mut spp = 0.0_f64;
                for j in i..b {
                    let lji = blk.chol_inv_mass[j * b + i];
                    srt += lji * d_rt[j];
                    spm += lji * d_pm[j];
                    spp += lji * d_pp[j];
                }
                lt_rt[i] = srt;
                lt_pm[i] = spm;
                lt_pp[i] = spp;
                dot_minus += srt * spm - d_rt[i] * d_pm[i];
                dot_plus += srt * spp - d_rt[i] * d_pp[i];
            }
            for m in 0..k {
                let u_m = &basis_flat[m * n..(m + 1) * n];
                let mut drt = 0.0_f64;
                let mut dpm = 0.0_f64;
                let mut dpp = 0.0_f64;
                for (r, &idx) in blk.indices.iter().enumerate() {
                    let u_idx = u_m[idx];
                    drt += u_idx * (lt_rt[r] - d_rt[r]);
                    dpm += u_idx * (lt_pm[r] - d_pm[r]);
                    dpp += u_idx * (lt_pp[r] - d_pp[r]);
                }
                proj_rt[m] += drt;
                proj_minus[m] += dpm;
                proj_plus[m] += dpp;
            }
        }
    }
    for m in 0..k {
        let d = metric.eig_delta[m] * proj_rt[m];
        dot_minus += d * proj_minus[m];
        dot_plus += d * proj_plus[m];
    }
    dot_minus >= 0.0 && dot_plus >= 0.0
}

/// Full merged + cross-boundary generalized U-turn check on `(left, right)` subtrees.
///
/// - Diagonal metrics (`vel`-free): single-pass fused `simd::diag_uturn_dots_sum` directly over
///   momenta (`p`) and `inv_mass_diag` with zero `vel` buffer and zero `p_sum_tmp` writes.
/// - Non-diagonal metrics: single-pass fused `simd::dot2_sum` over precomputed cached velocities
///   `v = M^{-1} p` (`O(d)` SIMD, zero GEMVs, zero `p_sum_tmp` writes).
#[inline]
#[allow(clippy::similar_names)]
pub(super) fn check_merged_no_u_turn(
    pool: &OrbitPool,
    metric: &LowRankDiagMetric,
    left: OrbitSpan<'_>,
    right: OrbitSpan<'_>,
    check_cross: bool,
) -> bool {
    if metric.is_diagonal() {
        let inv_mass = &metric.inv_mass_diag;
        let straight = |a: &[f64], b: &[f64], from: OrbitId, to: OrbitId| {
            let (dm, dp) = simd::diag_uturn_dots_sum(a, b, pool.p(from), pool.p(to), inv_mass);
            !(dm < 0.0 || dp < 0.0)
        };
        straight(left.p_sum, right.p_sum, left.minus, right.plus)
            && (!check_cross
                || straight(left.p_sum, pool.p(right.minus), left.minus, right.minus)
                    && straight(pool.p(left.plus), right.p_sum, left.plus, right.plus))
    } else {
        let straight = |a: &[f64], b: &[f64], from: OrbitId, to: OrbitId| {
            let (dm, dp) = simd::dot2_sum(a, b, pool.vel(from), pool.vel(to));
            !(dm < 0.0 || dp < 0.0)
        };
        straight(left.p_sum, right.p_sum, left.minus, right.plus)
            && (!check_cross
                || straight(left.p_sum, pool.p(right.minus), left.minus, right.minus)
                    && straight(pool.p(left.plus), right.p_sum, left.plus, right.plus))
    }
}

/// Edges and summed momentum of a stretch of orbit.
#[derive(Clone, Copy)]
pub(super) struct OrbitSpan<'a> {
    pub(super) minus: OrbitId,
    pub(super) plus: OrbitId,
    pub(super) p_sum: &'a [f64],
}

impl SubTree {
    pub(super) fn span(&self) -> OrbitSpan<'_> {
        OrbitSpan {
            minus: self.minus,
            plus: self.plus,
            p_sum: &self.p_sum,
        }
    }
}

/// Recursively build a multinomial NUTS subtree into `ws.cur_sub` starting from `ws.start`.
///
/// Uses `ws.first_stack[0..depth]` for intermediate subtrees with zero heap allocations.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn build_tree<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    dir: f64,
    depth: usize,
    eps: f64,
    h0: f64,
    config: &NutsConfig,
    stage3_walnuts_da: bool,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(), OracleError> {
    debug_assert_eq!(ws.pool.store_vel, !metric.is_diagonal());
    if depth == 0 {
        let start_meta = ws.pool.meta(ws.start);
        let dst = ws.pool.alloc();
        let level_rng = config.walnuts_randomized.then_some(&mut *rng);
        match walnuts_leapfrog_step_with_h(
            eval,
            metric,
            dir * eps,
            Some(start_meta.h),
            config,
            level_rng,
            dst,
            ws,
        )? {
            WalnutsStepOutcome::Accepted {
                lp: lp1,
                energy,
                halvings,
                macro_alpha,
                log_ratio,
            } => {
                let h1 = energy.unwrap_or_else(|| {
                    if ws.pool.store_vel {
                        let (dst_p, dst_vel) = ws.pool.p_and_vel_mut(dst);
                        metric.apply_inv_mass(dst_p, dst_vel);
                        -lp1 + 0.5 * simd::dot(dst_p, dst_vel)
                    } else {
                        -lp1 + metric.kinetic_energy(ws.pool.p(dst))
                    }
                });
                let delta_h = h1 - h0;
                // Strictly edge-symmetric divergence guard: |H(z_next) - H(z_prev)| <= max_delta_h,
                // paired with orbit-intrinsic dyadic subtree/merged-tree diameter guards
                // max_H - min_H <= max_delta_h so orbit validity is 100% invariant to starting state.
                let divergent = !walnuts_energy_guard_f64(start_meta.h, h1, config.max_delta_h);
                let next_log_path = start_meta.log_path + log_ratio;
                let log_w = if divergent {
                    f64::NEG_INFINITY
                } else {
                    -delta_h + next_log_path
                };
                let alpha = if divergent {
                    0.0
                } else if stage3_walnuts_da && halvings > 0 {
                    // Stage 3 runs the production WALNUTS micro-stepping kernel so chains traverse
                    // narrow necks cleanly, while dual averaging tracks macro-step acceptance so
                    // `eps` never inflates into halving-cap exhaustion.
                    macro_alpha.unwrap_or_else(|| (-delta_h).exp().min(1.0))
                } else if let Some(ma) = macro_alpha {
                    ma
                } else {
                    (-delta_h).exp().min(1.0)
                };
                ws.pool.set_meta(dst, lp1, h1, next_log_path);
                let NutsWorkspace {
                    pool, cur_sub: sub, ..
                } = ws;
                sub.p_sum.copy_from_slice(pool.p(dst));
                pool.set_triple(&mut sub.minus, &mut sub.plus, &mut sub.prop, dst);
                sub.min_h = h1;
                sub.max_h = h1;
                sub.log_sum_weight = log_w;
                sub.valid = !divergent;
                sub.divergent = divergent;
                sub.sum_alpha = alpha;
                sub.n_alpha = 1;
            }
            failure @ (WalnutsStepOutcome::ReversibilityRejected
            | WalnutsStepOutcome::Divergent) => {
                ws.pool.release(dst);
                let divergent = matches!(failure, WalnutsStepOutcome::Divergent);
                ws.n_walnuts_reversibility_rejects += u64::from(!divergent);
                let NutsWorkspace {
                    pool,
                    start,
                    cur_sub: sub,
                    ..
                } = ws;
                let start_id = *start;
                pool.assign(&mut sub.minus, start_id);
                pool.assign(&mut sub.plus, start_id);
                pool.assign(&mut sub.prop, start_id);
                sub.min_h = f64::INFINITY;
                sub.max_h = f64::NEG_INFINITY;
                sub.log_sum_weight = f64::NEG_INFINITY;
                sub.valid = false;
                sub.divergent = divergent;
                sub.sum_alpha = 0.0;
                sub.n_alpha = 1;
            }
        }
        return Ok(());
    }

    build_tree(
        eval,
        metric,
        dir,
        depth - 1,
        eps,
        h0,
        config,
        stage3_walnuts_da,
        rng,
        ws,
    )?;
    if !ws.cur_sub.valid {
        return Ok(());
    }

    // Save `first` subtree into `first_stack[depth - 1]` via O(1) swap.
    core::mem::swap(&mut ws.cur_sub, &mut ws.first_stack[depth - 1]);
    let first = &ws.first_stack[depth - 1];
    let edge = if dir < 0.0 { first.minus } else { first.plus };
    ws.pool.assign(&mut ws.start, edge);

    build_tree(
        eval,
        metric,
        dir,
        depth - 1,
        eps,
        h0,
        config,
        stage3_walnuts_da,
        rng,
        ws,
    )?;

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
        core::mem::swap(&mut second.prop, &mut first.prop);
    }

    second.min_h = first.min_h.min(second.min_h);
    second.max_h = first.max_h.max(second.max_h);
    second.divergent = first.divergent || second.divergent;

    if second.valid {
        let sub_diam = second.max_h - second.min_h;
        if !sub_diam.is_finite() || sub_diam > config.max_delta_h {
            second.valid = false;
            second.divergent = true;
        } else {
            let (left, right) = if dir < 0.0 {
                (&*second, &*first)
            } else {
                (&*first, &*second)
            };
            second.valid =
                check_merged_no_u_turn(&ws.pool, metric, left.span(), right.span(), depth >= 2);
        }
    }

    for (dst, &src) in second.p_sum.iter_mut().zip(first.p_sum.iter()) {
        *dst += src;
    }
    if dir < 0.0 {
        core::mem::swap(&mut second.plus, &mut first.plus);
    } else {
        core::mem::swap(&mut second.minus, &mut first.minus);
    }

    second.log_sum_weight = combined_log_w;
    second.sum_alpha += first.sum_alpha;
    second.n_alpha += first.n_alpha;

    Ok(())
}

/// Execute a single multinomial NUTS transition from `(theta, lp, grad)` using reusable `ws`.
/// Returns `(accept_stat, divergent, new_energy)`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
pub(super) fn nuts_transition<E: GradEvaluator>(
    eval: &mut E,
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    metric: &LowRankDiagMetric,
    eps: f64,
    config: &NutsConfig,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(f64, bool, f64), OracleError> {
    nuts_transition_with_walnuts_da(eval, theta, lp, grad, metric, eps, config, false, rng, ws)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
pub(super) fn nuts_transition_with_walnuts_da<E: GradEvaluator>(
    eval: &mut E,
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    metric: &LowRankDiagMetric,
    eps: f64,
    config: &NutsConfig,
    stage3_walnuts_da: bool,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(f64, bool, f64), OracleError> {
    ws.ensure_pool_for_metric(metric);
    ws.ensure_tree_depth(config.max_tree_depth);
    ws.start_from(|st_theta, st_p, st_grad, st_vel| {
        metric.sample_momentum(rng, st_p);
        st_theta.copy_from_slice(theta);
        st_grad.copy_from_slice(grad);
        let ke = if let Some(vel) = st_vel {
            metric.apply_inv_mass(st_p, vel);
            0.5 * simd::dot(st_p, vel)
        } else {
            metric.kinetic_energy(st_p)
        };
        (*lp, -(*lp) + ke, 0.0)
    });
    let h0 = ws.pool.meta(ws.start).h;
    ws.pool.assign(&mut ws.minus, ws.start);
    ws.pool.assign(&mut ws.plus, ws.start);
    ws.p_sum.copy_from_slice(ws.pool.p(ws.start));

    let mut min_h = h0;
    let mut max_h = h0;
    let mut log_sum_w = 0.0_f64; // log(exp(H0 - H0)) = 0.0
    let mut current_energy = h0;
    let mut sum_alpha = 0.0_f64;
    let mut n_alpha = 0_usize;
    let mut any_divergent = false;
    ws.hit_max_treedepth = false;

    // OmelyanMn2 performs 2 gradient evaluations per macro-step (vs 1 for Leapfrog), so cap
    // its effective doubling depth to `max_tree_depth - 1` (at least 1) for exact gradient-budget
    // parity (`2 * (2^9 - 1) = 1,022` vs `2^10 - 1 = 1,023`) while preserving exact symmetry.
    let effective_max_depth = if matches!(config.integrator, SymplecticIntegrator::OmelyanMn2)
        && !(config.enable_walnuts_microstep && config.walnuts_max_halvings > 0)
    {
        config.max_tree_depth.saturating_sub(1).max(1)
    } else {
        config.max_tree_depth
    };

    for depth in 0..effective_max_depth {
        let dir = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
        let edge = if dir < 0.0 { ws.minus } else { ws.plus };
        ws.pool.assign(&mut ws.start, edge);

        build_tree(
            eval,
            metric,
            dir,
            depth,
            eps,
            h0,
            config,
            stage3_walnuts_da,
            rng,
            ws,
        )?;

        sum_alpha += ws.cur_sub.sum_alpha;
        n_alpha += ws.cur_sub.n_alpha;

        // Enforce symmetric merged-orbit energy-diameter bound max_H - min_H <= max_delta_h
        // before accepting the new subtree, guaranteeing exact detailed balance across every
        // dyadic merge regardless of which state initiated the orbit.
        let merged_min_h = min_h.min(ws.cur_sub.min_h);
        let merged_max_h = max_h.max(ws.cur_sub.max_h);
        if ws.cur_sub.valid {
            let merged_diam = merged_max_h - merged_min_h;
            if !merged_diam.is_finite() || merged_diam > config.max_delta_h {
                ws.cur_sub.valid = false;
                ws.cur_sub.divergent = true;
            }
        }
        if ws.cur_sub.divergent {
            any_divergent = true;
        }

        if ws.cur_sub.valid {
            // Biased progressive multinomial selection (Betancourt 2017):
            // accept proposal from new subtree with probability min(1, w_sub / w_main).
            let accept_prob = (ws.cur_sub.log_sum_weight - log_sum_w).exp().min(1.0);
            if rng.uniform_f64() < accept_prob {
                let prop = ws.cur_sub.prop;
                let prop_meta = ws.pool.meta(prop);
                theta.copy_from_slice(ws.pool.theta(prop));
                grad.copy_from_slice(ws.pool.grad(prop));
                *lp = prop_meta.lp;
                current_energy = prop_meta.h;
            }
        }

        let turn_ok = ws.cur_sub.valid && {
            let main = OrbitSpan {
                minus: ws.minus,
                plus: ws.plus,
                p_sum: &ws.p_sum,
            };
            let new = ws.cur_sub.span();
            let (left, right) = if dir < 0.0 { (new, main) } else { (main, new) };
            check_merged_no_u_turn(&ws.pool, metric, left, right, depth >= 1)
        };

        for (dst, &src) in ws.p_sum.iter_mut().zip(ws.cur_sub.p_sum.iter()) {
            *dst += src;
        }
        if dir < 0.0 {
            core::mem::swap(&mut ws.minus, &mut ws.cur_sub.minus);
        } else {
            core::mem::swap(&mut ws.plus, &mut ws.cur_sub.plus);
        }

        min_h = merged_min_h;
        max_h = merged_max_h;
        log_sum_w = log_add_exp(log_sum_w, ws.cur_sub.log_sum_weight);

        if !turn_ok {
            break;
        }
        if depth + 1 == effective_max_depth {
            ws.hit_max_treedepth = true;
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
pub(super) fn initialize_chain<E: GradEvaluator>(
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

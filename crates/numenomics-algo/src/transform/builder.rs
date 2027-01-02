//! Phase 1 top-level geometry builder (`build_frozen_transform`) and basin audit (`STAGE_BASIN`).
//!
//! Orchestrates Scout -> Funnel -> Chart -> Whiten -> Shear -> Basin Audit into a validated
//! [`FrozenTransform`].

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleDescriptor, OracleError};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;

use super::CountingEval;
use super::affine::{AffineWhitening, build_dense_whitening, build_diagonal_whitening};
use super::charting::{
    finalize_pathfinder_tuples, lbfgs_ascent_pathfinder_u, lbfgs_ascent_u, lbfgs_ascent_u_core,
};
use super::discovery::{
    Phase1Options, discover_funnel_transform, discover_funnel_transform_highd,
    run_typical_set_scout,
};
use super::frozen::{FrozenTransform, LocalChart};
use super::funnel::{
    FunnelScratch, FunnelTransform, eval_pulled_back_u_lp, eval_pulled_back_u_lp_with_scratch,
    eval_pulled_back_u_with_scratch,
};
use super::shear::{QuadraticShear, try_fit_quadratic_shear};
use super::{STAGE_BASIN, STAGE_CHART, stage_chain_id};

// ============================================================================
// Top-Level Phase 1 Entry Point
// ============================================================================

/// Phase 1D: Dimension-independent basin audit (`STAGE_BASIN`, `dim <= 32`).
///
/// Draws `n_a` antithetic starts (16 when capped, 24 when uncapped) from elliptical
/// `t_1(0, 2^2 I)` (`w = 2 * g / |g_0|`) in chart-whitened coordinates around known charts
/// and ascends with capped trust radius `R = 4.0` (up to 6 backtracking steps `x 0.35`).
/// Exits early as soon as `min_j ||L_j^{-1}(z - mu_j)|| < 1.5`. Starts that do not return
/// within 8 trust-radius steps run `lbfgs_ascent_u` to convergence and pass through the exact
/// mode-admission filters (25-nat height cut, Mahalanobis distance `>= 1.5`, chord barrier `> 0.35`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
pub(super) fn run_basin_audit<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    kept_modes: &mut Vec<(Vec<f64>, f64, bool, Vec<f64>)>,
    chart_affines: &mut Vec<Option<AffineWhitening>>,
    seed: u64,
    max_lbfgs_iters: usize,
    init_grad_inf: f64,
    phase1_cap: Option<usize>,
) -> Result<(), OracleError> {
    let dim = funnel.dim;
    if kept_modes.is_empty()
        || kept_modes.len() >= 8
        || phase1_cap.is_some_and(|cap| eval.eval_count >= cap)
    {
        return Ok(());
    }

    let n_a: usize = if phase1_cap.is_some() { 16 } else { 24 };
    let n_pairs = n_a / 2;
    let mut basin_rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_BASIN, 0), 0);
    let mut best_lp = kept_modes
        .iter()
        .map(|m| m.1)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut w_base = vec![0.0_f64; dim];
    let mut w = vec![0.0_f64; dim];
    let mut w_cand = vec![0.0_f64; dim];
    let mut z = vec![0.0_f64; dim];
    let mut z_cand = vec![0.0_f64; dim];
    let mut g_z = vec![0.0_f64; dim];
    let mut g_z_cand = vec![0.0_f64; dim];
    let mut g_w = vec![0.0_f64; dim];
    let mut w_tmp = vec![0.0_f64; dim];
    let mut aff_scratch = vec![0.0_f64; dim];
    let mut aff_coeffs = Vec::new();
    let mut pt_chord = vec![0.0_f64; dim];
    let mut f_scratch = FunnelScratch::new(funnel);

    let min_whitened_dist = |z: &[f64],
                             modes: &[(Vec<f64>, f64, bool, Vec<f64>)],
                             affs: &[Option<AffineWhitening>],
                             w_tmp: &mut [f64],
                             aff_scratch: &mut [f64],
                             aff_coeffs: &mut Vec<f64>|
     -> f64 {
        let mut min_d = f64::INFINITY;
        for (j, existing) in modes.iter().enumerate() {
            let dist = if let Some(ref aff_j) = affs[j] {
                aff_j.inverse_into(z, w_tmp, aff_scratch, aff_coeffs);
                dot(w_tmp, w_tmp).sqrt()
            } else {
                let mut d_sq = 0.0;
                for i in 0..dim {
                    let diff = z[i] - existing.0[i];
                    d_sq += existing.3[i].max(1e-4) * diff * diff;
                }
                d_sq.sqrt()
            };
            if dist < min_d {
                min_d = dist;
            }
        }
        min_d
    };

    let forward_host_into = |host_k: usize,
                             w: &[f64],
                             z_out: &mut [f64],
                             modes: &[(Vec<f64>, f64, bool, Vec<f64>)],
                             affs: &[Option<AffineWhitening>],
                             aff_coeffs: &mut Vec<f64>| {
        if let Some(ref aff_k) = affs[host_k] {
            aff_k.forward_into(w, z_out, aff_coeffs);
        } else {
            for i in 0..dim {
                z_out[i] = modes[host_k].0[i] + w[i] / modes[host_k].3[i].max(1e-4).sqrt();
            }
        }
    };

    let vjp_host_into = |host_k: usize,
                         g_z: &[f64],
                         g_w_out: &mut [f64],
                         modes: &[(Vec<f64>, f64, bool, Vec<f64>)],
                         affs: &[Option<AffineWhitening>],
                         aff_scratch: &mut [f64],
                         aff_coeffs: &mut Vec<f64>| {
        if let Some(ref aff_k) = affs[host_k] {
            aff_k.vjp_into(g_z, g_w_out, aff_scratch, aff_coeffs);
        } else {
            for i in 0..dim {
                g_w_out[i] = g_z[i] / modes[host_k].3[i].max(1e-4).sqrt();
            }
        }
    };

    for pair_idx in 0..n_pairs {
        if kept_modes.len() >= 8 || phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
            break;
        }
        let host_k = pair_idx % kept_modes.len();
        for x in &mut w_base {
            *x = basin_rng.normal_f64();
        }
        let g0 = basin_rng.normal_f64();
        let scale = 2.0 / g0.abs().max(1e-6);
        for x in &mut w_base {
            *x *= scale;
        }

        for sign in [1.0_f64, -1.0_f64] {
            if kept_modes.len() >= 8 || phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                break;
            }
            for i in 0..dim {
                w[i] = sign * w_base[i];
            }
            forward_host_into(
                host_k,
                &w,
                &mut z,
                kept_modes,
                chart_affines,
                &mut aff_coeffs,
            );
            if min_whitened_dist(
                &z,
                kept_modes,
                chart_affines,
                &mut w_tmp,
                &mut aff_scratch,
                &mut aff_coeffs,
            ) < 1.5
            {
                continue;
            }

            let EvalOutcome::Finite(mut lp) =
                eval_pulled_back_u_with_scratch(eval, funnel, &z, &mut g_z, &mut f_scratch)?
            else {
                continue;
            };
            vjp_host_into(
                host_k,
                &g_z,
                &mut g_w,
                kept_modes,
                chart_affines,
                &mut aff_scratch,
                &mut aff_coeffs,
            );

            // Capped trust-radius ascent in chart-whitened coordinates (R = 4.0, <= 8 steps).
            let mut returned = false;
            for _step in 0..8 {
                if phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                    break;
                }
                let g_norm = dot(&g_w, &g_w).sqrt();
                if !g_norm.is_finite() || g_norm < 1e-6 {
                    break;
                }
                let mut alpha = (4.0 / g_norm).min(1.0);
                let mut accepted = false;
                for _bt in 0..6 {
                    if phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                        break;
                    }
                    for i in 0..dim {
                        w_cand[i] = w[i] + alpha * g_w[i];
                    }
                    forward_host_into(
                        host_k,
                        &w_cand,
                        &mut z_cand,
                        kept_modes,
                        chart_affines,
                        &mut aff_coeffs,
                    );
                    if let EvalOutcome::Finite(lp_c) = eval_pulled_back_u_with_scratch(
                        eval,
                        funnel,
                        &z_cand,
                        &mut g_z_cand,
                        &mut f_scratch,
                    )? && lp_c > lp
                    {
                        w.copy_from_slice(&w_cand);
                        z.copy_from_slice(&z_cand);
                        lp = lp_c;
                        g_z.copy_from_slice(&g_z_cand);
                        vjp_host_into(
                            host_k,
                            &g_z,
                            &mut g_w,
                            kept_modes,
                            chart_affines,
                            &mut aff_scratch,
                            &mut aff_coeffs,
                        );
                        accepted = true;
                        break;
                    }
                    alpha *= 0.35;
                }
                if !accepted {
                    break;
                }
                if min_whitened_dist(
                    &z,
                    kept_modes,
                    chart_affines,
                    &mut w_tmp,
                    &mut aff_scratch,
                    &mut aff_coeffs,
                ) < 1.5
                {
                    returned = true;
                    break;
                }
            }

            if returned || phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                continue;
            }

            // Did not return within 8 trust-radius steps: refine via L-BFGS to convergence.
            let (mu_new, lp_new, conv_new, dprec_new) =
                lbfgs_ascent_u(eval, funnel, &z, max_lbfgs_iters, init_grad_inf, phase1_cap)?;
            if !lp_new.is_finite() || !conv_new {
                continue;
            }
            if best_lp - lp_new > 25.0 {
                continue;
            }

            // Exact mode-admission filters: Mahalanobis distance >= 1.5 and chord barrier > 0.35.
            let mut merged = false;
            let mut cap_exhausted = false;
            for (j, existing) in kept_modes.iter().enumerate() {
                let dm = if let Some(ref aff_j) = chart_affines[j] {
                    aff_j.inverse_into(&mu_new, &mut w_tmp, &mut aff_scratch, &mut aff_coeffs);
                    dot(&w_tmp, &w_tmp).sqrt()
                } else {
                    let mut dm_sq = 0.0;
                    for i in 0..dim {
                        let diff = mu_new[i] - existing.0[i];
                        let prec_i = existing.3[i].max(1e-4);
                        dm_sq += prec_i * diff * diff;
                    }
                    dm_sq.sqrt()
                };
                if dm < 1.5 {
                    merged = true;
                    break;
                }
                if phase1_cap.is_some_and(|cap| eval.eval_count + 4 > cap) {
                    cap_exhausted = true;
                    break;
                }
                let min_end = lp_new.min(existing.1);
                let mut max_barrier = 0.0_f64;
                for t_idx in 1..=4 {
                    let t = f64::from(t_idx) * 0.2;
                    for i in 0..dim {
                        pt_chord[i] = (1.0 - t) * existing.0[i] + t * mu_new[i];
                    }
                    let lp_t = match eval_pulled_back_u_lp_with_scratch(
                        eval,
                        funnel,
                        &pt_chord,
                        &mut f_scratch,
                    )? {
                        EvalOutcome::Finite(v) => v,
                        EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
                    };
                    let barrier = min_end - lp_t;
                    if barrier > max_barrier {
                        max_barrier = barrier;
                    }
                }
                if max_barrier <= 0.35 {
                    merged = true;
                    break;
                }
            }
            if cap_exhausted {
                break;
            }
            if !merged {
                if lp_new > best_lp {
                    best_lp = lp_new;
                }
                let new_aff = if phase1_cap.is_none_or(|cap| eval.eval_count + 2 * dim <= cap) {
                    Some(build_dense_whitening(eval, funnel, &mu_new, &dprec_new)?)
                } else {
                    None
                };
                kept_modes.push((mu_new, lp_new, conv_new, dprec_new));
                chart_affines.push(new_aff);
            }
        }
    }

    Ok(())
}

/// Build the complete frozen Phase 1 geometry plan (`T_nc o T_aff o T_qtm` + `K` charts).
///
/// # Errors
/// Returns [`OracleError`] if the oracle fails fatally or no finite point can be located.
#[allow(
    clippy::cast_precision_loss,
    clippy::missing_panics_doc,
    clippy::too_many_lines
)]
pub fn build_frozen_transform<E: GradEvaluator>(
    eval_inner: &mut E,
    _desc: &OracleDescriptor,
    seed: u64,
    options: &Phase1Options,
) -> Result<FrozenTransform, OracleError> {
    let dim = eval_inner.dim();
    let mut eval = CountingEval::new(eval_inner);

    // Phase 1A: Bounded typical-set scout.
    let scout = run_typical_set_scout(&mut eval, dim, seed)?;

    // Optional Phase 1 soft evaluation cap when `options.max_evals > 0`.
    let phase1_cap = if options.max_evals > 0 {
        Some((options.max_evals / 2).max(1))
    } else {
        None
    };

    // Zero-Overhead High-D Fast Path (dim >= 256):
    // Avoid O(d^2) finite-difference sweeps, dense d x d matrix factorizations, multi-chart
    // searches, and noisy Rademacher diagonal probes. Run up to 4 dispersed short
    // Pathfinder-L-BFGS paths (`max_iters = 16`, tightly capped so total Phase 1 evals stay
    // ~100-145), collect overdispersed typical-set `pathfinder_starts`, center `affine` at the
    // best typical-set checkpoint (never an uncalibrated MAP endpoint), and leave heavy metric
    // lifting to NUTS Fisher adaptation.
    if dim >= 256 {
        const HIGHD_PATHS: usize = 4;
        const HIGHD_MAX_ITERS: usize = 16;
        let funnel = if options.enable_funnel_transform {
            let highd_budget = match phase1_cap {
                Some(cap) => 48_usize.min(cap.saturating_sub(eval.eval_count)),
                None => 48,
            };
            discover_funnel_transform_highd(&mut eval, &scout, seed, highd_budget)?
        } else {
            FunnelTransform::identity(dim)
        };
        let u_start = if funnel.is_identity() {
            scout.center.clone()
        } else {
            funnel.inverse(&scout.center)
        };
        let lp_start_floor = if funnel.is_identity() {
            scout.center_lp
        } else {
            let (_, ld) = funnel.forward(&u_start);
            scout.center_lp + ld
        };

        let highd_total_cap = phase1_cap.unwrap_or(140);
        let mut pf_rng =
            Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 1), 0);
        let mut jitter_rng =
            Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 2), 0);

        let mut pf_tuples: Vec<(usize, Vec<f64>, f64)> = Vec::with_capacity(HIGHD_PATHS);
        let mut pf_centers: Vec<(usize, Vec<f64>, f64, f64)> = Vec::with_capacity(HIGHD_PATHS);
        let mut best_mode: Option<(Vec<f64>, f64, bool, Vec<f64>)> = None;

        for p in 0..HIGHD_PATHS {
            let rem = highd_total_cap.saturating_sub(eval.eval_count);
            if rem == 0 {
                break;
            }
            let paths_left = HIGHD_PATHS - p;
            let per_path_share = if rem < 12 * paths_left {
                rem.min(18)
            } else {
                rem / paths_left
            };
            let elbo_reserve = if per_path_share >= 24 {
                12
            } else if per_path_share >= 15 {
                9
            } else if per_path_share >= 8 {
                3
            } else {
                0
            };
            let path_start_evals = eval.eval_count;
            let lbfgs_cap = (path_start_evals + per_path_share.saturating_sub(elbo_reserve).max(4))
                .min(highd_total_cap);
            let path_total_cap = (path_start_evals + per_path_share).min(highd_total_cap);

            let (sp, delta_opt) = if p == 0 {
                (u_start.clone(), None)
            } else {
                let delta: Vec<f64> = (0..dim)
                    .map(|_| (0.5 * jitter_rng.normal_f64()).clamp(-1.5, 1.5))
                    .collect();
                let pt: Vec<f64> = u_start
                    .iter()
                    .zip(delta.iter())
                    .map(|(&u, &d_j)| u + d_j)
                    .collect();
                (pt, Some(delta))
            };

            let (mut mu_p, mut lp_p, mut conv_p, mut dprec_p, mut pick_p) = lbfgs_ascent_u_core(
                &mut eval,
                &funnel,
                &sp,
                HIGHD_MAX_ITERS,
                scout.init_grad_inf,
                Some(lbfgs_cap),
                Some(path_total_cap),
                Some(&mut pf_rng),
                18,
            )?;

            // Clean fallback if a jittered start landed outside support: retry once with 0.1x jitter.
            if let Some(ref delta) = delta_opt
                && !lp_p.is_finite()
                && pick_p.is_none()
                && eval.eval_count + 4 <= lbfgs_cap
            {
                let sp_small: Vec<f64> = u_start
                    .iter()
                    .zip(delta.iter())
                    .map(|(&u, &d_j)| u + 0.1 * d_j)
                    .collect();
                let retry = lbfgs_ascent_u_core(
                    &mut eval,
                    &funnel,
                    &sp_small,
                    HIGHD_MAX_ITERS,
                    scout.init_grad_inf,
                    Some(lbfgs_cap),
                    Some(path_total_cap),
                    Some(&mut pf_rng),
                    18,
                )?;
                mu_p = retry.0;
                lp_p = retry.1;
                conv_p = retry.2;
                dprec_p = retry.3;
                pick_p = retry.4;
            }

            if lp_p.is_finite() {
                let replace = match &best_mode {
                    None => true,
                    Some((_, best_lp, best_conv, _)) => {
                        (conv_p && !*best_conv) || (conv_p == *best_conv && lp_p > *best_lp)
                    }
                };
                if replace {
                    best_mode = Some((mu_p, lp_p, conv_p, dprec_p));
                }
            }
            if let Some(pick) = pick_p {
                pf_centers.push((p, pick.x_best, pick.lp_x_best, pick.elbo));
                pf_tuples.push((p, pick.u_typ, pick.lp_typ));
            }
        }

        let pathfinder_starts = finalize_pathfinder_tuples(&pf_tuples, &funnel, dim);

        // Prefer the highest-ELBO typical-set checkpoint center that does not regress below
        // `u_start`, avoiding uncalibrated MAP endpoints while preserving monotonic centering.
        let best_pf_center = pf_centers
            .iter()
            .filter(|(_, x, lp_x, elbo)| {
                lp_x.is_finite()
                    && elbo.is_finite()
                    && x.iter().all(|v| v.is_finite())
                    && (!lp_start_floor.is_finite() || *lp_x >= lp_start_floor - 1e-6)
            })
            .max_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.0.cmp(&a.0)))
            .cloned()
            .or_else(|| {
                pf_centers
                    .into_iter()
                    .filter(|(_, x, lp_x, elbo)| {
                        lp_x.is_finite() && elbo.is_finite() && x.iter().all(|v| v.is_finite())
                    })
                    .max_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.0.cmp(&a.0)))
            });

        let (mode_converged, lbfgs_dprec) = match &best_mode {
            Some((_, _, conv, dprec)) => (*conv, dprec.clone()),
            None => (false, vec![1.0; dim]),
        };

        let (center_pt, mode_lp, mode_converged) = if let Some((_, x_pf, lp_pf, _)) = best_pf_center
        {
            (x_pf, lp_pf, mode_converged)
        } else if let Some((mu1, lp1, conv1, _)) = best_mode {
            (mu1, lp1, conv1)
        } else {
            let lp0 = match eval_pulled_back_u_lp(&mut eval, &funnel, &u_start)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => 0.0,
            };
            (u_start, lp0, false)
        };

        let use_damped_lbfgs = mode_converged && !lbfgs_dprec.is_empty() && {
            let mut min_p = f64::INFINITY;
            let mut max_p = 0.0_f64;
            let mut all_ok = true;
            for &p in &lbfgs_dprec {
                if !p.is_finite() || !(1e-2..=1e2).contains(&p) {
                    all_ok = false;
                    break;
                }
                min_p = min_p.min(p);
                max_p = max_p.max(p);
            }
            all_ok && min_p > 0.0 && (max_p / min_p) <= 100.0
        };
        let diag_prec: Vec<f64> = if use_damped_lbfgs {
            lbfgs_dprec
                .iter()
                .map(|&p| p.sqrt().clamp(0.1, 10.0))
                .collect()
        } else {
            vec![1.0; dim]
        };
        let affine = build_diagonal_whitening(&center_pt, &diag_prec);
        let chart = LocalChart {
            center: vec![0.0; dim],
            scale: AffineWhitening::identity(dim),
            weight: 1.0,
            mode_lp: mode_lp + affine.log_det(),
        };
        let tf = FrozenTransform {
            dim,
            funnel,
            affine,
            shear: QuadraticShear::identity(dim),
            charts: vec![chart],
            pathfinder_starts,
            mode_converged,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (high-d) produced an invalid FrozenTransform"
        );
        return Ok(tf);
    }

    // Phase 1B: Black-box funnel non-centering (T_nc), charged against a single shared budget.
    let funnel = if options.enable_funnel_transform {
        let default_funnel_budget = (64 * dim).clamp(384, 1536);
        let funnel_budget = match phase1_cap {
            Some(cap) => default_funnel_budget.min(cap.saturating_sub(eval.eval_count)),
            None => default_funnel_budget,
        };
        discover_funnel_transform(&mut eval, &scout, seed, funnel_budget)?
    } else {
        FunnelTransform::identity(dim)
    };

    // Phase 1C: Pulled-back multi-start L-BFGS charting (STAGE_CHART).
    let mut start_points: Vec<Vec<f64>> =
        scout.starts.iter().map(|th| funnel.inverse(th)).collect();
    // Ensure overdispersed antithetic starts around both origin and u_center so isolated
    // opposite-quadrant modes (e.g. symmetric 4-mode mixtures) are reliably discovered.
    let target_starts = if dim <= 32 {
        8
    } else if dim <= 128 {
        4
    } else {
        2
    };
    let mut chart_rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 0), 0);
    let u_center = funnel.inverse(&scout.center);
    let mut pair_idx = 0_usize;
    while start_points.len() < target_starts {
        let around_origin = pair_idx.is_multiple_of(2);
        let spread = if pair_idx < 2 { 3.5 } else { 6.0 };
        let delta: Vec<f64> = (0..dim)
            .map(|j| chart_rng.normal_f64() * scout.scales[j].max(0.5) * spread)
            .collect();
        let pt_pos: Vec<f64> = (0..dim)
            .map(|j| {
                if around_origin {
                    delta[j]
                } else {
                    u_center[j] + delta[j]
                }
            })
            .collect();
        start_points.push(pt_pos);
        if start_points.len() < target_starts {
            let pt_neg: Vec<f64> = (0..dim)
                .map(|j| {
                    if around_origin {
                        -delta[j]
                    } else {
                        u_center[j] - delta[j]
                    }
                })
                .collect();
            start_points.push(pt_neg);
        }
        pair_idx += 1;
    }

    let max_lbfgs_iters = if dim <= 32 {
        80
    } else if dim <= 64 {
        50
    } else {
        30
    };
    let mut pf_rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 1), 0);
    let mut pf_tuples: Vec<(usize, Vec<f64>, f64)> = Vec::new();
    let per_path_elbo_default = if start_points.len() <= 4 { 18 } else { 12 };
    let mut raw_modes: Vec<(Vec<f64>, f64, bool, Vec<f64>)> = Vec::new();
    for (path_idx, sp) in start_points.iter().enumerate() {
        let elbo_budget = match phase1_cap {
            None => per_path_elbo_default,
            Some(cap) => {
                // Keep enough budget reserved for downstream dense whitening when max_evals is tight.
                let reserve = 2 * dim;
                let spare = cap.saturating_sub(eval.eval_count.saturating_add(reserve));
                if spare >= 18 {
                    per_path_elbo_default.min(spare)
                } else {
                    0
                }
            }
        };
        let (mu, lp, conv, dprec, pf_pick) = lbfgs_ascent_pathfinder_u(
            &mut eval,
            &funnel,
            sp,
            max_lbfgs_iters,
            scout.init_grad_inf,
            phase1_cap,
            &mut pf_rng,
            elbo_budget,
        )?;
        if lp.is_finite() {
            raw_modes.push((mu, lp, conv, dprec));
        }
        if let Some((u_typ, lp_typ)) = pf_pick {
            pf_tuples.push((path_idx, u_typ, lp_typ));
        }
    }
    let pathfinder_starts = finalize_pathfinder_tuples(&pf_tuples, &funnel, dim);

    // Check if multiple distinct converged basins were discovered; if so, expand with
    // reflections of discovered modes plus antithetic spread starts around origin & u_center.
    if raw_modes.len() >= 2 && dim <= 64 {
        let mut has_separated = false;
        'outer: for i in 0..raw_modes.len() {
            if !raw_modes[i].2 {
                continue;
            }
            for j in (i + 1)..raw_modes.len() {
                if !raw_modes[j].2 {
                    continue;
                }
                let d_sq: f64 = raw_modes[i]
                    .0
                    .iter()
                    .zip(raw_modes[j].0.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum();
                if d_sq.sqrt() > 1.5 {
                    has_separated = true;
                    break 'outer;
                }
            }
        }
        let within_cap = phase1_cap.is_none_or(|cap| eval.eval_count < cap);
        if has_separated && within_cap {
            let mut extra_starts: Vec<Vec<f64>> = Vec::with_capacity(8);
            // First, add origin-reflected probes `-mu` of distinct converged modes to catch
            // opposite-quadrant symmetric basins.
            for m in raw_modes.iter().filter(|m| m.2).take(4) {
                let reflected: Vec<f64> = m.0.iter().map(|&v| -v).collect();
                let already_near = raw_modes.iter().any(|existing| {
                    let d_sq: f64 = existing
                        .0
                        .iter()
                        .zip(reflected.iter())
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum();
                    d_sq.sqrt() < 1.5
                });
                if !already_near {
                    extra_starts.push(reflected);
                }
            }
            let mut extra_pair = 0_usize;
            while extra_starts.len() < 8 {
                let around_origin = extra_pair.is_multiple_of(2);
                let spread = 3.5 + (extra_pair as f64) * 1.5;
                let delta: Vec<f64> = (0..dim)
                    .map(|j| chart_rng.normal_f64() * scout.scales[j].max(0.5) * spread)
                    .collect();
                let pt_pos: Vec<f64> = (0..dim)
                    .map(|j| {
                        if around_origin {
                            delta[j]
                        } else {
                            u_center[j] + delta[j]
                        }
                    })
                    .collect();
                extra_starts.push(pt_pos);
                if extra_starts.len() < 8 {
                    let pt_neg: Vec<f64> = (0..dim)
                        .map(|j| {
                            if around_origin {
                                -delta[j]
                            } else {
                                u_center[j] - delta[j]
                            }
                        })
                        .collect();
                    extra_starts.push(pt_neg);
                }
                extra_pair += 1;
            }
            for pt in &extra_starts {
                if phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                    break;
                }
                let (mu, lp, conv, dprec) = lbfgs_ascent_u(
                    &mut eval,
                    &funnel,
                    pt,
                    max_lbfgs_iters,
                    scout.init_grad_inf,
                    phase1_cap,
                )?;
                if lp.is_finite() && (conv || phase1_cap.is_none_or(|cap| eval.eval_count < cap)) {
                    raw_modes.push((mu, lp, conv, dprec));
                }
            }
        }
    }

    // Fallback if all L-BFGS runs failed/diverged.
    if raw_modes.is_empty() {
        let lp0 = match eval_pulled_back_u_lp(&mut eval, &funnel, &u_center)? {
            EvalOutcome::Finite(v) => v,
            EvalOutcome::OutsideSupport => 0.0,
        };
        let affine = build_diagonal_whitening(&u_center, &scout.diag_prec_est);
        let chart = LocalChart {
            center: vec![0.0; dim],
            scale: AffineWhitening::identity(dim),
            weight: 1.0,
            mode_lp: lp0,
        };
        let tf = FrozenTransform {
            dim,
            funnel,
            affine,
            shear: QuadraticShear::identity(dim),
            charts: vec![chart],
            pathfinder_starts,
            mode_converged: false,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (fallback) produced an invalid FrozenTransform"
        );
        return Ok(tf);
    }

    // Sort modes descending by log-density. Only converged stationary points (`conv == true`)
    // may create multiple charts; if no L-BFGS run converged, keep only the single highest-lp
    // point (`K = 1`, `mode_converged = false`) so unconverged iterates along a curved ridge
    // never spawn spurious multimodal charts.
    raw_modes.sort_by(|a, b| b.1.total_cmp(&a.1));
    let any_converged = raw_modes.iter().any(|m| m.2);
    let candidate_modes: Vec<(Vec<f64>, f64, bool, Vec<f64>)> = if any_converged {
        raw_modes.into_iter().filter(|m| m.2).collect()
    } else {
        raw_modes.into_iter().take(1).collect()
    };
    let best_lp = candidate_modes[0].1;

    let mut kept_modes: Vec<(Vec<f64>, f64, bool, Vec<f64>)> = Vec::new();
    for mode in candidate_modes {
        if best_lp - mode.1 > 25.0 {
            continue;
        }
        let mut merged = false;
        for existing in &kept_modes {
            // Diagonal Mahalanobis distance using existing diag_prec.
            let mut dm_sq = 0.0;
            for j in 0..dim {
                let diff = mode.0[j] - existing.0[j];
                let prec_j = existing.3[j].max(1e-4);
                dm_sq += prec_j * diff * diff;
            }
            let dm = dm_sq.sqrt();
            if dm < 1.5 {
                // 5-point chord valley barrier check.
                let min_end = mode.1.min(existing.1);
                let mut max_barrier = 0.0_f64;
                for t_idx in 1..=4 {
                    let t = f64::from(t_idx) * 0.2;
                    let pt: Vec<f64> = (0..dim)
                        .map(|j| (1.0 - t) * existing.0[j] + t * mode.0[j])
                        .collect();
                    let lp_t = match eval_pulled_back_u_lp(&mut eval, &funnel, &pt)? {
                        EvalOutcome::Finite(v) => v,
                        EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
                    };
                    let barrier = min_end - lp_t;
                    if barrier > max_barrier {
                        max_barrier = barrier;
                    }
                }
                if max_barrier <= 0.35 {
                    merged = true;
                    break;
                }
            }
        }
        if !merged {
            kept_modes.push(mode);
            if kept_modes.len() >= 8 {
                break;
            }
        }
    }

    let mode_converged = kept_modes[0].2;

    // Phase 1D: Dimension-independent basin audit (`STAGE_BASIN`, `dim <= 32`).
    // Pre-build & cache chart dense SPD whitenings so the audit runs in exact chart-whitened
    // coordinates with zero duplicate Hessian evaluations.
    let mut chart_affines: Vec<Option<AffineWhitening>> = vec![None; kept_modes.len()];
    if dim <= 32
        && mode_converged
        && kept_modes.len() < 8
        && phase1_cap.is_none_or(|cap| eval.eval_count + 2 * dim * kept_modes.len() < cap)
    {
        for (idx, (mu_k, _, _, dprec_k)) in kept_modes.iter().enumerate() {
            chart_affines[idx] = Some(build_dense_whitening(&mut eval, &funnel, mu_k, dprec_k)?);
        }
        run_basin_audit(
            &mut eval,
            &funnel,
            &mut kept_modes,
            &mut chart_affines,
            seed,
            max_lbfgs_iters,
            scout.init_grad_inf,
            phase1_cap,
        )?;
        // Re-sort modes and cached chart whitenings by descending log-density in case Phase 1D
        // discovered a higher-density mode.
        if kept_modes.len() > 1 {
            let mut paired: Vec<_> = kept_modes.into_iter().zip(chart_affines).collect();
            paired.sort_by(|a, b| b.0.1.total_cmp(&a.0.1));
            let (modes_sorted, affs_sorted): (Vec<_>, Vec<_>) = paired.into_iter().unzip();
            kept_modes = modes_sorted;
            chart_affines = affs_sorted;
        }
    }

    let mode_converged = kept_modes[0].2;
    let k_charts = kept_modes.len();

    if k_charts == 1 {
        // Single Coordinate Contract (K = 1):
        // Global T_aff(w) = mu_1 + S w, standardized chart (mu_tilde = 0, L_tilde = I) in q_0(z).
        let (ref mu1, lp1, _, ref dprec1) = kept_modes[0];
        let affine = if let Some(cached) = chart_affines[0].take() {
            cached
        } else if dim <= 128 {
            build_dense_whitening(&mut eval, &funnel, mu1, dprec1)?
        } else {
            build_diagonal_whitening(mu1, dprec1)
        };
        let allow_shear = options.enable_quadratic_shear
            && mode_converged
            && phase1_cap.is_none_or(|cap| eval.eval_count < cap);
        let shear = if allow_shear {
            try_fit_quadratic_shear(&mut eval, &funnel, &affine, seed, phase1_cap)?
        } else {
            QuadraticShear::identity(dim)
        };
        let chart = LocalChart {
            center: vec![0.0; dim],
            scale: AffineWhitening::identity(dim),
            weight: 1.0,
            mode_lp: lp1 + affine.log_det(),
        };
        let tf = FrozenTransform {
            dim,
            funnel,
            affine,
            shear,
            charts: vec![chart],
            pathfinder_starts,
            mode_converged,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (K=1) produced an invalid FrozenTransform"
        );
        Ok(tf)
    } else {
        // Single Coordinate Contract (K > 1):
        // Global T_aff = Id, T_qtm = Id; each chart retains its own (mu_k, L_k) in q_0(z).
        let mut charts = Vec::with_capacity(k_charts);
        let mut raw_log_w = Vec::with_capacity(k_charts);
        for (idx, (mu_k, lp_k, _, dprec_k)) in kept_modes.iter().enumerate() {
            let mut local_aff = if let Some(cached) = chart_affines[idx].take() {
                cached
            } else if dim <= 128 {
                build_dense_whitening(&mut eval, &funnel, mu_k, dprec_k)?
            } else {
                build_diagonal_whitening(mu_k, dprec_k)
            };
            // Store linear factor with zero shift inside `chart.scale` and center in `chart.center`.
            let center = local_aff.shift.clone();
            local_aff.shift.fill(0.0);
            let laplace_log_mass = lp_k + local_aff.log_det();
            raw_log_w.push(laplace_log_mass);
            charts.push(LocalChart {
                center,
                scale: local_aff,
                weight: 1.0 / (k_charts as f64),
                mode_lp: *lp_k,
            });
        }

        // Normalize chart weights with defensive floor pi_k >= 0.05 / K.
        let max_lw = raw_log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = raw_log_w.iter().map(|&lw| (lw - max_lw).exp()).sum();
        let floor_w = 0.05 / (k_charts as f64);
        let mut total_w = 0.0;
        for (ch, &lw) in charts.iter_mut().zip(raw_log_w.iter()) {
            let w_raw = if sum_e > 0.0 && sum_e.is_finite() {
                (lw - max_lw).exp() / sum_e
            } else {
                1.0 / (k_charts as f64)
            };
            ch.weight = w_raw.max(floor_w);
            total_w += ch.weight;
        }
        for ch in &mut charts {
            ch.weight /= total_w;
        }

        let tf = FrozenTransform {
            dim,
            funnel,
            affine: AffineWhitening::identity(dim),
            shear: QuadraticShear::identity(dim),
            charts,
            pathfinder_starts,
            mode_converged,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (K>1) produced an invalid FrozenTransform"
        );
        Ok(tf)
    }
}

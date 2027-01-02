//! Post-sampling frozen cross-fitted bridge integral estimation helpers for
//! [`OutputContract::IntegralEstimate`](super::config::OutputContract::IntegralEstimate).

use numenomics_core::oracle::{ExactNorm, NormGuard};
use numenomics_kernels::v06_checkers::v06_output_contract_allows_rqmc;

use super::config::CascadeConfig;
use super::diagnostics::CascadeDiagnostics;
use super::frozen_transport::{
    FrozenDiffeomorphism, FrozenPullbackTarget, FrozenTransport, FrozenTransportCoords,
};
use super::integral_estimate::{
    ExactIntegralEstimate, IntegralEstimateSummary, RelativeIntegralEstimate, output_contract_tag,
    run_cross_fit_bridge_exact, run_cross_fit_bridge_exact_mapped, run_cross_fit_bridge_relative,
    run_cross_fit_bridge_relative_mapped,
};
use super::whitebox::StructuralPulledTarget;
use crate::error::VNextError;
use crate::target::{Counted, EvalCounter, Target};

/// Format an `IntegralEstimate` diagnostic note with an optional coordinate-frame tag.
pub(super) fn format_integral_estimate_note(
    tag: Option<&str>,
    summary: &IntegralEstimateSummary,
) -> String {
    match tag {
        Some(t) => format!(
            "IntegralEstimate ({t}) RQMC+antithetic: logZ={:.3}±{:.3} abs={} status={:?} kish={:.1} khat={:.3} alpha={:.3}",
            summary.log_z_hat,
            summary.log_z_mcse,
            summary.is_absolute_evidence,
            summary.log_z_reliability,
            summary.kish_ess,
            summary.psis_khat,
            summary.defensive_alpha
        ),
        None => format!(
            "IntegralEstimate RQMC+antithetic: logZ={:.3}±{:.3} abs={} status={:?} kish={:.1} khat={:.3} alpha={:.3}",
            summary.log_z_hat,
            summary.log_z_mcse,
            summary.is_absolute_evidence,
            summary.log_z_reliability,
            summary.kish_ess,
            summary.psis_khat,
            summary.defensive_alpha
        ),
    }
}

/// Default maximum evaluation budget allocated to post-sampling cross-fitted bridge evidence.
pub(super) const DEFAULT_INTEGRAL_ESTIMATE_BUDGET: u64 = 8_192;

/// Run frozen cross-fitted optimal bridge sampling + digital-shift RQMC integral estimation
/// strictly when `OutputContract::IntegralEstimate` is requested (gated by Anneal-verified
/// `v06_output_contract_allows_rqmc`).
pub(super) fn maybe_run_integral_estimate<T: Target + Sync>(
    target: &T,
    chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    let total_draws: usize = chains.iter().map(Vec::len).sum();
    if total_draws < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let counter = EvalCounter::new();
    let counted = Counted::new(target, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => run_cross_fit_bridge_exact(
            exact_guard,
            chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
        )
        .map(ExactIntegralEstimate::into_summary),
        Err(_) => run_cross_fit_bridge_relative(
            NormGuard::up_to_constant(&counted),
            chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
        )
        .map(RelativeIntegralEstimate::into_summary),
    };
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes
                .push(format_integral_estimate_note(None, &summary));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` in permanently frozen transport `z`-coordinates via
/// [`FrozenPullbackTarget`] (`log p_Z(z) = log p(T(z)) + log|det J_T(z)|`), preserving exact
/// `log Z` while mapping moments back to original `x = T(z)` coordinates.
pub(super) fn maybe_run_frozen_transport_integral_estimate<
    T: Target + Sync,
    F: FrozenDiffeomorphism,
>(
    target: &T,
    transport: &F,
    z_chains: &FrozenTransportCoords,
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    if z_chains.total_draws() < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let counter = EvalCounter::new();
    let counted = Counted::new(target, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => {
            let pulled = FrozenPullbackTarget::from_norm_guard(exact_guard, transport);
            pulled
                .run_cross_fit_bridge_exact(z_chains, cfg.output_contract, cfg.seed, ie_budget)
                .map(ExactIntegralEstimate::into_summary)
        }
        Err(_) => {
            let pulled = FrozenPullbackTarget::new(&counted, transport);
            pulled
                .run_cross_fit_bridge_relative(z_chains, cfg.output_contract, cfg.seed, ie_budget)
                .map(RelativeIntegralEstimate::into_summary)
        }
    };
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes.push(format_integral_estimate_note(
                Some("frozen-transport"),
                &summary,
            ));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` on an outer diffeomorphism-wrapped target, composing any inner frozen
/// black-box transport `T_bb` (`z -> u`) when `Adaptive-WALNUTS` fitted one on top of the outer
/// white-box target (`u -> x`).
#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_run_mapped_with_frozen_transport<T: Target + Sync>(
    outer_pulled: &T,
    push_forward_outer: impl Fn(&[f64]) -> Vec<f64> + Sync,
    u_chains: &[Vec<Vec<f64>>],
    inner_transport: Option<&FrozenTransport>,
    inner_z_chains: Option<&FrozenTransportCoords>,
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    let Some((tf, z_chains)) = inner_transport.zip(inner_z_chains) else {
        return maybe_run_mapped_target_integral_estimate(
            outer_pulled,
            push_forward_outer,
            u_chains,
            cfg,
            rem_budget,
            diag,
        );
    };
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    if z_chains.total_draws() < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let orig_dim = outer_pulled.dim();
    let counter = EvalCounter::new();
    let counted = Counted::new(outer_pulled, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => {
            let composed = FrozenPullbackTarget::from_norm_guard(exact_guard, tf);
            composed
                .run_cross_fit_bridge_exact_with_moment_map(
                    z_chains,
                    cfg.output_contract,
                    cfg.seed,
                    ie_budget,
                    orig_dim,
                    |u| {
                        let x = push_forward_outer(u);
                        let m2 = x.iter().map(|v| v * v).collect();
                        Ok((x, m2))
                    },
                )
                .map(ExactIntegralEstimate::into_summary)
        }
        Err(_) => {
            let composed = FrozenPullbackTarget::new(&counted, tf);
            composed
                .run_cross_fit_bridge_relative_with_moment_map(
                    z_chains,
                    cfg.output_contract,
                    cfg.seed,
                    ie_budget,
                    orig_dim,
                    |u| {
                        let x = push_forward_outer(u);
                        let m2 = x.iter().map(|v| v * v).collect();
                        Ok((x, m2))
                    },
                )
                .map(RelativeIntegralEstimate::into_summary)
        }
    };
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes.push(format_integral_estimate_note(
                Some("orig-coord+frozen-transport"),
                &summary,
            ));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` on any diffeomorphism-wrapped target, mapping moments back into
/// original coordinates via `push_forward`.
pub(super) fn maybe_run_mapped_target_integral_estimate<T: Target + Sync>(
    pulled: &T,
    push_forward: impl Fn(&[f64]) -> Vec<f64> + Sync,
    v_chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    let total_draws: usize = v_chains.iter().map(Vec::len).sum();
    if total_draws < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let orig_dim = pulled.dim();
    let counter = EvalCounter::new();
    let counted = Counted::new(pulled, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => run_cross_fit_bridge_exact_mapped(
            exact_guard,
            v_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            orig_dim,
            |v| {
                let z = push_forward(v);
                let m2 = z.iter().map(|x| x * x).collect();
                Ok((z, m2))
            },
        )
        .map(ExactIntegralEstimate::into_summary),
        Err(_) => run_cross_fit_bridge_relative_mapped(
            NormGuard::up_to_constant(&counted),
            v_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            orig_dim,
            |v| {
                let z = push_forward(v);
                let m2 = z.iter().map(|x| x * x).collect();
                Ok((z, m2))
            },
        )
        .map(RelativeIntegralEstimate::into_summary),
    };
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes
                .push(format_integral_estimate_note(Some("orig-coord"), &summary));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Push Rao-Blackwellized conditional moments `(E[u | u_core], Cov(u_elim | u_core))` back through
/// an optional leading affine peel into original `z`-coordinates `(E[z | u_core], E[z_j^2 | u_core])`.
fn push_forward_conditional_moments(
    mean_u: Vec<f64>,
    cov_elim: &[f64],
    elim_coords: &[usize],
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
) -> (Vec<f64>, Vec<f64>) {
    let d = mean_u.len();
    let b = elim_coords.len();
    if let Some(peel) = peeled.affine_peel() {
        let mut mean_z = vec![0.0_f64; d];
        let mut m2_z = vec![0.0_f64; d];
        for r in 0..d {
            let row_off = r * d;
            let mut m = 0.0_f64;
            for col in 0..d {
                m += peel.matrix_a_inv[row_off + col] * (mean_u[col] - peel.shift_b[col]);
            }
            let mut var_r = 0.0_f64;
            for i in 0..b {
                let ai = peel.matrix_a_inv[row_off + elim_coords[i]];
                if ai == 0.0 {
                    continue;
                }
                for j in 0..b {
                    let aj = peel.matrix_a_inv[row_off + elim_coords[j]];
                    var_r += ai * cov_elim[i * b + j] * aj;
                }
            }
            mean_z[r] = m;
            m2_z[r] = m * m + var_r;
        }
        (mean_z, m2_z)
    } else {
        let mut m2_u: Vec<f64> = mean_u.iter().map(|m| m * m).collect();
        for i in 0..b {
            m2_u[elim_coords[i]] += cov_elim[i * b + i];
        }
        (mean_u, m2_u)
    }
}

/// Run `IntegralEstimate` under any Layer-2 conditional-Gaussian collapse (Schur, Woodbury, or
/// uncollapsed-GP) using exact Rao-Blackwellized conditional moments `E[z | u_core]` and
/// `E[z_j^2 | u_core]` in full original `D`-dimensional coordinates.
///
/// Returns `(summary, core_evals_used)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_run_collapsed_integral_estimate<T, F>(
    collapsed: &T,
    label: &str,
    elim_coords: &[usize],
    conditional_moments: F,
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    core_chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    rem_budget: u64,
    inner_per_eval: u64,
    diag: &mut CascadeDiagnostics,
) -> (Option<IntegralEstimateSummary>, u64)
where
    T: Target + Sync,
    F: Fn(&[f64]) -> Option<(Vec<f64>, Vec<f64>)> + Sync,
{
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return (None, 0);
    }
    let total_draws: usize = core_chains.iter().map(Vec::len).sum();
    if total_draws < 8 {
        return (None, 0);
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        (rem_budget / inner_per_eval.max(1)).min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return (None, 0);
    }
    let d = peeled.dim();
    let counter = EvalCounter::new();
    let counted = Counted::new(collapsed, &counter);
    let res = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => run_cross_fit_bridge_exact_mapped(
            exact_guard,
            core_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            d,
            |u_core| {
                let (mean_u, cov_elim) = conditional_moments(u_core).ok_or_else(|| {
                    VNextError::Numerical(format!("{label} conditional moments failed"))
                })?;
                Ok(push_forward_conditional_moments(
                    mean_u,
                    &cov_elim,
                    elim_coords,
                    peeled,
                ))
            },
        )
        .map(ExactIntegralEstimate::into_summary),
        Err(_) => run_cross_fit_bridge_relative_mapped(
            NormGuard::up_to_constant(&counted),
            core_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            d,
            |u_core| {
                let (mean_u, cov_elim) = conditional_moments(u_core).ok_or_else(|| {
                    VNextError::Numerical(format!("{label} conditional moments failed"))
                })?;
                Ok(push_forward_conditional_moments(
                    mean_u,
                    &cov_elim,
                    elim_coords,
                    peeled,
                ))
            },
        )
        .map(RelativeIntegralEstimate::into_summary),
    };
    let used = counter.total();
    match res {
        Ok(summary) => (Some(summary), used),
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            (None, used)
        }
    }
}

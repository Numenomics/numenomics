//! Post-fit workflow evaluation and prior-sensitivity diagnostics over [`NumFit`]:
//!
//! - **PSIS-LOO & WAIC** ([`compute_loo`]): Hurwitz-Zeta debiased Pareto-smoothed
//!   importance sampling (`numenomics_diag::psis::compute_hz_psis`) over pointwise
//!   observed log-likelihoods from [`PointwiseLogLik`].
//! - **Model Comparison** ([`loo_compare`]): Paired pointwise `elpd_diff` ranking and
//!   standard error relative to the top-performing model.
//! - **Bayesian Stacking** ([`stacking_weights`]): Yao et al. (2018) convex simplex
//!   optimization maximizing the leave-one-out log predictive score.
//! - **Power-Scaling Sensitivity** ([`power_scale_sensitivity`]): Kallioinen et al.
//!   (2024) `priorsense` importance-sampling diagnostics distinguishing well-identified
//!   parameters from prior-data conflict and weak-likelihood / prior dominance.

use crate::effects::PointwiseLogLik;
use crate::fit::NumFit;
use numenomics_core::result::TailIndexOutcome;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_model::{FactorKind, FactorRole, Model, Outcome};
use numenomics_passes::BoundData;
use numenomics_ref::math::log_sum_exp;
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Default power-scaling exponent `alpha > 1.0` for Kallioinen et al. (2024) `priorsense`.
pub const DEFAULT_POWER_SCALE_ALPHA: f64 = 1.05;

/// Sensitivity threshold distinguishing meaningful prior/likelihood influence.
const SENSITIVITY_THRESHOLD: f64 = 0.05;

/// Maximum iterations for Bayesian stacking optimization.
const STACKING_MAX_ITERS: usize = 10_000;

/// KKT optimality gap tolerance for Bayesian stacking convergence.
const STACKING_TOL: f64 = 1e-9;

/// Complete PSIS-LOO and WAIC evaluation result for a fitted model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LooResult {
    /// Model name recorded in the [`NumFit`].
    pub model_name: String,
    /// Number of posterior draws evaluated.
    pub n_draws: usize,
    /// Number of observed likelihood terms evaluated.
    pub n_obs: usize,
    /// Expected log pointwise predictive density estimated via PSIS-LOO.
    pub elpd_loo: f64,
    /// Standard error of [`Self::elpd_loo`] (`sqrt(n_obs * var(pointwise_elpd))`).
    pub se_elpd_loo: f64,
    /// Effective number of parameters estimated via PSIS-LOO (`lppd - elpd_loo`).
    pub p_loo: f64,
    /// Expected log pointwise predictive density estimated via WAIC.
    pub elpd_waic: f64,
    /// Effective number of parameters estimated via WAIC (`sum_i var_s(log_lik[s][i])`).
    pub p_waic: f64,
    /// Maximum Pareto tail index `k` across all observations.
    pub max_pareto_k: f64,
    /// Count of observations with `k <= 0.5` (reliable finite-variance IS).
    pub n_k_good: usize,
    /// Count of observations with `0.5 < k <= 0.7` (moderate / infinite variance).
    pub n_k_ok: usize,
    /// Count of observations with `k > 0.7` (or non-finite; unreliable IS).
    pub n_k_bad: usize,
    /// Count of observations with `k > 1.0` (or non-finite; severely unreliable IS).
    pub n_k_very_bad: usize,
    /// Per-observation PSIS-LOO predictive density contributions.
    pub pointwise_elpd: Vec<f64>,
    /// Per-observation Pareto tail shape diagnostics `k`.
    pub pointwise_pareto_k: Vec<f64>,
}

impl LooResult {
    /// Formats a compact human-readable summary of PSIS-LOO and WAIC diagnostics.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "PSIS-LOO: {} ({} draws, {} obs)",
            self.model_name, self.n_draws, self.n_obs
        );
        let _ = writeln!(
            out,
            "  elpd_loo:  {:>10.3} (se {:.3})",
            self.elpd_loo, self.se_elpd_loo
        );
        let _ = writeln!(out, "  p_loo:     {:>10.3}", self.p_loo);
        let _ = writeln!(out, "  elpd_waic: {:>10.3}", self.elpd_waic);
        let _ = writeln!(out, "  p_waic:    {:>10.3}", self.p_waic);
        let _ = writeln!(
            out,
            "  Pareto k:  max={:.3} | good(<=0.5)={} ok(<=0.7)={} bad(>0.7)={} very_bad(>1.0)={}",
            self.max_pareto_k, self.n_k_good, self.n_k_ok, self.n_k_bad, self.n_k_very_bad
        );
        out
    }
}

/// One row of a [`loo_compare`] model-comparison table sorted best-first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LooCompareRow {
    /// Label supplied for this model.
    pub name: String,
    /// Total PSIS-LOO expected log predictive density.
    pub elpd_loo: f64,
    /// Standard error of `elpd_loo`.
    pub se_elpd_loo: f64,
    /// Difference `elpd_loo - best.elpd_loo` (`0.0` for best model, negative otherwise).
    pub elpd_diff: f64,
    /// Paired standard error `sqrt(n_obs * sample_var(elpd_best_i - elpd_m_i))`.
    pub se_diff: f64,
    /// Effective number of parameters `p_loo`.
    pub p_loo: f64,
    /// Maximum Pareto tail index `k` across observations.
    pub max_pareto_k: f64,
}

/// Power-scaling sensitivity diagnostics for a single tracked scalar parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerScaleParam {
    /// Scalar parameter column name matching [`NumFit::param_names`].
    pub name: String,
    /// Unweighted posterior sample mean.
    pub mean: f64,
    /// Unweighted posterior sample standard deviation.
    pub sd: f64,
    /// Combined symmetric prior power-scaling sensitivity (`W_2`-normalized).
    pub prior_sensitivity: f64,
    /// Combined symmetric likelihood power-scaling sensitivity (`W_2`-normalized).
    pub lik_sensitivity: f64,
    /// Normalized prior mean shift `|mu(alpha) - mu(1/alpha)| / (2 * ln(alpha) * sd)`.
    pub prior_mean_shift: f64,
    /// Normalized likelihood mean shift `|mu(alpha) - mu(1/alpha)| / (2 * ln(alpha) * sd)`.
    pub lik_mean_shift: f64,
    /// Human-readable classification (`"well-identified"`, `"prior-data conflict"`,
    /// `"weak likelihood / prior-dominated"`, or `"likelihood-dominated"`).
    pub diagnosis: String,
}

/// Result of Kallioinen et al. (2024) `priorsense` power-scaling sensitivity analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerScaleResult {
    /// Model name recorded in the [`NumFit`].
    pub model_name: String,
    /// Number of posterior draws evaluated.
    pub n_draws: usize,
    /// Power-scaling factor `alpha > 1.0` applied symmetrically as `alpha` and `1/alpha`.
    pub alpha: f64,
    /// Pareto `k` diagnostic for prior power scaling at `1/alpha`.
    pub prior_pareto_k_lo: f64,
    /// Pareto `k` diagnostic for prior power scaling at `alpha`.
    pub prior_pareto_k_hi: f64,
    /// Pareto `k` diagnostic for likelihood power scaling at `1/alpha`.
    pub lik_pareto_k_lo: f64,
    /// Pareto `k` diagnostic for likelihood power scaling at `alpha`.
    pub lik_pareto_k_hi: f64,
    /// Per-parameter power-scaling sensitivity metrics and classifications.
    pub params: Vec<PowerScaleParam>,
}

impl PowerScaleResult {
    /// Formats an aligned text table summarizing `priorsense` diagnostics.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Power-Scale Sensitivity (priorsense): {} ({} draws, alpha={:.3})",
            self.model_name, self.n_draws, self.alpha
        );
        let _ = writeln!(
            out,
            "  Pareto k:  prior=[{:.3}, {:.3}]  lik=[{:.3}, {:.3}]",
            self.prior_pareto_k_lo,
            self.prior_pareto_k_hi,
            self.lik_pareto_k_lo,
            self.lik_pareto_k_hi
        );
        out.push('\n');
        let _ = writeln!(
            out,
            "{:<20} | {:>9} | {:>9} | {:>9} | {:>9} | diagnosis",
            "param", "mean", "sd", "prior", "lik"
        );
        let _ = writeln!(
            out,
            "{:-<20}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<24}",
            "", "", "", "", "", ""
        );
        for param in &self.params {
            let _ = writeln!(
                out,
                "{:<20} | {:>9.4} | {:>9.4} | {:>9.4} | {:>9.4} | {}",
                param.name,
                param.mean,
                param.sd,
                param.prior_sensitivity,
                param.lik_sensitivity,
                param.diagnosis
            );
        }
        out
    }
}

/// Computes PSIS-LOO (via `compute_hz_psis`) and WAIC from a persisted [`NumFit`] and data.
///
/// Recompiles `fit.num_source`, evaluates pointwise observed log-likelihoods across every
/// draw using [`PointwiseLogLik`], and runs Hurwitz-Zeta debiased PSIS on `-log_lik[..][i]`
/// for each observation `i`.
///
/// # Errors
/// Returns an error string if the fit is invalid/empty, `num_source` fails to compile,
/// no observed likelihood terms exist, or pointwise log-likelihood evaluation fails.
pub fn compute_loo(fit: &NumFit, data: &BoundData) -> Result<LooResult, String> {
    let (model, ref_data, ll_matrix) = evaluate_log_lik_matrix(fit, data)?;
    let n_draws = ll_matrix.len();
    let n_obs = ll_matrix.first().map_or(0, Vec::len);
    if n_obs == 0 {
        return Err(format!(
            "model `{}` has zero observed likelihood terms for PSIS-LOO",
            model.name
        ));
    }
    let _ = ref_data;

    let ln_draws = usize_to_f64(n_draws).ln();
    let mut pointwise_elpd = Vec::with_capacity(n_obs);
    let mut pointwise_pareto_k = Vec::with_capacity(n_obs);
    let mut obs_ll = vec![0.0_f64; n_draws];
    let mut neg_ll = vec![0.0_f64; n_draws];
    let mut weighted_ll = vec![0.0_f64; n_draws];

    let mut elpd_loo = 0.0_f64;
    let mut p_loo = 0.0_f64;
    let mut elpd_waic = 0.0_f64;
    let mut p_waic = 0.0_f64;
    let mut max_pareto_k: Option<f64> = None;
    let mut n_k_good = 0usize;
    let mut n_k_ok = 0usize;
    let mut n_k_bad = 0usize;
    let mut n_k_very_bad = 0usize;

    for obs_idx in 0..n_obs {
        for (draw_idx, row) in ll_matrix.iter().enumerate() {
            let val = row[obs_idx];
            obs_ll[draw_idx] = val;
            neg_ll[draw_idx] = -val;
        }

        let lppd_i = log_sum_exp(&obs_ll) - ln_draws;
        let var_i = sample_variance(&obs_ll);
        elpd_waic += lppd_i - var_i;
        p_waic += var_i;

        let psis = compute_hz_psis(&neg_ll, TiedWeightsPolicy::Sentinel(0.0));
        let pareto_k = extract_pareto_k(psis.tail_index);
        if pareto_k.is_finite() {
            max_pareto_k = Some(max_pareto_k.map_or(pareto_k, |cur| cur.max(pareto_k)));
            if pareto_k <= 0.5 {
                n_k_good += 1;
            } else if pareto_k <= 0.7 {
                n_k_ok += 1;
            } else {
                n_k_bad += 1;
                if pareto_k > 1.0 {
                    n_k_very_bad += 1;
                }
            }
        } else {
            n_k_bad += 1;
            n_k_very_bad += 1;
            max_pareto_k = Some(f64::INFINITY);
        }

        for draw_idx in 0..n_draws {
            weighted_ll[draw_idx] = psis.smoothed_log_weights[draw_idx] + obs_ll[draw_idx];
        }
        let elpd_i = log_sum_exp(&weighted_ll);
        if !elpd_i.is_finite() {
            return Err(format!(
                "non-finite PSIS-LOO contribution at observation {obs_idx}"
            ));
        }

        elpd_loo += elpd_i;
        p_loo += lppd_i - elpd_i;
        pointwise_elpd.push(elpd_i);
        pointwise_pareto_k.push(pareto_k);
    }

    let se_elpd_loo = if n_obs > 1 {
        (usize_to_f64(n_obs) * sample_variance(&pointwise_elpd)).sqrt()
    } else {
        0.0
    };

    Ok(LooResult {
        model_name: fit.model_name.clone(),
        n_draws,
        n_obs,
        elpd_loo,
        se_elpd_loo,
        p_loo,
        elpd_waic,
        p_waic,
        max_pareto_k: max_pareto_k.unwrap_or(f64::NAN),
        n_k_good,
        n_k_ok,
        n_k_bad,
        n_k_very_bad,
        pointwise_elpd,
        pointwise_pareto_k,
    })
}

/// Compares multiple fitted models by descending PSIS-LOO `elpd_loo`.
///
/// Computes `elpd_diff` relative to the highest-scoring model (`0.0` for rank 0,
/// negative for lower-ranked models) and paired `se_diff = sqrt(n_obs * sample_var(best - m))`.
///
/// # Errors
/// Returns an error string if `models` is empty, models have mismatched `n_obs`, or any
/// model has inconsistent `pointwise_elpd` length.
pub fn loo_compare(models: &[(&str, &LooResult)]) -> Result<Vec<LooCompareRow>, String> {
    let Some((_, first)) = models.first() else {
        return Err("loo_compare requires at least one model".to_owned());
    };
    let expected_obs = first.n_obs;
    for &(label, res) in models {
        if res.n_obs != expected_obs {
            return Err(format!(
                "model `{label}` has n_obs={}, expected {expected_obs}",
                res.n_obs
            ));
        }
        if res.pointwise_elpd.len() != expected_obs {
            return Err(format!(
                "model `{label}` has {} pointwise_elpd values, expected {expected_obs}",
                res.pointwise_elpd.len()
            ));
        }
    }

    let mut ordered: Vec<(&str, &LooResult)> = models.to_vec();
    ordered.sort_by(|left, right| right.1.elpd_loo.total_cmp(&left.1.elpd_loo));

    let best = ordered[0].1;
    let mut rows = Vec::with_capacity(ordered.len());
    let mut diffs = vec![0.0_f64; expected_obs];

    for (rank, &(label, res)) in ordered.iter().enumerate() {
        let (elpd_diff, se_diff) = if rank == 0 {
            (0.0, 0.0)
        } else {
            for (slot, (&best_i, &cur_i)) in diffs
                .iter_mut()
                .zip(best.pointwise_elpd.iter().zip(&res.pointwise_elpd))
            {
                *slot = best_i - cur_i;
            }
            let se = if expected_obs > 1 {
                (usize_to_f64(expected_obs) * sample_variance(&diffs)).sqrt()
            } else {
                0.0
            };
            (res.elpd_loo - best.elpd_loo, se)
        };

        rows.push(LooCompareRow {
            name: label.to_owned(),
            elpd_loo: res.elpd_loo,
            se_elpd_loo: res.se_elpd_loo,
            elpd_diff,
            se_diff,
            p_loo: res.p_loo,
            max_pareto_k: res.max_pareto_k,
        });
    }

    Ok(rows)
}

/// Computes Yao et al. (2018) Bayesian stacking weights on the probability simplex.
///
/// Maximizes the concave objective `sum_i log(sum_m w_m * exp(elpd_{m,i}))` subject to
/// `w_m >= 0` and `sum_m w_m = 1` using log-sum-exp stabilized multiplicative (EM) and
/// exact-line-search Frank-Wolfe updates.
///
/// # Errors
/// Returns an error string if `models` is empty, `n_obs == 0`, models have mismatched
/// `n_obs`, or any pointwise `elpd` entry is non-finite.
#[allow(clippy::too_many_lines)]
pub fn stacking_weights(models: &[&LooResult]) -> Result<Vec<f64>, String> {
    let n_models = models.len();
    if n_models == 0 {
        return Err("stacking_weights requires at least one model".to_owned());
    }
    let n_obs = models[0].n_obs;
    if n_obs == 0 {
        return Err("stacking_weights requires n_obs >= 1".to_owned());
    }
    for (model_idx, res) in models.iter().enumerate() {
        if res.n_obs != n_obs {
            return Err(format!(
                "stacking model {model_idx} (`{}`) has n_obs={}, expected {n_obs}",
                res.model_name, res.n_obs
            ));
        }
        if res.pointwise_elpd.len() != n_obs {
            return Err(format!(
                "stacking model {model_idx} (`{}`) has {} pointwise_elpd values, expected {n_obs}",
                res.model_name,
                res.pointwise_elpd.len()
            ));
        }
        if res.pointwise_elpd.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "stacking model {model_idx} (`{}`) contains non-finite pointwise_elpd",
                res.model_name
            ));
        }
    }
    if n_models == 1 {
        return Ok(vec![1.0]);
    }

    // Shift each observation row by its maximum elpd so exp(...) stays in (0, 1].
    let mut likelihood_rows = Vec::with_capacity(n_obs);
    for obs_idx in 0..n_obs {
        let row_max = models
            .iter()
            .map(|m| m.pointwise_elpd[obs_idx])
            .fold(f64::NEG_INFINITY, f64::max);
        let shifted: Vec<f64> = models
            .iter()
            .map(|m| (m.pointwise_elpd[obs_idx] - row_max).exp())
            .collect();
        likelihood_rows.push(shifted);
    }

    let n_obs_f = usize_to_f64(n_obs);
    let mut weights = vec![1.0 / usize_to_f64(n_models); n_models];
    let mut denom = vec![0.0_f64; n_obs];
    let mut grads = vec![0.0_f64; n_models];
    let mut em_candidate = vec![0.0_f64; n_models];
    let mut fw_candidate = vec![0.0_f64; n_models];

    for _ in 0..STACKING_MAX_ITERS {
        for (obs_idx, row) in likelihood_rows.iter().enumerate() {
            let mut mix = 0.0_f64;
            for (&weight, &lik) in weights.iter().zip(row) {
                mix += weight * lik;
            }
            denom[obs_idx] = mix.max(1e-300);
        }

        grads.fill(0.0);
        for (row, &mix) in likelihood_rows.iter().zip(&denom) {
            let inv_mix = 1.0 / mix;
            for (grad, &lik) in grads.iter_mut().zip(row) {
                *grad += lik * inv_mix;
            }
        }

        let (best_idx, best_grad) = grads
            .iter()
            .copied()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .unwrap_or((0, 0.0));
        let kkt_gap = best_grad - n_obs_f;
        if kkt_gap <= STACKING_TOL {
            break;
        }

        for (slot, (&weight, &grad)) in em_candidate.iter_mut().zip(weights.iter().zip(&grads)) {
            *slot = weight * grad / n_obs_f;
        }
        normalize_simplex(&mut em_candidate);

        let step = exact_frank_wolfe_step(&likelihood_rows, &denom, best_idx);
        for (idx, (slot, &weight)) in fw_candidate.iter_mut().zip(&weights).enumerate() {
            let target = if idx == best_idx { 1.0 } else { 0.0 };
            *slot = weight.mul_add(1.0 - step, target * step);
        }
        normalize_simplex(&mut fw_candidate);

        let em_score = stacking_log_score(&likelihood_rows, &em_candidate);
        let fw_score = stacking_log_score(&likelihood_rows, &fw_candidate);
        let chosen = if fw_score >= em_score {
            &fw_candidate
        } else {
            &em_candidate
        };
        let max_change = weights
            .iter()
            .zip(chosen)
            .map(|(&old, &new)| (old - new).abs())
            .fold(0.0_f64, f64::max);
        weights.copy_from_slice(chosen);
        if max_change <= 1e-12 {
            break;
        }
    }

    normalize_simplex(&mut weights);
    Ok(weights)
}

/// Evaluates Kallioinen et al. (2024) `priorsense` power-scaling sensitivity over a [`NumFit`].
///
/// Perturbs the prior and likelihood log-densities separately by exponents `alpha` and
/// `1 / alpha` (`alpha > 1.0`), stabilizes importance weights with `compute_hz_psis`,
/// and reports normalized sensitivity metrics and conflict/dominance diagnoses for every
/// tracked parameter.
///
/// # Errors
/// Returns an error string if `alpha` is not finite and strictly greater than `1.0`,
/// the fit is invalid/empty, `num_source` fails to compile, or prior/likelihood
/// evaluation fails.
pub fn power_scale_sensitivity(
    fit: &NumFit,
    data: &BoundData,
    alpha: f64,
) -> Result<PowerScaleResult, String> {
    if !alpha.is_finite() || alpha <= 1.0 {
        return Err(format!(
            "power-scaling exponent `alpha` must be finite and > 1.0, got {alpha}"
        ));
    }
    let (model, ref_data, ll_matrix) = evaluate_log_lik_matrix(fit, data)?;
    let n_draws = ll_matrix.len();
    let log_lik: Vec<f64> = ll_matrix.iter().map(|row| row.iter().sum()).collect();

    let mut prior_model = model.clone();
    prior_model.factors.retain(|factor| {
        !matches!(
            factor.kind,
            FactorKind::Dist {
                role: FactorRole::Observed,
                ..
            }
        )
    });
    let prior_interp = RefInterpreter::new(&prior_model);
    let columns = parse_param_columns(&fit.param_names);

    let mut log_prior = Vec::with_capacity(n_draws);
    for (draw_idx, row) in fit.draws.iter().enumerate() {
        let params = unpack_draw_to_params(&columns, row);
        match prior_interp.eval_log_density(&ref_data, &params) {
            Outcome::Finite(val) => log_prior.push(val),
            Outcome::OutsideSupport => {
                return Err(format!(
                    "draw {draw_idx} landed outside prior support during priorsense"
                ));
            }
            Outcome::Fault { kind, message, .. } => {
                return Err(format!(
                    "prior evaluation fault on draw {draw_idx} ({kind}): {message}"
                ));
            }
        }
    }

    let delta_lo = (1.0 / alpha) - 1.0;
    let delta_hi = alpha - 1.0;
    let prior_lw_lo: Vec<f64> = log_prior.iter().map(|&lp| delta_lo * lp).collect();
    let prior_lw_hi: Vec<f64> = log_prior.iter().map(|&lp| delta_hi * lp).collect();
    let lik_lw_lo: Vec<f64> = log_lik.iter().map(|&ll| delta_lo * ll).collect();
    let lik_lw_hi: Vec<f64> = log_lik.iter().map(|&ll| delta_hi * ll).collect();

    let psis_prior_lo = compute_hz_psis(&prior_lw_lo, TiedWeightsPolicy::Sentinel(0.0));
    let psis_prior_hi = compute_hz_psis(&prior_lw_hi, TiedWeightsPolicy::Sentinel(0.0));
    let psis_lik_lo = compute_hz_psis(&lik_lw_lo, TiedWeightsPolicy::Sentinel(0.0));
    let psis_lik_hi = compute_hz_psis(&lik_lw_hi, TiedWeightsPolicy::Sentinel(0.0));

    let prior_lo_weights = exp_normalized_weights(&psis_prior_lo.smoothed_log_weights);
    let prior_hi_weights = exp_normalized_weights(&psis_prior_hi.smoothed_log_weights);
    let lik_lo_weights = exp_normalized_weights(&psis_lik_lo.smoothed_log_weights);
    let lik_hi_weights = exp_normalized_weights(&psis_lik_hi.smoothed_log_weights);

    let delta_scale = 2.0 * alpha.ln();
    let mut col_buf = Vec::with_capacity(n_draws);
    let mut params = Vec::with_capacity(fit.param_names.len());

    for (col_idx, name) in fit.param_names.iter().enumerate() {
        col_buf.clear();
        for row in &fit.draws {
            col_buf.push(row[col_idx]);
        }
        let mean = sample_mean(&col_buf);
        let sd = sample_variance(&col_buf).sqrt();

        let (prior_mu_lo, prior_sd_lo) =
            weighted_mean_and_sd(&fit.draws, col_idx, &prior_lo_weights);
        let (prior_mu_hi, prior_sd_hi) =
            weighted_mean_and_sd(&fit.draws, col_idx, &prior_hi_weights);
        let (lik_mu_lo, lik_sd_lo) = weighted_mean_and_sd(&fit.draws, col_idx, &lik_lo_weights);
        let (lik_mu_hi, lik_sd_hi) = weighted_mean_and_sd(&fit.draws, col_idx, &lik_hi_weights);

        let (prior_mean_shift, prior_sensitivity) = compute_scaled_sensitivity(
            prior_mu_lo,
            prior_sd_lo,
            prior_mu_hi,
            prior_sd_hi,
            sd,
            delta_scale,
        );
        let (lik_mean_shift, lik_sensitivity) =
            compute_scaled_sensitivity(lik_mu_lo, lik_sd_lo, lik_mu_hi, lik_sd_hi, sd, delta_scale);

        let diagnosis = classify_power_scale(prior_sensitivity, lik_sensitivity).to_owned();
        params.push(PowerScaleParam {
            name: name.clone(),
            mean,
            sd,
            prior_sensitivity,
            lik_sensitivity,
            prior_mean_shift,
            lik_mean_shift,
            diagnosis,
        });
    }

    Ok(PowerScaleResult {
        model_name: fit.model_name.clone(),
        n_draws,
        alpha,
        prior_pareto_k_lo: extract_pareto_k(psis_prior_lo.tail_index),
        prior_pareto_k_hi: extract_pareto_k(psis_prior_hi.tail_index),
        lik_pareto_k_lo: extract_pareto_k(psis_lik_lo.tail_index),
        lik_pareto_k_hi: extract_pareto_k(psis_lik_hi.tail_index),
        params,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ParamColumn {
    var_name: String,
    index: Option<usize>,
}

fn evaluate_log_lik_matrix(
    fit: &NumFit,
    data: &BoundData,
) -> Result<(Model, DataEnv, Vec<Vec<f64>>), String> {
    if fit.num_source.trim().is_empty() {
        return Err("NumFit is missing embedded `num_source`".to_owned());
    }
    if fit.draws.is_empty() {
        return Err("NumFit contains zero posterior draws".to_owned());
    }
    let expected_cols = fit.param_names.len();
    for (draw_idx, row) in fit.draws.iter().enumerate() {
        if row.len() != expected_cols {
            return Err(format!(
                "NumFit draw row {draw_idx} has length {}, expected {expected_cols}",
                row.len()
            ));
        }
    }

    let model = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|err| format!("failed to compile embedded `.num` source: {err}"))?;

    let mut dim_sizes = fit.dim_sizes.clone();
    for (dim_name, &size) in &data.dim_sizes {
        dim_sizes.insert(dim_name.clone(), size);
    }
    let ref_data = DataEnv {
        dim_sizes,
        reals: data.reals.clone(),
        ints: data.ints.clone(),
    };
    let columns = parse_param_columns(&fit.param_names);
    let mut ll_matrix = Vec::with_capacity(fit.draws.len());

    for (draw_idx, row) in fit.draws.iter().enumerate() {
        let params = unpack_draw_to_params(&columns, row);
        let res = PointwiseLogLik
            .eval(&model, &ref_data, &params)
            .map_err(|err| format!("PointwiseLogLik failed on draw {draw_idx}: {err}"))?;
        ll_matrix.push(res.log_lik);
    }

    Ok((model, ref_data, ll_matrix))
}

fn parse_param_columns(names: &[String]) -> Vec<ParamColumn> {
    names
        .iter()
        .map(|name| {
            if let Some(open) = name.rfind('[')
                && name.ends_with(']')
                && let Ok(index) = name[open + 1..name.len() - 1].parse::<usize>()
            {
                ParamColumn {
                    var_name: name[..open].to_owned(),
                    index: Some(index),
                }
            } else {
                ParamColumn {
                    var_name: name.clone(),
                    index: None,
                }
            }
        })
        .collect()
}

fn unpack_draw_to_params(columns: &[ParamColumn], row: &[f64]) -> ParamEnv {
    let mut reals: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (col, &val) in columns.iter().zip(row) {
        let entry = reals.entry(col.var_name.clone()).or_default();
        if let Some(index) = col.index {
            if entry.len() <= index {
                entry.resize(index + 1, 0.0);
            }
            entry[index] = val;
        } else {
            entry.push(val);
        }
    }
    ParamEnv {
        reals,
        discrete: BTreeMap::new(),
    }
}

fn extract_pareto_k(outcome: TailIndexOutcome) -> f64 {
    match outcome {
        TailIndexOutcome::Finite(val) | TailIndexOutcome::TiedWeightsSentinel(val) => val,
        TailIndexOutcome::TiedWeightsUndefined => f64::NAN,
    }
}

fn exp_normalized_weights(log_weights: &[f64]) -> Vec<f64> {
    let mut weights: Vec<f64> = log_weights
        .iter()
        .map(|&lw| if lw.is_finite() { lw.exp() } else { 0.0 })
        .collect();
    let total: f64 = weights.iter().sum();
    if total > 0.0 && total.is_finite() {
        for weight in &mut weights {
            *weight /= total;
        }
    }
    weights
}

fn weighted_mean_and_sd(draws: &[Vec<f64>], col_idx: usize, weights: &[f64]) -> (f64, f64) {
    let mut mean = 0.0_f64;
    for (row, &weight) in draws.iter().zip(weights) {
        mean += weight * row[col_idx];
    }
    let mut var = 0.0_f64;
    for (row, &weight) in draws.iter().zip(weights) {
        let diff = row[col_idx] - mean;
        var += weight * diff * diff;
    }
    (mean, var.max(0.0).sqrt())
}

fn compute_scaled_sensitivity(
    mu_lo: f64,
    sd_lo: f64,
    mu_hi: f64,
    sd_hi: f64,
    posterior_sd: f64,
    delta_scale: f64,
) -> (f64, f64) {
    if !posterior_sd.is_finite()
        || posterior_sd <= 0.0
        || !delta_scale.is_finite()
        || delta_scale <= 0.0
    {
        return (0.0, 0.0);
    }
    let denom = delta_scale * posterior_sd;
    let mean_diff = mu_hi - mu_lo;
    let sd_diff = sd_hi - sd_lo;
    let mean_shift = mean_diff.abs() / denom;
    let combined = mean_diff.hypot(sd_diff) / denom;
    (mean_shift, combined)
}

fn classify_power_scale(prior_sens: f64, lik_sens: f64) -> &'static str {
    if prior_sens >= SENSITIVITY_THRESHOLD && lik_sens >= SENSITIVITY_THRESHOLD {
        "prior-data conflict"
    } else if prior_sens >= SENSITIVITY_THRESHOLD {
        "weak likelihood / prior-dominated"
    } else if lik_sens >= SENSITIVITY_THRESHOLD {
        "well-identified"
    } else {
        "likelihood-dominated"
    }
}

fn sample_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / usize_to_f64(values.len())
}

fn sample_variance(values: &[f64]) -> f64 {
    let count = values.len();
    if count <= 1 {
        return 0.0;
    }
    let mean = sample_mean(values);
    let sq_sum: f64 = values
        .iter()
        .map(|&val| {
            let diff = val - mean;
            diff * diff
        })
        .sum();
    sq_sum / usize_to_f64(count - 1)
}

fn stacking_log_score(likelihood_rows: &[Vec<f64>], weights: &[f64]) -> f64 {
    let mut score = 0.0_f64;
    for row in likelihood_rows {
        let mut mix = 0.0_f64;
        for (&weight, &lik) in weights.iter().zip(row) {
            mix += weight * lik;
        }
        score += mix.max(1e-300).ln();
    }
    score
}

fn exact_frank_wolfe_step(likelihood_rows: &[Vec<f64>], denom: &[f64], best_idx: usize) -> f64 {
    let deriv = |step: f64| -> f64 {
        let mut sum = 0.0_f64;
        for (row, &mix) in likelihood_rows.iter().zip(denom) {
            let delta = row[best_idx] - mix;
            let point = mix.mul_add(1.0 - step, row[best_idx] * step).max(1e-300);
            sum += delta / point;
        }
        sum
    };

    if deriv(1.0) >= 0.0 {
        return 1.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..60 {
        let mid = f64::midpoint(lo, hi);
        if deriv(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

fn normalize_simplex(weights: &mut [f64]) {
    let mut total = 0.0_f64;
    for weight in weights.iter_mut() {
        if !weight.is_finite() || *weight < 0.0 {
            *weight = 0.0;
        }
        total += *weight;
    }
    if total > 0.0 && total.is_finite() {
        for weight in weights {
            *weight /= total;
        }
    } else if !weights.is_empty() {
        let uniform = 1.0 / usize_to_f64(weights.len());
        weights.fill(uniform);
    }
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(val: usize) -> f64 {
    val as f64
}

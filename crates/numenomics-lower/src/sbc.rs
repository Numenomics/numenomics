//! Built-in zero-boilerplate Simulation-Based Calibration (`SbcRunner`).
//!
//! Combines:
//! - **Talts et al. (2018)** rank-based SBC with randomized tie-breaking;
//! - **Säilynoja et al. (2022) / Modrák et al. (2023)** exact binomial simultaneous
//!   ECDF uniformity test (`log_gamma`) and mandatory derived joint `log_lik` test
//!   quantity;
//! - **Primed-Prior SBC (Scholz, Fazio, Aguilar — arXiv:2408.06504)** optional
//!   parameter rejection bounds during forward prior-predictive simulation.

use crate::cascade::{SampleConfig, sample_posterior};
use crate::effects::{Condition, PointwiseLogLik, PriorPredictive, PriorPredictiveSample};
use numenomics_cert::verify_certificate;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{
    Atom, DimId, DimKind, Draw, Dtype, ExprId, ExprKind, FactorKind, FactorRole, Model, Size,
    Support, VarDecl, VarKind,
};
use numenomics_passes::{BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;
use std::fmt::{self, Write as _};
use std::time::Instant;

/// Maximum rejection-sampling attempts per simulation when `primed_bounds` is non-empty.
const MAX_PRIMED_ATTEMPTS: usize = 4_096;

/// Golden-ratio mixer used to derive independent deterministic per-simulation seeds.
const SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Name of the Modrák et al. (2023) derived joint log-likelihood test quantity.
pub const JOINT_LOG_LIK_NAME: &str = "joint_log_lik";

/// Version of the calibration procedure and of [`SbcReport`], keyed into persistent caches.
///
/// Bump it whenever a change to the simulation loop, tie-breaking, tracked quantities, or
/// statistics alters the report for a fixed model, data, and configuration.
pub const SBC_ABI_VERSION: u32 = 1;

/// Configuration for [`run_sbc`].
#[derive(Debug, Clone)]
pub struct SbcConfig {
    /// Number of SBC simulation replications (default `40`).
    pub n_sims: usize,
    /// Per-simulation Cascade NUTS sampling configuration.
    pub sample: SampleConfig,
    /// Fixed pass-stack optimization level in `0..=6` (default `6`).
    pub optimize_level: u8,
    /// Optional **Primed-Prior SBC (`2408.06504`)** rejection bounds keyed by
    /// parameter name (or indexed coordinate `name[k]`).
    pub primed_bounds: BTreeMap<String, (f64, f64)>,
    /// When `true` (default), tracks the derived joint observed log-likelihood
    /// `log p(y* | theta)` recommended by Modrák et al. (2023).
    pub include_joint_log_lik: bool,
    /// Maximum number of scalar model parameters tracked (hyperparameters first,
    /// then leading plate coordinates; `joint_log_lik` is tracked separately).
    pub max_tracked_params: usize,
    /// Calibration pass threshold for `log_gamma` (`passed = log_gamma >= threshold`).
    pub log_gamma_threshold: f64,
}

impl Default for SbcConfig {
    fn default() -> Self {
        Self {
            n_sims: 40,
            sample: SampleConfig::default(),
            optimize_level: 6,
            primed_bounds: BTreeMap::new(),
            include_joint_log_lik: true,
            max_tracked_params: 12,
            log_gamma_threshold: -6.0,
        }
    }
}

/// Calibration statistics for a single tracked scalar quantity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SbcQuantityResult {
    /// Quantity name (e.g. `mu`, `tau`, `alpha[0]`, or `joint_log_lik`).
    pub name: String,
    /// Number of completed simulation ranks evaluated.
    pub n_sims: usize,
    /// Maximum possible rank (`n_total_draws`, giving `max_rank + 1` bins `0..=max_rank`).
    pub max_rank: usize,
    /// Randomized tie-broken ranks in `0..=max_rank`.
    pub ranks: Vec<usize>,
    /// Säilynoja et al. (2022) / Modrák et al. (2023) log simultaneous ECDF statistic `ln(gamma)`.
    pub log_gamma: f64,
    /// Empirical 50% central credible-interval coverage from rank fractions.
    pub coverage_50: f64,
    /// Empirical 90% central credible-interval coverage from rank fractions.
    pub coverage_90: f64,
    /// Mean posterior z-score `E[(mean(theta | y*) - theta*) / sd(theta | y*)]`.
    pub mean_z_score: f64,
    /// Posterior contraction `1 - E[Var(theta | y*)] / Var(theta*)`.
    pub contraction: f64,
    /// `true` iff `log_gamma.is_finite() && log_gamma >= log_gamma_threshold`.
    pub passed: bool,
}

/// Calibration mode recorded on [`SbcReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SbcMode {
    /// Standard prior-predictive SBC (Talts et al. 2018; Modrák et al. 2023).
    #[default]
    Prior,
    /// Data-conditioned Posterior SBC (Säilynoja, Bürkner, Vehtari 2025).
    Posterior,
}

impl fmt::Display for SbcMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Prior => "prior",
            Self::Posterior => "posterior",
        })
    }
}

/// Configuration for [`run_posterior_sbc`] (Säilynoja, Bürkner, Vehtari 2025).
#[derive(Debug, Clone)]
pub struct PosteriorSbcConfig {
    /// Number of posterior SBC simulation replications (default `24`).
    pub n_sims: usize,
    /// Sampling configuration for the baseline posterior `p(theta | y_obs)`.
    pub baseline_sample: SampleConfig,
    /// Sampling configuration for each refit posterior `p(theta | y_obs, y_rep)`.
    pub refit_sample: SampleConfig,
    /// Fixed pass-stack optimization level in `0..=6` (default `6`).
    pub optimize_level: u8,
    /// When `true` (default), tracks the derived joint replicated log-likelihood
    /// `log p(y_rep | theta)` evaluated on `y_rep`.
    pub include_joint_log_lik: bool,
    /// Maximum number of scalar model parameters tracked (hyperparameters first,
    /// then leading plate coordinates; `joint_log_lik` is tracked separately).
    pub max_tracked_params: usize,
    /// Calibration pass threshold for `log_gamma` (`passed = log_gamma >= threshold`).
    pub log_gamma_threshold: f64,
}

impl Default for PosteriorSbcConfig {
    fn default() -> Self {
        Self {
            n_sims: 24,
            baseline_sample: SampleConfig::default(),
            refit_sample: SampleConfig::default(),
            optimize_level: 6,
            include_joint_log_lik: true,
            max_tracked_params: 12,
            log_gamma_threshold: -6.0,
        }
    }
}

/// Complete report returned by [`run_sbc`] or [`run_posterior_sbc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SbcReport {
    /// Calibration mode (`prior` or `posterior`).
    #[serde(default)]
    pub mode: SbcMode,
    /// Model name.
    pub model_name: String,
    /// Canonical SHA-256 hex digest of the compiled `Model` IR.
    pub model_hash: String,
    /// Dimension of the original full constrained model space.
    pub orig_dim: usize,
    /// Dimension of the reduced unconstrained sampling space.
    pub reduced_dim: usize,
    /// Number of rewrite certificates verified via `numenomics-cert`.
    pub certificates_verified: usize,
    /// Number of simulation replications requested.
    pub n_sims: usize,
    /// Number of simulation replications that failed during `bind`/`sample`/`log_lik`.
    pub n_failed_sims: usize,
    /// Total divergent NUTS transitions across all completed simulations.
    pub total_divergences: usize,
    /// Acceptance rate under `primed_bounds` (`1.0` when no bounds are supplied).
    pub primed_acceptance_rate: f64,
    /// Total wall-clock elapsed time in milliseconds.
    pub elapsed_ms: u64,
    /// Minimum `log_gamma` across all tracked quantities.
    pub min_log_gamma: f64,
    /// `true` iff zero simulations failed and every tracked quantity passed calibration.
    pub passed: bool,
    /// Per-quantity SBC calibration results.
    pub quantities: Vec<SbcQuantityResult>,
}

impl SbcReport {
    /// Formats a crisp aligned text table summarizing SBC calibration results.
    #[must_use]
    pub fn to_text(&self) -> String {
        let status = if self.passed { "PASS" } else { "FAIL" };
        let short_hash = self.model_hash.get(..12).unwrap_or(&self.model_hash);
        let mut out = String::new();
        let _ = writeln!(
            out,
            "SBC Report ({}): {} ({short_hash}) [{status}]",
            self.mode, self.model_name
        );
        let _ = writeln!(
            out,
            "  Dims: {} -> {}  |  Certs: {}  |  Sims: {} (failed {})  |  Div: {}  |  Primed acc: {:.3}  |  Time: {} ms",
            self.orig_dim,
            self.reduced_dim,
            self.certificates_verified,
            self.n_sims,
            self.n_failed_sims,
            self.total_divergences,
            self.primed_acceptance_rate,
            self.elapsed_ms
        );
        let _ = writeln!(out, "  min_log_gamma: {:.3}", self.min_log_gamma);
        out.push('\n');
        let _ = writeln!(
            out,
            "{:<20} | {:>10} | {:>6} | {:>6} | {:>11} | {:>6}",
            "Quantity", "log_gamma", "Cov50", "Cov90", "Contraction", "Status"
        );
        let _ = writeln!(
            out,
            "{:-<20}-+-{:-<10}-+-{:-<6}-+-{:-<6}-+-{:-<11}-+-{:-<6}",
            "", "", "", "", "", ""
        );
        for q in &self.quantities {
            let q_status = if q.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "{:<20} | {:>10.3} | {:>6.3} | {:>6.3} | {:>11.3} | {:>6}",
                q.name, q.log_gamma, q.coverage_50, q.coverage_90, q.contraction, q_status
            );
        }
        out
    }
}

/// Evaluates Talts/Säilynoja/Modrák SBC uniformity metrics for a vector of ranks
/// in `0..=max_rank`.
///
/// Computes the exact binomial simultaneous ECDF uniformity score in log space:
/// `log_gamma = min_{i=1..=max_rank} min(0, ln(2) + min(ln P(C_i <= c_i), ln P(C_i >= c_i)))`
/// where `c_i = #{j : ranks[j] < i}` and `C_i ~ Binomial(N, i / (max_rank + 1))`.
#[must_use]
pub fn evaluate_sbc_ranks(
    name: &str,
    ranks: &[usize],
    max_rank: usize,
    threshold: f64,
) -> SbcQuantityResult {
    let n_sims = ranks.len();
    if n_sims == 0 || max_rank == 0 {
        return SbcQuantityResult {
            name: name.to_owned(),
            n_sims,
            max_rank,
            ranks: ranks.to_vec(),
            log_gamma: f64::NAN,
            coverage_50: f64::NAN,
            coverage_90: f64::NAN,
            mean_z_score: 0.0,
            contraction: 0.0,
            passed: false,
        };
    }

    let mut counts = vec![0usize; max_rank + 1];
    let mut cov50_hits = 0usize;
    let mut cov90_hits = 0usize;
    #[allow(clippy::cast_precision_loss)]
    let denom = (max_rank + 1) as f64;

    for &r in ranks {
        let clamped = r.min(max_rank);
        counts[clamped] += 1;
        #[allow(clippy::cast_precision_loss)]
        let u = (clamped as f64 + 0.5) / denom;
        if (0.25..=0.75).contains(&u) {
            cov50_hits += 1;
        }
        if (0.05..=0.95).contains(&u) {
            cov90_hits += 1;
        }
    }

    // Precompute exact ln(k!) for k = 0..=n_sims so binomial tail probabilities never
    // lose precision or underflow even in extreme miscalibration regimes.
    let mut log_fact = Vec::with_capacity(n_sims + 1);
    log_fact.push(0.0_f64);
    for k in 1..=n_sims {
        #[allow(clippy::cast_precision_loss)]
        let next = log_fact[k - 1] + (k as f64).ln();
        log_fact.push(next);
    }

    let mut cum_below = 0usize;
    let mut min_log_p = 0.0_f64;
    for bin in 1..=max_rank {
        cum_below += counts[bin - 1];
        #[allow(clippy::cast_precision_loss)]
        let z = (bin as f64) / denom;
        let ln_lower = log_binom_cdf(cum_below, n_sims, z, &log_fact);
        let ln_upper = log_binom_cdf(n_sims - cum_below, n_sims, 1.0 - z, &log_fact);
        let ln_p = (LN_2 + ln_lower.min(ln_upper)).min(0.0);
        if ln_p < min_log_p {
            min_log_p = ln_p;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let n_f = n_sims as f64;
    #[allow(clippy::cast_precision_loss)]
    let coverage_50 = cov50_hits as f64 / n_f;
    #[allow(clippy::cast_precision_loss)]
    let coverage_90 = cov90_hits as f64 / n_f;
    let passed = min_log_p.is_finite() && min_log_p >= threshold;

    SbcQuantityResult {
        name: name.to_owned(),
        n_sims,
        max_rank,
        ranks: ranks.to_vec(),
        log_gamma: min_log_p,
        coverage_50,
        coverage_90,
        mean_z_score: 0.0,
        contraction: 0.0,
        passed,
    }
}

/// Runs end-to-end Simulation-Based Calibration on `model` using `template_data`
/// for concrete dimension sizes and fixed covariates/indices.
///
/// # Errors
/// Returns an error string if configuration is invalid, compilation or certificate
/// verification fails, primed rejection sampling exhausts its attempt limit, or
/// all simulation replications fail.
#[allow(clippy::too_many_lines)]
pub fn run_sbc(
    model: &Model,
    template_data: &BoundData,
    cfg: &SbcConfig,
) -> Result<SbcReport, String> {
    validate_config(cfg)?;
    let started = Instant::now();

    let plan = compile_plan(
        model,
        CompileOptions {
            optimize: cfg.optimize_level,
            certified: true,
        },
    )
    .map_err(|e| format!("SBC compile_plan failed: {e}"))?;
    let certificates_verified = verify_plan_certificates(&plan)?;
    let orig_dim = count_state_coords(
        &plan.pre_density.state_vars,
        &plan.model,
        &template_data.dim_sizes,
    );
    let reduced_dim_planned = count_state_coords(
        &plan.post_constrained.state_vars,
        &plan.model,
        &template_data.dim_sizes,
    );

    let template_ref = bound_to_ref_data(template_data);
    let tracked_specs =
        select_tracked_params(model, &template_data.dim_sizes, cfg.max_tracked_params);
    let n_tracked = tracked_specs.len() + usize::from(cfg.include_joint_log_lik);

    let mut trackers: Vec<QuantityAccumulator> = tracked_specs
        .iter()
        .map(|s| QuantityAccumulator::new(s.label.clone()))
        .collect();
    if cfg.include_joint_log_lik {
        trackers.push(QuantityAccumulator::new(JOINT_LOG_LIK_NAME.to_owned()));
    }
    let mut draw_buf = Vec::with_capacity(cfg.sample.n_chains * cfg.sample.n_draws);

    let mut total_attempts = 0usize;
    let mut total_accepted = 0usize;
    let mut n_failed_sims = 0usize;
    let mut total_divergences = 0usize;
    let mut reduced_dim = reduced_dim_planned;
    let mut max_rank = cfg.sample.n_chains * cfg.sample.n_draws;
    let mut last_error: Option<String> = None;

    for sim_idx in 0..cfg.n_sims {
        let sim_seed = cfg
            .sample
            .seed
            .wrapping_add(u64::try_from(sim_idx).unwrap_or(0).wrapping_mul(SEED_MIX));
        let (pp, attempts) =
            sample_primed_prior(model, &template_ref, sim_seed, &cfg.primed_bounds)?;
        total_attempts += attempts;
        total_accepted += 1;

        let (sim_bound, sim_ref) = build_sim_data(model, template_data, &template_ref, &pp.y_sim);

        let true_ll = if cfg.include_joint_log_lik {
            match PointwiseLogLik.eval(model, &sim_ref, &pp.params) {
                Ok(res) => Some(res.total),
                Err(msg) => {
                    n_failed_sims += 1;
                    last_error = Some(format!("sim {sim_idx} true log_lik failed: {msg}"));
                    continue;
                }
            }
        } else {
            None
        };

        let posterior = match ReducedPosterior::bind(plan.clone(), &sim_bound) {
            Ok(p) => p,
            Err(msg) => {
                n_failed_sims += 1;
                last_error = Some(format!("sim {sim_idx} bind failed: {msg}"));
                continue;
            }
        };

        let sim_sample_cfg = SampleConfig {
            n_chains: cfg.sample.n_chains,
            n_warmup: cfg.sample.n_warmup,
            n_draws: cfg.sample.n_draws,
            seed: sim_seed ^ 0x517C_C1B7_2722_0A95,
        };
        let out = match sample_posterior(&posterior, &sim_sample_cfg, &model.name) {
            Ok(o) => o,
            Err(msg) => {
                n_failed_sims += 1;
                last_error = Some(format!("sim {sim_idx} sampling failed: {msg}"));
                continue;
            }
        };
        reduced_dim = out.reduced_dim;
        max_rank = out.reconstructed_draws.len();
        total_divergences += out.divergences;

        let mut tie_rng = Substream::new(
            sim_seed ^ 0xA24B_AED4_963E_E407,
            PhaseDomain::Production,
            0,
            0,
        );

        // Compute ranks and moments for tracked scalar parameters.
        let ll_draws_opt: Option<Vec<f64>> = if cfg.include_joint_log_lik {
            let mut lls = Vec::with_capacity(out.reconstructed_draws.len());
            let mut failed_ll = false;
            for draw in &out.reconstructed_draws {
                let d_params = draw_to_param_env(model, draw, &pp.params);
                match PointwiseLogLik.eval(model, &sim_ref, &d_params) {
                    Ok(res) => lls.push(res.total),
                    Err(msg) => {
                        n_failed_sims += 1;
                        last_error = Some(format!("sim {sim_idx} draw log_lik failed: {msg}"));
                        failed_ll = true;
                        break;
                    }
                }
            }
            if failed_ll {
                continue;
            }
            Some(lls)
        } else {
            None
        };

        for (idx, spec) in tracked_specs.iter().enumerate() {
            let Some(true_val) = lookup_param_value(&pp.params, &spec.var_name, spec.elem_index)
            else {
                continue;
            };
            draw_buf.clear();
            for draw in &out.reconstructed_draws {
                if let Some(v) = draw
                    .values
                    .get(&spec.var_name)
                    .and_then(|vec| vec.get(spec.elem_index))
                    .copied()
                {
                    draw_buf.push(v);
                }
            }
            if draw_buf.len() == max_rank {
                let rank = randomized_rank(&draw_buf, true_val, &mut tie_rng);
                trackers[idx].record(rank, true_val, &draw_buf);
            }
        }

        if let (Some(true_ll_val), Some(ll_draws)) = (true_ll, ll_draws_opt)
            && n_tracked > 0
            && ll_draws.len() == max_rank
        {
            let rank = randomized_rank(&ll_draws, true_ll_val, &mut tie_rng);
            trackers[n_tracked - 1].record(rank, true_ll_val, &ll_draws);
        }
    }

    if n_failed_sims == cfg.n_sims {
        let detail = last_error.unwrap_or_else(|| "unknown error".to_owned());
        return Err(format!(
            "all {} SBC simulations failed: {detail}",
            cfg.n_sims
        ));
    }

    #[allow(clippy::cast_precision_loss)]
    let primed_acceptance_rate = if cfg.primed_bounds.is_empty() || total_attempts == 0 {
        1.0
    } else {
        total_accepted as f64 / total_attempts as f64
    };
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(finalize_sbc_report(
        SbcMode::Prior,
        model,
        &plan,
        orig_dim,
        reduced_dim,
        certificates_verified,
        cfg.n_sims,
        n_failed_sims,
        total_divergences,
        primed_acceptance_rate,
        elapsed_ms,
        trackers,
        max_rank,
        cfg.log_gamma_threshold,
    ))
}

/// Runs data-conditioned Posterior SBC (Säilynoja, Bürkner, Vehtari 2025) on
/// `model` conditioned on `observed_data`.
///
/// Draws baseline reference parameters `theta* ~ p(theta | y_obs)`, simulates
/// replicated datasets `y_rep ~ p(y | theta*)`, refits on the exact augmented
/// dataset `(y_obs, y_rep)` via [`ReducedPosterior::bind`], and tests uniformity
/// of the randomized tie-broken ranks of `theta*` (and optionally replicated
/// `joint_log_lik`) among the refit posterior draws.
///
/// Currently supports exchangeable `Set`-dim (or non-`Seq` `Nested`) observation
/// plates whose dynamic size can be doubled cleanly.
///
/// # Errors
/// Returns an error string if configuration is invalid, compilation or certificate
/// verification fails, the model has no supported exchangeable observation plate,
/// baseline sampling fails or yields zero draws, or all replication refits fail.
pub fn run_posterior_sbc(
    model: &Model,
    observed_data: &BoundData,
    config: &PosteriorSbcConfig,
) -> Result<SbcReport, String> {
    validate_posterior_config(config)?;
    let started = Instant::now();

    let obs_plate = identify_obs_plate(model, observed_data)?;
    let plan = compile_plan(
        model,
        CompileOptions {
            optimize: config.optimize_level,
            certified: true,
        },
    )
    .map_err(|e| format!("Posterior SBC compile_plan failed: {e}"))?;
    let certificates_verified = verify_plan_certificates(&plan)?;
    let orig_dim = count_state_coords(
        &plan.pre_density.state_vars,
        &plan.model,
        &observed_data.dim_sizes,
    );
    let reduced_dim_planned = count_state_coords(
        &plan.post_constrained.state_vars,
        &plan.model,
        &observed_data.dim_sizes,
    );

    let baseline_out = sample_baseline_posterior(model, &plan, observed_data, config)?;
    let n_base = baseline_out.reconstructed_draws.len();
    if n_base == 0 {
        return Err("Posterior SBC baseline sampling produced zero draws".to_owned());
    }
    let selected_indices = select_thinned_indices(n_base, config.n_sims);

    let cond_model = build_conditioned_likelihood_model(model)?;
    let observed_ref = bound_to_ref_data(observed_data);
    let empty_params = ParamEnv::new();
    let tracked_specs =
        select_tracked_params(model, &observed_data.dim_sizes, config.max_tracked_params);

    let mut trackers: Vec<QuantityAccumulator> = tracked_specs
        .iter()
        .map(|s| QuantityAccumulator::new(s.label.clone()))
        .collect();
    if config.include_joint_log_lik {
        trackers.push(QuantityAccumulator::new(JOINT_LOG_LIK_NAME.to_owned()));
    }

    let refit_draws = config.refit_sample.n_chains * config.refit_sample.n_draws;
    let mut state = PosteriorLoopState {
        n_failed_sims: 0,
        total_divergences: baseline_out.divergences,
        reduced_dim: baseline_out.reduced_dim.max(reduced_dim_planned),
        max_rank: refit_draws,
        last_error: None,
        draw_buf: Vec::with_capacity(refit_draws),
    };

    let ctx = PosteriorSimCtx {
        model,
        cond_model: &cond_model,
        plan: &plan,
        observed_data,
        observed_ref: &observed_ref,
        obs_plate: &obs_plate,
        empty_params: &empty_params,
        tracked_specs: &tracked_specs,
        config,
    };

    for (sim_idx, &base_idx) in selected_indices.iter().enumerate() {
        let theta_draw = &baseline_out.reconstructed_draws[base_idx];
        run_single_posterior_sim(&ctx, sim_idx, theta_draw, &mut trackers, &mut state);
    }

    if state.n_failed_sims == config.n_sims {
        let detail = state
            .last_error
            .unwrap_or_else(|| "unknown error".to_owned());
        return Err(format!(
            "all {} Posterior SBC simulations failed: {detail}",
            config.n_sims
        ));
    }

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(finalize_sbc_report(
        SbcMode::Posterior,
        model,
        &plan,
        orig_dim,
        state.reduced_dim,
        certificates_verified,
        config.n_sims,
        state.n_failed_sims,
        state.total_divergences,
        1.0,
        elapsed_ms,
        trackers,
        state.max_rank,
        config.log_gamma_threshold,
    ))
}

fn sample_baseline_posterior(
    model: &Model,
    plan: &CompiledPlan,
    observed_data: &BoundData,
    config: &PosteriorSbcConfig,
) -> Result<crate::cascade::SampleOutput, String> {
    let baseline_post = ReducedPosterior::bind(plan.clone(), observed_data)
        .map_err(|e| format!("Posterior SBC baseline bind failed: {e}"))?;
    sample_posterior(&baseline_post, &config.baseline_sample, &model.name)
        .map_err(|e| format!("Posterior SBC baseline sampling failed: {e}"))
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TrackedParamSpec {
    label: String,
    var_name: String,
    elem_index: usize,
}

#[derive(Debug, Clone)]
struct QuantityAccumulator {
    name: String,
    ranks: Vec<usize>,
    true_vals: Vec<f64>,
    post_vars: Vec<f64>,
    z_scores: Vec<f64>,
}

impl QuantityAccumulator {
    const fn new(name: String) -> Self {
        Self {
            name,
            ranks: Vec::new(),
            true_vals: Vec::new(),
            post_vars: Vec::new(),
            z_scores: Vec::new(),
        }
    }

    fn record(&mut self, rank: usize, true_val: f64, draws: &[f64]) {
        self.ranks.push(rank);
        self.true_vals.push(true_val);
        let n = draws.len();
        #[allow(clippy::cast_precision_loss)]
        let n_f = n as f64;
        let mean = draws.iter().sum::<f64>() / n_f;
        let var = if n > 1 {
            draws.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n_f - 1.0)
        } else {
            0.0
        };
        self.post_vars.push(var);
        let sd = var.sqrt();
        if sd > 0.0 && sd.is_finite() {
            self.z_scores.push((mean - true_val) / sd);
        }
    }

    fn mean_z_score(&self) -> f64 {
        if self.z_scores.is_empty() {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let denom = self.z_scores.len() as f64;
        self.z_scores.iter().sum::<f64>() / denom
    }

    fn contraction(&self) -> f64 {
        let n = self.true_vals.len();
        if n < 2 || self.post_vars.is_empty() {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let n_f = n as f64;
        let mean_true = self.true_vals.iter().sum::<f64>() / n_f;
        let prior_var = self
            .true_vals
            .iter()
            .map(|&x| (x - mean_true) * (x - mean_true))
            .sum::<f64>()
            / (n_f - 1.0);
        if prior_var <= 1e-30 || !prior_var.is_finite() {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean_post_var = self.post_vars.iter().sum::<f64>() / (self.post_vars.len() as f64);
        1.0 - mean_post_var / prior_var
    }
}

fn validate_config(cfg: &SbcConfig) -> Result<(), String> {
    if cfg.n_sims == 0 {
        return Err("SbcConfig requires n_sims >= 1".to_owned());
    }
    if cfg.sample.n_chains == 0 || cfg.sample.n_draws == 0 {
        return Err("SbcConfig requires sample.n_chains >= 1 and sample.n_draws >= 1".to_owned());
    }
    if cfg.optimize_level > 6 {
        return Err(format!(
            "SbcConfig optimize_level must be in 0..=6, got {}",
            cfg.optimize_level
        ));
    }
    for (name, &(lo, hi)) in &cfg.primed_bounds {
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            return Err(format!(
                "invalid primed_bounds for `{name}`: ({lo}, {hi}) must be finite with lo <= hi"
            ));
        }
    }
    Ok(())
}

fn verify_plan_certificates(plan: &CompiledPlan) -> Result<usize, String> {
    let mut verified = 0usize;
    let mut current = plan.pre_density.clone();
    for hmm in &plan.hmm_marginals {
        verify_certificate(&current, &hmm.rewrite.post, &hmm.certificate).map_err(|e| {
            format!(
                "Pass 3 HMM certificate verification failed for `{}`: {e}",
                hmm.discrete_name
            )
        })?;
        current = hmm.rewrite.post.clone();
        verified += 1;
    }
    for elim in &plan.eliminations {
        verify_certificate(&current, &elim.rewrite.post, &elim.certificate).map_err(|e| {
            format!(
                "Pass 4 certificate verification failed for `{}`: {e}",
                elim.eliminated_name
            )
        })?;
        current = elim.rewrite.post.clone();
        verified += 1;
    }
    for mv in &plan.mv_eliminations {
        verify_certificate(&current, &mv.rewrite.post, &mv.certificate).map_err(|e| {
            format!(
                "Pass 4 mv certificate verification failed for `{}`: {e}",
                mv.eliminated_name
            )
        })?;
        current = mv.rewrite.post.clone();
        verified += 1;
    }
    for nc in &plan.non_centerings {
        verify_certificate(&current, &nc.rewrite.post, &nc.certificate).map_err(|e| {
            format!(
                "Pass 5 certificate verification failed for `{}`: {e}",
                nc.centered_name
            )
        })?;
        current = nc.rewrite.post.clone();
        verified += 1;
    }
    Ok(verified)
}

fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    }
}

struct ObsPlateInfo {
    dims: BTreeSet<DimId>,
    dim_names: Vec<String>,
    target_names: BTreeSet<String>,
}

struct PosteriorSimCtx<'a> {
    model: &'a Model,
    cond_model: &'a Model,
    plan: &'a CompiledPlan,
    observed_data: &'a BoundData,
    observed_ref: &'a DataEnv,
    obs_plate: &'a ObsPlateInfo,
    empty_params: &'a ParamEnv,
    tracked_specs: &'a [TrackedParamSpec],
    config: &'a PosteriorSbcConfig,
}

struct PosteriorLoopState {
    n_failed_sims: usize,
    total_divergences: usize,
    reduced_dim: usize,
    max_rank: usize,
    last_error: Option<String>,
    draw_buf: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn finalize_sbc_report(
    mode: SbcMode,
    model: &Model,
    plan: &CompiledPlan,
    orig_dim: usize,
    reduced_dim: usize,
    certificates_verified: usize,
    n_sims: usize,
    n_failed_sims: usize,
    total_divergences: usize,
    primed_acceptance_rate: f64,
    elapsed_ms: u64,
    trackers: Vec<QuantityAccumulator>,
    max_rank: usize,
    log_gamma_threshold: f64,
) -> SbcReport {
    let mut quantities = Vec::with_capacity(trackers.len());
    let mut min_log_gamma = f64::INFINITY;
    for acc in trackers {
        if acc.ranks.is_empty() {
            continue;
        }
        let mut q = evaluate_sbc_ranks(&acc.name, &acc.ranks, max_rank, log_gamma_threshold);
        q.mean_z_score = acc.mean_z_score();
        q.contraction = acc.contraction();
        if q.log_gamma.is_finite() && q.log_gamma < min_log_gamma {
            min_log_gamma = q.log_gamma;
        }
        quantities.push(q);
    }
    if !min_log_gamma.is_finite() {
        min_log_gamma = f64::NAN;
    }
    let passed =
        n_failed_sims == 0 && !quantities.is_empty() && quantities.iter().all(|q| q.passed);

    SbcReport {
        mode,
        model_name: model.name.clone(),
        model_hash: plan.model_hash.to_hex(),
        orig_dim,
        reduced_dim,
        certificates_verified,
        n_sims,
        n_failed_sims,
        total_divergences,
        primed_acceptance_rate,
        elapsed_ms,
        min_log_gamma,
        passed,
        quantities,
    }
}

fn validate_posterior_config(config: &PosteriorSbcConfig) -> Result<(), String> {
    if config.n_sims == 0 {
        return Err("PosteriorSbcConfig requires n_sims >= 1".to_owned());
    }
    if config.baseline_sample.n_chains == 0 || config.baseline_sample.n_draws == 0 {
        return Err(
            "PosteriorSbcConfig requires baseline_sample.n_chains >= 1 and n_draws >= 1".to_owned(),
        );
    }
    if config.refit_sample.n_chains == 0 || config.refit_sample.n_draws == 0 {
        return Err(
            "PosteriorSbcConfig requires refit_sample.n_chains >= 1 and n_draws >= 1".to_owned(),
        );
    }
    if config.optimize_level > 6 {
        return Err(format!(
            "PosteriorSbcConfig optimize_level must be in 0..=6, got {}",
            config.optimize_level
        ));
    }
    Ok(())
}

fn select_thinned_indices(n_avail: usize, n_needed: usize) -> Vec<usize> {
    if n_avail >= n_needed {
        (0..n_needed)
            .map(|idx| (idx * n_avail) / n_needed)
            .collect()
    } else {
        (0..n_needed).map(|idx| idx % n_avail).collect()
    }
}

fn identify_obs_plate(model: &Model, observed_data: &BoundData) -> Result<ObsPlateInfo, String> {
    let mut obs_dims = BTreeSet::new();
    let mut obs_target_names = BTreeSet::new();

    for factor in &model.factors {
        let FactorKind::Dist {
            value,
            role: FactorRole::Observed,
            ..
        } = &factor.kind
        else {
            continue;
        };
        for &dim_id in &factor.plates {
            obs_dims.insert(dim_id);
        }
        if let Some(vid) = root_var_id(model, *value)
            && let Some(var) = model.var(vid)
        {
            obs_target_names.insert(var.name.clone());
            for &dim_id in &var.ty.dims {
                obs_dims.insert(dim_id);
            }
        }
    }

    if obs_target_names.is_empty() {
        return Err(format!(
            "model `{}` has no observed likelihood factors for Posterior SBC",
            model.name
        ));
    }
    if obs_dims.is_empty() {
        return Err(
            "Posterior SBC currently supports exchangeable Set-dim observation plates; \
             model has scalar observed data with no observation plate"
                .to_owned(),
        );
    }

    let mut obs_dim_names = Vec::with_capacity(obs_dims.len());
    for &dim_id in &obs_dims {
        let dim = model
            .dim(dim_id)
            .ok_or_else(|| format!("unknown observation dimension {dim_id:?}"))?;
        match &dim.kind {
            DimKind::Seq => {
                return Err(format!(
                    "Posterior SBC currently supports exchangeable Set-dim observation plates, \
                     not Seq dimension `{}`",
                    dim.name
                ));
            }
            DimKind::Nested { parent, .. }
                if model
                    .dim(*parent)
                    .is_some_and(|parent_dim| matches!(parent_dim.kind, DimKind::Seq)) =>
            {
                return Err(format!(
                    "Posterior SBC does not support observation dimension `{}` nested under Seq parent",
                    dim.name
                ));
            }
            DimKind::Set | DimKind::Nested { .. } => {}
        }
        let Size::Dynamic(dyn_name) = &dim.size else {
            return Err(format!(
                "Posterior SBC requires dynamic observation dimension, found static `{}`",
                dim.name
            ));
        };
        if !observed_data.dim_sizes.contains_key(dyn_name) {
            return Err(format!(
                "Posterior SBC missing observed dimension size for `{dyn_name}`"
            ));
        }
        obs_dim_names.push(dyn_name.clone());
    }

    Ok(ObsPlateInfo {
        dims: obs_dims,
        dim_names: obs_dim_names,
        target_names: obs_target_names,
    })
}

fn root_var_id(model: &Model, expr: ExprId) -> Option<numenomics_model::VarId> {
    let node = model.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(*vid),
        ExprKind::Gather { source, .. } => root_var_id(model, *source),
        _ => None,
    }
}

fn build_conditioned_likelihood_model(model: &Model) -> Result<Model, String> {
    let mut cond = Condition::new();
    for var in &model.vars {
        if var.kind == VarKind::Param {
            cond.interventions.insert(var.name.clone(), Vec::new());
        }
    }
    cond.apply(model)
}

fn build_cond_data_env(model: &Model, observed_ref: &DataEnv, params: &ParamEnv) -> DataEnv {
    let mut cond_data = observed_ref.clone();
    for (name, vals) in &params.reals {
        cond_data.reals.insert(name.clone(), vals.clone());
    }
    for (name, vals) in &params.discrete {
        let is_int = model
            .var_by_name(name)
            .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_)));
        if is_int {
            let ints: Vec<i64> = vals
                .iter()
                .map(|&idx| i64::try_from(idx).unwrap_or(0))
                .collect();
            cond_data.ints.insert(name.clone(), ints);
        } else {
            #[allow(clippy::cast_precision_loss)]
            let reals: Vec<f64> = vals.iter().map(|&idx| idx as f64).collect();
            cond_data.reals.insert(name.clone(), reals);
        }
    }
    cond_data
}

fn build_augmented_data(
    model: &Model,
    observed_data: &BoundData,
    y_rep: &BTreeMap<String, Vec<f64>>,
    obs_plate: &ObsPlateInfo,
) -> Result<BoundData, String> {
    let mut aug = observed_data.clone();
    for dyn_name in &obs_plate.dim_names {
        let orig_len = observed_data.dim_sizes[dyn_name];
        let doubled = orig_len
            .checked_mul(2)
            .ok_or_else(|| format!("dimension `{dyn_name}` overflow when doubled"))?;
        aug.dim_sizes.insert(dyn_name.clone(), doubled);
    }

    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let obs_axes: Vec<usize> = var
            .ty
            .dims
            .iter()
            .enumerate()
            .filter_map(|(axis, did)| obs_plate.dims.contains(did).then_some(axis))
            .collect();
        if obs_axes.is_empty() {
            continue;
        }
        if obs_axes.len() > 1 {
            return Err(format!(
                "Posterior SBC does not yet support data variable `{}` indexed by multiple observation dimensions",
                var.name
            ));
        }
        let axis = obs_axes[0];
        let shape: Vec<usize> = var
            .ty
            .dims
            .iter()
            .map(|&did| resolve_dim_len(model, did, &observed_data.dim_sizes))
            .collect();
        let is_target = obs_plate.target_names.contains(&var.name);
        let is_int = matches!(var.ty.dtype, Dtype::Int | Dtype::Index(_));

        if is_int {
            let base = observed_data
                .ints
                .get(&var.name)
                .ok_or_else(|| format!("missing observed integer data `{}`", var.name))?;
            let tail: Vec<i64> = if is_target {
                let raw_rep = y_rep
                    .get(&var.name)
                    .ok_or_else(|| format!("missing replicated data `{}`", var.name))?;
                #[allow(clippy::cast_possible_truncation)]
                raw_rep.iter().map(|&v| v.round() as i64).collect()
            } else {
                base.clone()
            };
            let merged = concat_along_axis(base, &tail, &shape, axis)?;
            aug.ints.insert(var.name.clone(), merged);
        } else {
            let base = observed_data
                .reals
                .get(&var.name)
                .ok_or_else(|| format!("missing observed real data `{}`", var.name))?;
            let tail = if is_target {
                y_rep
                    .get(&var.name)
                    .ok_or_else(|| format!("missing replicated data `{}`", var.name))?
                    .as_slice()
            } else {
                base.as_slice()
            };
            let merged = concat_along_axis(base, tail, &shape, axis)?;
            aug.reals.insert(var.name.clone(), merged);
        }
    }

    Ok(aug)
}

fn concat_along_axis<T: Copy>(
    first: &[T],
    second: &[T],
    shape: &[usize],
    axis: usize,
) -> Result<Vec<T>, String> {
    if first.len() != second.len() {
        return Err(format!(
            "cannot concatenate arrays of mismatched lengths {} and {}",
            first.len(),
            second.len()
        ));
    }
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis..].iter().product();
    if outer.saturating_mul(inner) != first.len() {
        return Err(format!(
            "array length {} does not match shape {shape:?}",
            first.len()
        ));
    }
    let mut out = Vec::with_capacity(first.len() * 2);
    if outer <= 1 {
        out.extend_from_slice(first);
        out.extend_from_slice(second);
    } else {
        for block in 0..outer {
            let start = block * inner;
            let end = start + inner;
            out.extend_from_slice(&first[start..end]);
            out.extend_from_slice(&second[start..end]);
        }
    }
    Ok(out)
}

fn run_single_posterior_sim(
    ctx: &PosteriorSimCtx<'_>,
    sim_idx: usize,
    theta_draw: &Draw,
    trackers: &mut [QuantityAccumulator],
    state: &mut PosteriorLoopState,
) {
    let sim_seed = ctx
        .config
        .refit_sample
        .seed
        .wrapping_add(u64::try_from(sim_idx).unwrap_or(0).wrapping_mul(SEED_MIX));
    let theta_params = draw_to_param_env(ctx.model, theta_draw, ctx.empty_params);
    let cond_data = build_cond_data_env(ctx.model, ctx.observed_ref, &theta_params);

    let (rep_ref, aug_bound, out) = match simulate_and_refit(ctx, sim_idx, sim_seed, &cond_data) {
        Ok(tuple) => tuple,
        Err(msg) => {
            state.n_failed_sims += 1;
            state.last_error = Some(msg);
            return;
        }
    };
    let _ = aug_bound;
    state.reduced_dim = out.reduced_dim;
    state.max_rank = out.reconstructed_draws.len();
    state.total_divergences += out.divergences;

    let (true_ll, ll_draws_opt) = if ctx.config.include_joint_log_lik {
        let true_res = match PointwiseLogLik.eval(ctx.model, &rep_ref, &theta_params) {
            Ok(res) => res.total,
            Err(msg) => {
                state.n_failed_sims += 1;
                state.last_error = Some(format!("sim {sim_idx} true log_lik failed: {msg}"));
                return;
            }
        };
        let draw_lls =
            match eval_draws_joint_ll(ctx.model, &rep_ref, &out.reconstructed_draws, &theta_params)
            {
                Ok(lls) => lls,
                Err(msg) => {
                    state.n_failed_sims += 1;
                    state.last_error = Some(format!("sim {sim_idx} refit log_lik failed: {msg}"));
                    return;
                }
            };
        (Some(true_res), Some(draw_lls))
    } else {
        (None, None)
    };

    let mut tie_rng = Substream::new(
        sim_seed ^ 0xA24B_AED4_963E_E407,
        PhaseDomain::Production,
        0,
        0,
    );
    record_ranks_for_sim(
        ctx.tracked_specs,
        &theta_params,
        &out.reconstructed_draws,
        state.max_rank,
        &mut tie_rng,
        &mut state.draw_buf,
        trackers,
    );
    let n_tracked = ctx.tracked_specs.len() + usize::from(ctx.config.include_joint_log_lik);
    if let (Some(true_ll_val), Some(ll_draws)) = (true_ll, ll_draws_opt)
        && n_tracked > 0
        && ll_draws.len() == state.max_rank
    {
        let rank = randomized_rank(&ll_draws, true_ll_val, &mut tie_rng);
        trackers[n_tracked - 1].record(rank, true_ll_val, &ll_draws);
    }
}

fn simulate_and_refit(
    ctx: &PosteriorSimCtx<'_>,
    sim_idx: usize,
    sim_seed: u64,
    cond_data: &DataEnv,
) -> Result<(DataEnv, BoundData, crate::cascade::SampleOutput), String> {
    let pp = PriorPredictive
        .sample(ctx.cond_model, cond_data, sim_seed)
        .map_err(|msg| format!("sim {sim_idx} y_rep simulation failed: {msg}"))?;
    let (_, rep_ref) = build_sim_data(ctx.model, ctx.observed_data, ctx.observed_ref, &pp.y_sim);
    let aug_bound = build_augmented_data(ctx.model, ctx.observed_data, &pp.y_sim, ctx.obs_plate)
        .map_err(|msg| format!("sim {sim_idx} augment failed: {msg}"))?;
    let aug_post = ReducedPosterior::bind(ctx.plan.clone(), &aug_bound)
        .map_err(|msg| format!("sim {sim_idx} augmented bind failed: {msg}"))?;
    let refit_cfg = SampleConfig {
        n_chains: ctx.config.refit_sample.n_chains,
        n_warmup: ctx.config.refit_sample.n_warmup,
        n_draws: ctx.config.refit_sample.n_draws,
        seed: sim_seed ^ 0x517C_C1B7_2722_0A95,
    };
    let out = sample_posterior(&aug_post, &refit_cfg, &ctx.model.name)
        .map_err(|msg| format!("sim {sim_idx} refit sampling failed: {msg}"))?;
    Ok((rep_ref, aug_bound, out))
}

fn eval_draws_joint_ll(
    model: &Model,
    data_ref: &DataEnv,
    draws: &[Draw],
    fallback: &ParamEnv,
) -> Result<Vec<f64>, String> {
    let mut lls = Vec::with_capacity(draws.len());
    for draw in draws {
        let params = draw_to_param_env(model, draw, fallback);
        let res = PointwiseLogLik.eval(model, data_ref, &params)?;
        lls.push(res.total);
    }
    Ok(lls)
}

fn record_ranks_for_sim(
    tracked_specs: &[TrackedParamSpec],
    true_params: &ParamEnv,
    draws: &[Draw],
    max_rank: usize,
    tie_rng: &mut Substream,
    draw_buf: &mut Vec<f64>,
    trackers: &mut [QuantityAccumulator],
) {
    for (idx, spec) in tracked_specs.iter().enumerate() {
        let Some(true_val) = lookup_param_value(true_params, &spec.var_name, spec.elem_index)
        else {
            continue;
        };
        draw_buf.clear();
        for draw in draws {
            if let Some(v) = draw
                .values
                .get(&spec.var_name)
                .and_then(|vec| vec.get(spec.elem_index))
                .copied()
            {
                draw_buf.push(v);
            }
        }
        if draw_buf.len() == max_rank {
            let rank = randomized_rank(draw_buf, true_val, tie_rng);
            trackers[idx].record(rank, true_val, draw_buf);
        }
    }
}

fn select_tracked_params(
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
    max_tracked_params: usize,
) -> Vec<TrackedParamSpec> {
    let mut out = Vec::new();
    // Pass 1: scalar hyperparameters in declaration order.
    for var in &model.vars {
        if out.len() >= max_tracked_params {
            return out;
        }
        if var.kind == VarKind::Param && var.ty.dims.is_empty() {
            out.push(TrackedParamSpec {
                label: var.name.clone(),
                var_name: var.name.clone(),
                elem_index: 0,
            });
        }
    }
    // Pass 2: leading plate/vector coordinates up to max_tracked_params.
    for var in &model.vars {
        if out.len() >= max_tracked_params {
            return out;
        }
        if var.kind != VarKind::Param || var.ty.dims.is_empty() {
            continue;
        }
        let len: usize = var
            .ty
            .dims
            .iter()
            .map(|&did| resolve_dim_len(model, did, dim_sizes))
            .product();
        for elem_index in 0..len {
            if out.len() >= max_tracked_params {
                return out;
            }
            out.push(TrackedParamSpec {
                label: format!("{}[{elem_index}]", var.name),
                var_name: var.name.clone(),
                elem_index,
            });
        }
    }
    out
}

fn sample_primed_prior(
    model: &Model,
    template_ref: &DataEnv,
    base_seed: u64,
    primed_bounds: &BTreeMap<String, (f64, f64)>,
) -> Result<(PriorPredictiveSample, usize), String> {
    let max_attempts = if primed_bounds.is_empty() {
        1
    } else {
        MAX_PRIMED_ATTEMPTS
    };
    for attempt in 0..max_attempts {
        let seed = base_seed.wrapping_add(
            u64::try_from(attempt)
                .unwrap_or(0)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9),
        );
        let pp = PriorPredictive.sample(model, template_ref, seed)?;
        if params_within_bounds(&pp.params, primed_bounds) {
            return Ok((pp, attempt + 1));
        }
    }
    Err(format!(
        "primed_bounds rejected all {max_attempts} prior predictive attempts"
    ))
}

fn params_within_bounds(params: &ParamEnv, bounds: &BTreeMap<String, (f64, f64)>) -> bool {
    for (key, &(lo, hi)) in bounds {
        if let Some(vals) = params.reals.get(key) {
            if vals.iter().any(|&v| !v.is_finite() || v < lo || v > hi) {
                return false;
            }
            continue;
        }
        if let Some((base, idx)) = parse_indexed_key(key)
            && let Some(val) = params.reals.get(base).and_then(|v| v.get(idx)).copied()
        {
            if !val.is_finite() || val < lo || val > hi {
                return false;
            }
            continue;
        }
        return false;
    }
    true
}

fn parse_indexed_key(key: &str) -> Option<(&str, usize)> {
    let open = key.rfind('[')?;
    let rest = key.strip_suffix(']')?;
    let idx = rest.get(open + 1..)?.parse::<usize>().ok()?;
    Some((&key[..open], idx))
}

fn build_sim_data(
    model: &Model,
    template_bound: &BoundData,
    template_ref: &DataEnv,
    y_sim: &BTreeMap<String, Vec<f64>>,
) -> (BoundData, DataEnv) {
    let mut sim_bound = template_bound.clone();
    let mut sim_ref = template_ref.clone();
    for (name, vals) in y_sim {
        let is_int = model
            .var_by_name(name)
            .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_)));
        if is_int {
            #[allow(clippy::cast_possible_truncation)]
            let ints: Vec<i64> = vals.iter().map(|&v| v.round() as i64).collect();
            sim_bound.reals.remove(name);
            sim_ref.reals.remove(name);
            sim_bound.ints.insert(name.clone(), ints.clone());
            sim_ref.ints.insert(name.clone(), ints);
        } else {
            sim_bound.ints.remove(name);
            sim_ref.ints.remove(name);
            sim_bound.reals.insert(name.clone(), vals.clone());
            sim_ref.reals.insert(name.clone(), vals.clone());
        }
    }
    (sim_bound, sim_ref)
}

fn draw_to_param_env(model: &Model, draw: &Draw, fallback: &ParamEnv) -> ParamEnv {
    let mut reals = draw.values.clone();
    let mut discrete = fallback.discrete.clone();
    for var in &model.vars {
        if var.kind == VarKind::Param
            && matches!(var.ty.support, Support::Finite(_))
            && let Some(vals) = reals.remove(&var.name)
        {
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let indices: Vec<usize> = vals.into_iter().map(|v| v.round() as usize).collect();
            discrete.insert(var.name.clone(), indices);
        }
    }
    ParamEnv { reals, discrete }
}

fn lookup_param_value(params: &ParamEnv, var_name: &str, elem_index: usize) -> Option<f64> {
    if let Some(v) = params
        .reals
        .get(var_name)
        .and_then(|vals| vals.get(elem_index))
    {
        return Some(*v);
    }
    #[allow(clippy::cast_precision_loss)]
    params
        .discrete
        .get(var_name)
        .and_then(|vals| vals.get(elem_index))
        .map(|&d| d as f64)
}

fn randomized_rank(draws: &[f64], true_val: f64, rng: &mut Substream) -> usize {
    let mut less = 0usize;
    let mut ties = 0usize;
    for &d in draws {
        match d.total_cmp(&true_val) {
            Ordering::Less => less += 1,
            Ordering::Equal => ties += 1,
            Ordering::Greater => {}
        }
    }
    if ties == 0 {
        less
    } else {
        #[allow(clippy::cast_precision_loss)]
        let span = (ties + 1) as f64;
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let offset = (rng.uniform_f64_half_open() * span).floor() as usize;
        less + offset.min(ties)
    }
}

fn log_binom_cdf(k: usize, n: usize, prob: f64, log_fact: &[f64]) -> f64 {
    if k >= n || prob <= 0.0 {
        return 0.0;
    }
    if prob >= 1.0 {
        return f64::NEG_INFINITY;
    }
    let ln_p = prob.ln();
    let ln_q = (1.0 - prob).ln();
    let log_n_fact = log_fact[n];
    let mut acc = f64::NEG_INFINITY;
    for j in 0..=k {
        #[allow(clippy::cast_precision_loss)]
        let j_f = j as f64;
        #[allow(clippy::cast_precision_loss)]
        let nj_f = (n - j) as f64;
        let term = log_n_fact - log_fact[j] - log_fact[n - j] + j_f * ln_p + nj_f * ln_q;
        acc = numenomics_core::special::log_add_exp(acc, term);
    }
    acc.min(0.0)
}

fn count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod *= resolve_dim_len(model, did, dim_sizes);
        }
        total += prod;
    }
    total
}

fn resolve_dim_len(model: &Model, dim_id: DimId, dim_sizes: &BTreeMap<String, usize>) -> usize {
    let Some(d) = model.dim(dim_id) else {
        return 1;
    };
    match &d.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => dim_sizes.get(name).copied().unwrap_or(1),
    }
}

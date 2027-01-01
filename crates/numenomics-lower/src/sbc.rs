//! Built-in zero-boilerplate Simulation-Based Calibration (`SbcRunner`).
//!
//! Combines:
//! - **Talts et al. (2018)** rank-based SBC with randomized tie-breaking;
//! - **Säilynoja et al. (2022) / Modrák et al. (2023)** exact binomial simultaneous
//!   ECDF uniformity test (`log_gamma`) and mandatory derived joint `log_lik` test
//!   quantity;
//! - **Primed-Prior SBC (Scholz, Fazio, Aguilar — arXiv:2408.06504)** optional
//!   parameter rejection bounds during forward prior-predictive simulation;
//! - **Binary-prediction Bayes-factor SBC (Modrák, Stroppel & Bürkner — arXiv:2508.11814)**
//!   for validating marginal likelihood (`log Z`) and Bayes-factor estimators via
//!   posterior model probability calibration.

use crate::cascade::{SampleConfig, sample_posterior};
use crate::effects::{
    Condition, ContinuationPrefix, PointwiseLogLik, PriorPredictive, any_reachable,
    draw_to_param_env, is_ref_to, outcome_to_string, root_var_id, shape_len,
};
use crate::replicate::{ReplicatedModel, SeqContinuedDim};
use crate::target::check_prior;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{erfc, gamma_q, sigmoid, softplus};
use numenomics_model::{
    Atom, DimId, DimKind, Draw, Dtype, ExprId, ExprKind, FactorKind, FactorRole, Literal, MapOp,
    Model, Outcome, PotentialRole, Size, Support, VarDecl, VarKind,
};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, ReducedPosterior, ReducedScratch,
    compile_plan_for_data,
};
use numenomics_ref::tensor::{compute_strides, unflatten};
use numenomics_ref::{DataEnv, EvalContext, ParamEnv};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, LN_2};
use std::fmt::{self, Write as _};
use std::time::Instant;

/// Name of the Modrák et al. (2023) derived joint log-likelihood test quantity.
pub const JOINT_LOG_LIK_NAME: &str = "joint_log_lik";

/// Version of the calibration procedure and of [`SbcReport`], keyed into persistent caches.
///
/// Bump it whenever a change to the simulation loop, tie-breaking, tracked quantities, or
/// statistics alters the report for a fixed model, data, and configuration.
pub const SBC_ABI_VERSION: u32 = 7;

/// Configuration for [`run_sbc`].
#[derive(Debug, Clone)]
pub struct SbcConfig {
    /// Number of SBC simulation replications (default `40`).
    pub n_sims: usize,
    /// Per-simulation Cascade NUTS sampling configuration.
    pub sample: SampleConfig,
    /// Fixed pass-stack optimization level in `0..=6` (default `6`).
    pub optimize_level: u8,
    /// Optional **Primed-Prior SBC (`2408.06504`)** bounds keyed by parameter name.
    ///
    /// They truncate the prior of every element of the parameter, both where parameters are
    /// generated and where they are inferred. Ranks are uniform only if the two priors agree.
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

/// Explicit simulation policy for `Seq`-dimension observed factors in [`run_posterior_sbc`].
///
/// Concatenating an independently restarted chain onto an uninterrupted HMM/SSM breaks
/// Posterior SBC exchangeability. Callers must choose one of two explicit policies:
/// - [`SeqSbcPolicy::IndependentSequence`]: replicates the sequence as an independent chain
///   with a fresh `Seq` dimension, fresh initial-state factor, local latent path regeneration,
///   and a single shared global prior:
///   `p(theta, z_o, z_r, y_o, y_r) = p(theta) p(z_o, y_o | theta) p(z_r, y_r | theta)`.
/// - [`SeqSbcPolicy::PrefixContinuation`]: simulates a continuation from the posterior
///   terminal state `Q(y_r | theta, y_o) = p(y_{T:T+H} | theta, y_{0:T})` and refits the
///   uninterrupted sequence of length `T + H` retaining the cross-boundary transition with no
///   fresh initial prior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeqSbcPolicy {
    /// Independent replicated sequence with fresh initial-state prior and local latent
    /// path regeneration.
    IndependentSequence,
    /// Prefix continuation from the posterior terminal state across the sequence boundary.
    PrefixContinuation {
        /// Optional continuation horizon `H >= 1`; `None` defaults to the observed sequence length `T`.
        horizon: Option<usize>,
    },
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
    /// Explicit policy for observed factors plated over a `Seq` dimension (`None` refuses
    /// `Seq`-only observed plates with an actionable error).
    pub seq_policy: Option<SeqSbcPolicy>,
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
            seq_policy: None,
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

    let model_hash = model.content_hash();
    let model = &prime_model(model, &cfg.primed_bounds)?;
    check_simulable(model, SbcMode::Prior)?;
    let plan = compile_plan_for_data(
        model,
        CompileOptions {
            optimize: cfg.optimize_level,
            certified: true,
            ..CompileOptions::default()
        },
        Some(template_data),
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
        let seeds = SimSeeds::new(cfg.sample.seed, sim_idx);
        let (pp, attempts) = match PriorPredictive::sample_counted(model, &template_ref, seeds.data)
        {
            Ok(drawn) => drawn,
            Err(msg) => {
                n_failed_sims += 1;
                last_error = Some(format!("sim {sim_idx} prior simulation failed: {msg}"));
                continue;
            }
        };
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
            seed: seeds.sampler,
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

        let mut tie_rng = Substream::new(seeds.ties, PhaseDomain::Production, 0, 0);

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
    let mut report = finalize_sbc_report(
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
    );
    // The model as given, not its primed version.
    report.model_hash = model_hash.to_hex();
    Ok(report)
}

/// Runs data-conditioned Posterior SBC (Säilynoja, Bürkner, Vehtari 2025) on
/// `model` conditioned on `observed_data`.
///
/// Draws baseline reference parameters `theta* ~ p(theta | y_obs)`, simulates
/// replicated datasets `y_rep ~ p(y | theta*)`, refits `p(theta | y_obs, y_rep)` with the
/// same latent `theta` for both datasets, and tests uniformity of the randomized
/// tie-broken ranks of `theta*` (and optionally replicated `joint_log_lik`) among the
/// refit posterior draws.
///
/// Every observed factor needs an exchangeable plate: a `Set` dimension, or a `Nested` one
/// without a `Seq` parent. The plate may also index parameters, as in Eight Schools.
/// `certificates_verified` counts the rewrites of `model` itself; the certificates of the
/// refit model are verified too.
///
/// # Errors
/// Returns an error string if configuration is invalid, compilation or certificate
/// verification fails, the model has no supported exchangeable observation plate,
/// baseline sampling fails or yields zero draws, or all replication refits fail.
#[allow(clippy::too_many_lines)]
pub fn run_posterior_sbc(
    model: &Model,
    observed_data: &BoundData,
    config: &PosteriorSbcConfig,
) -> Result<SbcReport, String> {
    validate_posterior_config(config)?;
    check_simulable(model, SbcMode::Posterior)?;
    let started = Instant::now();

    let options = CompileOptions {
        optimize: config.optimize_level,
        certified: true,
        ..CompileOptions::default()
    };
    let plan = compile_plan_for_data(model, options, Some(observed_data))
        .map_err(|e| format!("Posterior SBC compile_plan failed: {e}"))?;
    let certificates_verified = verify_plan_certificates(&plan)?;
    let replicated = ReplicatedModel::build_with_policy(model, config.seq_policy)?;
    let continuation_lens = replicated.resolve_continuation_lens(observed_data)?;
    let replicated_template = replicated
        .bind_template(observed_data)
        .map_err(|e| format!("Posterior SBC template bind of replicated model failed: {e}"))?;
    let replicated_plan =
        compile_plan_for_data(&replicated.model, options, Some(&replicated_template)).map_err(
            |e| format!("Posterior SBC compile_plan of the replicated model failed: {e}"),
        )?;
    verify_plan_certificates(&replicated_plan)?;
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
    if n_base < config.n_sims {
        return Err(format!(
            "Posterior SBC baseline sampling produced {n_base} draws, fewer than requested \
             n_sims={}; increase baseline_sample.n_chains * baseline_sample.n_draws",
            config.n_sims
        ));
    }
    let selected_indices = select_thinned_indices(n_base, config.n_sims);

    let local_seq_latents = replicated.local_seq_latent_names();
    let indep_latent_pairs = replicated.independent_latent_pairs();
    let cond_model = build_conditioned_likelihood_model(model, &local_seq_latents)?;
    let observed_ref = bound_to_ref_data(observed_data);
    let empty_params = ParamEnv::new();
    let mut refit_dim_sizes = observed_data.dim_sizes.clone();
    for (_, name, _, extended) in &continuation_lens {
        refit_dim_sizes.insert(name.clone(), *extended);
    }
    let tracked_specs = select_tracked_params_with_refit_dims(
        model,
        &observed_data.dim_sizes,
        &refit_dim_sizes,
        config.max_tracked_params,
    );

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
        replicated: &replicated,
        replicated_plan: &replicated_plan,
        observed_data,
        observed_ref: &observed_ref,
        empty_params: &empty_params,
        local_seq_latents: &local_seq_latents,
        indep_latent_pairs: &indep_latent_pairs,
        continuation_lens: &continuation_lens,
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
    refit_elem_index: usize,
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
        if !(lo.is_finite() && hi.is_finite() && lo < hi) {
            return Err(format!(
                "invalid primed_bounds for `{name}`: ({lo}, {hi}) must be finite with lo < hi"
            ));
        }
    }
    Ok(())
}

fn verify_plan_certificates(plan: &CompiledPlan) -> Result<usize, String> {
    plan.replay_certificates()
        .map(|steps| steps.len())
        .map_err(|e| format!("certificate replay failed: {e}"))
}

fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    }
}

struct PosteriorSimCtx<'a> {
    model: &'a Model,
    cond_model: &'a Model,
    replicated: &'a ReplicatedModel,
    replicated_plan: &'a CompiledPlan,
    observed_data: &'a BoundData,
    observed_ref: &'a DataEnv,
    empty_params: &'a ParamEnv,
    local_seq_latents: &'a BTreeSet<String>,
    indep_latent_pairs: &'a [(String, String)],
    continuation_lens: &'a [(DimId, String, usize, usize)],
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
    let baseline_total = config
        .baseline_sample
        .n_chains
        .saturating_mul(config.baseline_sample.n_draws);
    if baseline_total < config.n_sims {
        return Err(format!(
            "PosteriorSbcConfig requires baseline_sample.n_chains * baseline_sample.n_draws \
             ({baseline_total}) >= n_sims ({}) to avoid reusing baseline draws",
            config.n_sims
        ));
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
    if matches!(
        config.seq_policy,
        Some(SeqSbcPolicy::PrefixContinuation { horizon: Some(0) })
    ) {
        return Err(
            "PosteriorSbcConfig PrefixContinuation requires horizon >= 1 (or None)".to_owned(),
        );
    }
    Ok(())
}

fn select_thinned_indices(n_avail: usize, n_needed: usize) -> Vec<usize> {
    debug_assert!(
        n_avail >= n_needed,
        "select_thinned_indices requires n_avail ({n_avail}) >= n_needed ({n_needed})"
    );
    (0..n_needed)
        .map(|idx| (idx * n_avail) / n_needed)
        .collect()
}

fn build_conditioned_likelihood_model(
    model: &Model,
    local_seq_latents: &BTreeSet<String>,
) -> Result<Model, String> {
    let mut cond = Condition::new();
    for var in &model.vars {
        if var.kind == VarKind::Param && !local_seq_latents.contains(&var.name) {
            cond.interventions.insert(var.name.clone(), Vec::new());
        }
    }
    let mut cond_model = cond.apply(model)?;
    // Posterior SBC already validated `check_simulable(model, SbcMode::Posterior)` and fixes
    // global parameters as data. Keep observed `Dist` factors and latent `Dist` factors for
    // local `Seq` latents (which regenerate fresh under `IndependentSequence` or extend from
    // the posterior terminal state under `PrefixContinuation`); drop surviving prior `Potential`s.
    cond_model.factors.retain(|f| match &f.kind {
        FactorKind::Dist {
            role: FactorRole::Observed,
            ..
        } => true,
        FactorKind::Dist {
            value,
            role: FactorRole::Latent,
            ..
        } => root_var_id(model, *value)
            .and_then(|vid| model.var(vid))
            .is_some_and(|v| local_seq_latents.contains(&v.name)),
        _ => false,
    });
    Ok(cond_model)
}

fn build_cond_data_env(
    model: &Model,
    observed_ref: &DataEnv,
    params: &ParamEnv,
    skip_local_seq_latents: &BTreeSet<String>,
) -> DataEnv {
    let mut cond_data = observed_ref.clone();
    for (name, vals) in &params.reals {
        if skip_local_seq_latents.contains(name) {
            continue;
        }
        cond_data.reals.insert(name.clone(), vals.clone());
    }
    for (name, vals) in &params.discrete {
        if skip_local_seq_latents.contains(name) {
            continue;
        }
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

fn overlay_params(base: &ParamEnv, overlay: &ParamEnv) -> ParamEnv {
    let mut out = base.clone();
    for (name, vals) in &overlay.reals {
        out.discrete.remove(name);
        out.reals.insert(name.clone(), vals.clone());
    }
    for (name, vals) in &overlay.discrete {
        out.reals.remove(name);
        out.discrete.insert(name.clone(), vals.clone());
    }
    out
}

fn draw_to_rep_param_env(
    model: &Model,
    draw: &Draw,
    fallback: &ParamEnv,
    indep_latent_pairs: &[(String, String)],
) -> ParamEnv {
    let mut params = draw_to_param_env(model, draw, fallback);
    for (orig_name, rep_name) in indep_latent_pairs {
        if let Some(d) = params.discrete.remove(rep_name) {
            params.reals.remove(orig_name);
            params.discrete.insert(orig_name.clone(), d);
        } else if let Some(r) = params.reals.remove(rep_name) {
            params.discrete.remove(orig_name);
            params.reals.insert(orig_name.clone(), r);
        }
    }
    params
}

fn build_continuation_prefix(
    ctx: &PosteriorSimCtx<'_>,
    theta_params: &ParamEnv,
) -> Result<(DataEnv, ContinuationPrefix), String> {
    let mut ext_data = build_cond_data_env(
        ctx.model,
        ctx.observed_ref,
        theta_params,
        ctx.local_seq_latents,
    );
    let mut prefix_dim_lens = BTreeMap::new();
    for &(dim_id, ref name, prefix_len, extended_len) in ctx.continuation_lens {
        prefix_dim_lens.insert(dim_id, prefix_len);
        ext_data.dim_sizes.insert(name.clone(), extended_len);
    }

    let mut prefix_values: BTreeMap<numenomics_model::VarId, Vec<f64>> = BTreeMap::new();
    for cont in ctx.replicated.continuation_dims() {
        for var in &cont.local_latents {
            let vals = if let Some(r) = theta_params.reals.get(&var.name) {
                r.clone()
            } else if let Some(d) = theta_params.discrete.get(&var.name) {
                #[allow(clippy::cast_precision_loss)]
                d.iter().map(|&idx| idx as f64).collect()
            } else {
                return Err(format!(
                    "Posterior SBC prefix continuation missing baseline latent draw for `{}`",
                    var.name
                ));
            };
            prefix_values.insert(var.id, vals);
        }
        for target in &cont.local_targets {
            let vals = if let Some(r) = ctx.observed_ref.reals.get(&target.name) {
                r.clone()
            } else if let Some(ints) = ctx.observed_ref.ints.get(&target.name) {
                #[allow(clippy::cast_precision_loss)]
                ints.iter().map(|&i| i as f64).collect()
            } else {
                return Err(format!(
                    "Posterior SBC prefix continuation missing observed data `{}`",
                    target.name
                ));
            };
            prefix_values.insert(target.id, vals);
        }
    }

    Ok((
        ext_data,
        ContinuationPrefix {
            prefix_dim_lens,
            prefix_values,
        },
    ))
}

/// Evaluates the joint log-likelihood of the replicated / continuation observations only:
/// full `y_rep` for `Set`-replicated factors and suffix `t >= T` for `Seq`-continued factors.
fn eval_continuation_joint_ll(
    model: &Model,
    data_ref: &DataEnv,
    params: &ParamEnv,
    continued_dims: &[SeqContinuedDim],
    prefix_dim_lens: &BTreeMap<DimId, usize>,
) -> Result<f64, String> {
    let mut ctx = EvalContext::build(model, data_ref, params).map_err(outcome_to_string)?;
    ctx.check_supports().map_err(outcome_to_string)?;
    ctx.eval_deterministics().map_err(outcome_to_string)?;

    let mut continued_factor_axes: BTreeMap<numenomics_model::FactorId, Vec<(usize, usize)>> =
        BTreeMap::new();
    for cont in continued_dims {
        let prefix_len = prefix_dim_lens[&cont.source.id];
        for &(fid, axis) in &cont.observed_factors {
            continued_factor_axes
                .entry(fid)
                .or_default()
                .push((axis, prefix_len));
        }
    }

    let mut total = 0.0_f64;
    for factor in &model.factors {
        let FactorKind::Dist {
            role: FactorRole::Observed,
            ..
        } = &factor.kind
        else {
            continue;
        };
        let raw_ll = ctx.eval_factor_pointwise(factor).map_err(|other| {
            format!(
                "continuation joint_log_lik failed on factor {:?}: {}",
                factor.id,
                outcome_to_string(other)
            )
        })?;
        if let Some(axes) = continued_factor_axes.get(&factor.id) {
            let plate_shape: Vec<usize> =
                factor.plates.iter().map(|d| ctx.dim_sizes()[d]).collect();
            let strides = compute_strides(&plate_shape);
            for (flat, entry) in raw_ll.into_iter().enumerate() {
                let Some(val) = entry else {
                    continue;
                };
                let coords = unflatten(flat, &strides, &plate_shape);
                if axes
                    .iter()
                    .all(|&(axis, prefix_len)| coords[axis] >= prefix_len)
                {
                    total += val;
                }
            }
        } else {
            total += raw_ll.into_iter().flatten().sum::<f64>();
        }
    }
    if !total.is_finite() {
        return Err("continuation joint_log_lik produced non-finite total".to_owned());
    }
    Ok(total)
}

#[allow(clippy::too_many_lines)]
fn run_single_posterior_sim(
    ctx: &PosteriorSimCtx<'_>,
    sim_idx: usize,
    theta_draw: &Draw,
    trackers: &mut [QuantityAccumulator],
    state: &mut PosteriorLoopState,
) {
    let seeds = SimSeeds::new(ctx.config.refit_sample.seed, sim_idx);
    let theta_params = draw_to_param_env(ctx.model, theta_draw, ctx.empty_params);

    let (ll_ref, true_ll_params, out) =
        match simulate_and_refit(ctx, sim_idx, &seeds, &theta_params) {
            Ok(tuple) => tuple,
            Err(msg) => {
                state.n_failed_sims += 1;
                state.last_error = Some(msg);
                return;
            }
        };
    state.reduced_dim = out.reduced_dim;
    state.max_rank = out.reconstructed_draws.len();
    state.total_divergences += out.divergences;

    let (true_ll, ll_draws_opt) = if ctx.config.include_joint_log_lik {
        if ctx.replicated.is_continuation() {
            let prefix_dim_lens: BTreeMap<DimId, usize> = ctx
                .continuation_lens
                .iter()
                .map(|&(did, _, prefix_len, _)| (did, prefix_len))
                .collect();
            let true_res = match eval_continuation_joint_ll(
                ctx.model,
                &ll_ref,
                &true_ll_params,
                ctx.replicated.continuation_dims(),
                &prefix_dim_lens,
            ) {
                Ok(res) => res,
                Err(msg) => {
                    state.n_failed_sims += 1;
                    state.last_error = Some(format!("sim {sim_idx} true log_lik failed: {msg}"));
                    return;
                }
            };
            let mut draw_lls = Vec::with_capacity(out.reconstructed_draws.len());
            for draw in &out.reconstructed_draws {
                let d_params = draw_to_param_env(ctx.model, draw, &true_ll_params);
                match eval_continuation_joint_ll(
                    ctx.model,
                    &ll_ref,
                    &d_params,
                    ctx.replicated.continuation_dims(),
                    &prefix_dim_lens,
                ) {
                    Ok(res) => draw_lls.push(res),
                    Err(msg) => {
                        state.n_failed_sims += 1;
                        state.last_error =
                            Some(format!("sim {sim_idx} refit log_lik failed: {msg}"));
                        return;
                    }
                }
            }
            (Some(true_res), Some(draw_lls))
        } else {
            let true_res = match PointwiseLogLik.eval(ctx.model, &ll_ref, &true_ll_params) {
                Ok(res) => res.total,
                Err(msg) => {
                    state.n_failed_sims += 1;
                    state.last_error = Some(format!("sim {sim_idx} true log_lik failed: {msg}"));
                    return;
                }
            };
            let draw_lls = match eval_draws_joint_ll(
                ctx.model,
                &ll_ref,
                &out.reconstructed_draws,
                &true_ll_params,
                ctx.indep_latent_pairs,
            ) {
                Ok(lls) => lls,
                Err(msg) => {
                    state.n_failed_sims += 1;
                    state.last_error = Some(format!("sim {sim_idx} refit log_lik failed: {msg}"));
                    return;
                }
            };
            (Some(true_res), Some(draw_lls))
        }
    } else {
        (None, None)
    };

    let mut tie_rng = Substream::new(seeds.ties, PhaseDomain::Production, 0, 0);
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
    seeds: &SimSeeds,
    theta_params: &ParamEnv,
) -> Result<(DataEnv, ParamEnv, crate::cascade::SampleOutput), String> {
    let (pp, ll_ref) = if ctx.replicated.is_continuation() {
        let (ext_data, prefix) = build_continuation_prefix(ctx, theta_params)
            .map_err(|msg| format!("sim {sim_idx} continuation prefix failed: {msg}"))?;
        let pp =
            PriorPredictive::sample_continuation(ctx.cond_model, &ext_data, &prefix, seeds.data)
                .map_err(|msg| format!("sim {sim_idx} y_rep continuation failed: {msg}"))?;
        let mut ext_ref = ctx.observed_ref.clone();
        for &(_, ref name, _, extended) in ctx.continuation_lens {
            ext_ref.dim_sizes.insert(name.clone(), extended);
        }
        let (_, ll_ref) = build_sim_data(ctx.model, ctx.observed_data, &ext_ref, &pp.y_sim);
        (pp, ll_ref)
    } else {
        let cond_data = build_cond_data_env(
            ctx.model,
            ctx.observed_ref,
            theta_params,
            ctx.local_seq_latents,
        );
        let pp = PriorPredictive
            .sample(ctx.cond_model, &cond_data, seeds.data)
            .map_err(|msg| format!("sim {sim_idx} y_rep simulation failed: {msg}"))?;
        let (_, rep_ref) =
            build_sim_data(ctx.model, ctx.observed_data, ctx.observed_ref, &pp.y_sim);
        (pp, rep_ref)
    };

    let true_ll_params = overlay_params(theta_params, &pp.params);
    let both = ctx
        .replicated
        .bind(ctx.observed_data, &pp.y_sim)
        .map_err(|msg| format!("sim {sim_idx} augment failed: {msg}"))?;
    let aug_post = ReducedPosterior::bind(ctx.replicated_plan.clone(), &both)
        .map_err(|msg| format!("sim {sim_idx} augmented bind failed: {msg}"))?;
    let refit_cfg = SampleConfig {
        n_chains: ctx.config.refit_sample.n_chains,
        n_warmup: ctx.config.refit_sample.n_warmup,
        n_draws: ctx.config.refit_sample.n_draws,
        seed: seeds.sampler,
    };
    let out = sample_posterior(&aug_post, &refit_cfg, &ctx.model.name)
        .map_err(|msg| format!("sim {sim_idx} refit sampling failed: {msg}"))?;
    Ok((ll_ref, true_ll_params, out))
}

fn eval_draws_joint_ll(
    model: &Model,
    data_ref: &DataEnv,
    draws: &[Draw],
    fallback: &ParamEnv,
    indep_latent_pairs: &[(String, String)],
) -> Result<Vec<f64>, String> {
    let mut lls = Vec::with_capacity(draws.len());
    for draw in draws {
        let params = draw_to_rep_param_env(model, draw, fallback, indep_latent_pairs);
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
                .and_then(|vec| vec.get(spec.refit_elem_index))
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
    select_tracked_params_with_refit_dims(model, dim_sizes, dim_sizes, max_tracked_params)
}

fn select_tracked_params_with_refit_dims(
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
    refit_dim_sizes: &BTreeMap<String, usize>,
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
                refit_elem_index: 0,
            });
        }
    }
    let has_seq_dim = |var: &VarDecl| {
        var.ty.dims.iter().any(|&did| {
            model
                .dim(did)
                .is_some_and(|d| matches!(d.kind, DimKind::Seq))
        })
    };
    // Pass 2: non-Seq plate/vector parameters (e.g. HMM `pi`, `trans`, `mu`).
    // Pass 3: Seq-indexed local latent coordinates (remapped to refit strides if extended).
    for want_seq in [false, true] {
        for var in &model.vars {
            if out.len() >= max_tracked_params {
                return out;
            }
            if var.kind != VarKind::Param || var.ty.dims.is_empty() || has_seq_dim(var) != want_seq
            {
                continue;
            }
            let base_shape: Vec<usize> = var
                .ty
                .dims
                .iter()
                .map(|&did| resolve_dim_len(model, did, dim_sizes))
                .collect();
            let refit_shape: Vec<usize> = var
                .ty
                .dims
                .iter()
                .map(|&did| resolve_dim_len(model, did, refit_dim_sizes))
                .collect();
            let len = shape_len(&base_shape);
            let base_strides = compute_strides(&base_shape);
            let refit_strides = compute_strides(&refit_shape);
            for elem_index in 0..len {
                if out.len() >= max_tracked_params {
                    return out;
                }
                let refit_elem_index = if base_shape == refit_shape {
                    elem_index
                } else {
                    let coords = unflatten(elem_index, &base_strides, &base_shape);
                    coords
                        .iter()
                        .zip(&refit_strides)
                        .map(|(&c, &s)| c * s)
                        .sum()
                };
                out.push(TrackedParamSpec {
                    label: format!("{}[{elem_index}]", var.name),
                    var_name: var.name.clone(),
                    elem_index,
                    refit_elem_index,
                });
            }
        }
    }
    out
}

/// Independent seeds of one simulation.
///
/// They are Philox outputs keyed by `(root, sim_idx)`, never `root` itself: the posterior fit
/// that supplies the parameters of posterior SBC runs on `root`, and simulation `0` must not
/// replay its random numbers.
struct SimSeeds {
    data: u64,
    sampler: u64,
    ties: u64,
}

impl SimSeeds {
    fn new(root: u64, sim_idx: usize) -> Self {
        let mut rng = Substream::new(root, PhaseDomain::Resampling, 0, sim_idx as u64);
        Self {
            data: rng.next_u64(),
            sampler: rng.next_u64(),
            ties: rng.next_u64(),
        }
    }
}

/// Refuses factors under which the simulated data and the fitted density disagree.
///
/// Posterior SBC simulates only the outcomes, so there the rest of the model is free.
fn check_simulable(model: &Model, mode: SbcMode) -> Result<(), String> {
    let depends_on_data = |expr: ExprId| {
        any_reachable(model, &[expr], |k| {
            is_ref_to(k, |vid| {
                model.var(vid).is_some_and(|v| v.kind == VarKind::Data)
            })
        })
    };
    for factor in &model.factors {
        let role = match &factor.kind {
            FactorKind::Dist {
                role,
                value,
                family,
                ..
            } => {
                if mode == SbcMode::Prior
                    && *role == FactorRole::Latent
                    && let Some(var) = root_var_id(model, *value).and_then(|id| model.var(id))
                {
                    check_prior(var, *family)?;
                }
                Some(*role)
            }
            FactorKind::Potential {
                role: PotentialRole::Prior { .. } | PotentialRole::FlatPrior { .. },
                ..
            } if mode == SbcMode::Posterior => continue,
            FactorKind::Potential {
                expr,
                role: PotentialRole::Raw,
                ..
            } if mode == SbcMode::Posterior && !depends_on_data(*expr) => continue,
            FactorKind::Potential { .. }
            | FactorKind::LogQuad { .. }
            | FactorKind::Table { .. } => None,
        };
        if mode == SbcMode::Posterior && role == Some(FactorRole::Latent) {
            continue;
        }
        let what = if role.is_none() {
            "a `potential` has no known distribution"
        } else if factor
            .modifier
            .as_ref()
            .is_some_and(|m| m.weight_expr().is_some())
        {
            "a `weight` changes the density but not the data"
        } else if factor
            .modifier
            .as_ref()
            .is_some_and(|m| m.cens_bounds().is_some())
        {
            "censored outcomes are not simulated"
        } else {
            continue;
        };
        return Err(format!("SBC cannot simulate from this model: {what}"));
    }
    Ok(())
}

/// Value of a literal, possibly negated.
fn constant_value(model: &Model, expr: ExprId) -> Option<f64> {
    match &model.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => Some(*v),
        #[allow(clippy::cast_precision_loss)]
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        } => Some(*v as f64),
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } => constant_value(model, *args.first()?).map(|v| -v),
        _ => None,
    }
}

/// `model` with the support of each parameter in `bounds` intersected with `[lo, hi]`.
///
/// Its density is `p(theta, y) 1[theta in bounds]`, which is what both the generator (by
/// rejection) and the sampler (by its interval chart) then use.
fn prime_model(model: &Model, bounds: &BTreeMap<String, (f64, f64)>) -> Result<Model, String> {
    let mut primed = model.clone();
    for (name, &(lo, hi)) in bounds {
        let reject = |why: &str| Err(format!("primed_bounds of `{name}`: {why}"));
        let Some(var) = primed.vars.iter().find(|v| &v.name == name) else {
            return reject(if name.ends_with(']') {
                "name the whole parameter; the bounds then hold for every element"
            } else {
                "the model has no parameter of this name"
            });
        };
        if var.kind != VarKind::Param {
            return reject("only a parameter can be bounded");
        }
        let literal = |e: ExprId| constant_value(&primed, e);
        let declared = match var.ty.support {
            Support::Real => Some((f64::NEG_INFINITY, f64::INFINITY)),
            Support::Lower(e) => literal(e).map(|v| (v, f64::INFINITY)),
            Support::Upper(e) => literal(e).map(|v| (f64::NEG_INFINITY, v)),
            Support::Interval(a, b) => literal(a).zip(literal(b)),
            _ => return reject("an interval cannot be combined with its support"),
        };
        let Some((declared_lo, declared_hi)) = declared else {
            return reject("its declared bounds are not constants");
        };
        let (lo, hi) = (lo.max(declared_lo), hi.min(declared_hi));
        if lo >= hi {
            return reject("they do not overlap its declared support");
        }
        let (id, span) = (var.id, var.span);
        let mut constant = |v: f64| {
            let kind = ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims: Vec::new(),
            };
            primed.exprs.push(kind, span)
        };
        let support = Support::Interval(constant(lo), constant(hi));
        for var in primed.vars.iter_mut().filter(|v| v.id == id) {
            var.ty.support = support.clone();
        }
    }
    Ok(primed)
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

// ---------------------------------------------------------------------------
// Binary-prediction Bayes-factor calibration SBC (Modrák, Stroppel & Bürkner,
// arXiv:2508.11814)
// ---------------------------------------------------------------------------

/// Configuration for binary-prediction Bayes-factor calibration SBC
/// (Modrák, Stroppel & Bürkner, arXiv:2508.11814).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesFactorSbcConfig {
    /// Number of simulated datasets `N` (default `500`).
    pub n_sims: usize,
    /// Prior model probability `pi_1 = P(M = 1)` in `(0, 1)` (default `0.5`).
    pub prior_prob_m1: f64,
    /// Root seed for deterministic `Philox-4x32-10` simulation streams (default `42`).
    pub seed: u64,
    /// Family-wise significance threshold `alpha` in `(0, 1)` for the combined
    /// binary calibration check (`passed = adjusted_p_value >= alpha`, default `0.01`).
    pub alpha: f64,
    /// Target number of equal-count quantile bins for reliability-bin calibration
    /// diagnostics (default `10`).
    pub n_reliability_bins: usize,
    /// Fixed pass-stack optimization level in `0..=6` used by [`run_bayes_factor_sbc_models`]
    /// (default `6`).
    pub optimize_level: u8,
}

impl Default for BayesFactorSbcConfig {
    fn default() -> Self {
        Self {
            n_sims: 500,
            prior_prob_m1: 0.5,
            seed: 42,
            alpha: 0.01,
            n_reliability_bins: 10,
            optimize_level: 6,
        }
    }
}

/// Per-simulation draw and marginal-likelihood estimate recorded by Bayes-factor SBC.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BayesFactorSimDraw {
    /// True generating model indicator `M` (`false` = `M_0`, `true` = `M_1`).
    pub true_model_is_m1: bool,
    /// Estimated marginal log-likelihood `log Z_0(y)`.
    pub log_z0: f64,
    /// Estimated marginal log-likelihood `log Z_1(y)`.
    pub log_z1: f64,
    /// Estimated log Bayes factor `log Z_1(y) - log Z_0(y)`.
    pub log_bf_10: f64,
    /// Implied posterior probability `p_1(y) = sigmoid(logit(pi_1) + log_bf_10)`.
    pub posterior_prob_m1: f64,
}

impl BayesFactorSimDraw {
    /// Constructs a draw from separate marginal log-likelihood estimates `(log_z0, log_z1)`.
    #[must_use]
    pub fn from_log_z(
        true_model_is_m1: bool,
        log_z0: f64,
        log_z1: f64,
        prior_prob_m1: f64,
    ) -> Self {
        let log_bf_10 = log_z1 - log_z0;
        let eta = prior_log_odds(prior_prob_m1) + log_bf_10;
        Self {
            true_model_is_m1,
            log_z0,
            log_z1,
            log_bf_10,
            posterior_prob_m1: sigmoid(eta),
        }
    }

    /// Constructs a draw directly from an estimated log Bayes factor `log_bf_10`.
    #[must_use]
    pub fn from_log_bf(true_model_is_m1: bool, log_bf_10: f64, prior_prob_m1: f64) -> Self {
        Self::from_log_z(true_model_is_m1, 0.0, log_bf_10, prior_prob_m1)
    }
}

/// One quantile-stratified reliability bin of predicted posterior probabilities `p_1(y)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityBin {
    /// Number of simulations in this bin.
    pub count: usize,
    /// Minimum predicted `p_1(y)` in this bin.
    pub min_predicted: f64,
    /// Maximum predicted `p_1(y)` in this bin.
    pub max_predicted: f64,
    /// Mean predicted `p_1(y)` in this bin.
    pub mean_predicted: f64,
    /// Empirical frequency of `M = 1` in this bin.
    pub empirical_rate: f64,
    /// Exact conditional null variance `sum_{i in bin} p_i (1 - p_i)`.
    pub expected_var: f64,
    /// Standardized residual `(sum (M_i - p_i)) / sqrt(expected_var)`.
    pub z_score: f64,
}

/// Complete report returned by binary-prediction Bayes-factor calibration SBC
/// (Modrák, Stroppel & Bürkner, arXiv:2508.11814).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesFactorSbcReport {
    /// Name of model `M_0`.
    pub model_0_name: String,
    /// Name of model `M_1`.
    pub model_1_name: String,
    /// Prior probability `pi_1 = P(M = 1)`.
    pub prior_prob_m1: f64,
    /// Number of simulation replications requested.
    pub n_sims: usize,
    /// Number of completed simulations included in the calibration diagnostics.
    pub n_completed: usize,
    /// Number of simulations that failed during data generation or `log Z` evaluation.
    pub n_failed_sims: usize,
    /// Empirical fraction of simulations drawn from `M_1`.
    pub empirical_m1_rate: f64,
    /// Mean predicted posterior model probability `mean(p_1(y))`.
    pub mean_predicted_m1: f64,
    /// Calibration-in-the-large mean residual `mean(M - p_1(y))` (`0` under calibration).
    pub mean_calibration_bias: f64,
    /// Exact conditional null variance sum `V = sum_i p_i (1 - p_i)`.
    ///
    /// Directly governs statistical power for additive `log Z` shifts: a shift of `delta`
    /// nats induces `E[|mean_calibration_z|] ~= |delta| * sqrt(V)`.
    pub effective_variance_sum: f64,
    /// Calibration-in-the-large score z-statistic `sum(M_i - p_i) / sqrt(V)`.
    pub mean_calibration_z: f64,
    /// Two-sided standard-normal p-value for `mean_calibration_z`.
    pub mean_calibration_p: f64,
    /// Spiegelhalter (1986) exact Brier-score calibration z-statistic.
    pub spiegelhalter_z: f64,
    /// Two-sided standard-normal p-value for `spiegelhalter_z`.
    pub spiegelhalter_p: f64,
    /// Cox (1958) logistic recalibration intercept `alpha_hat` (`0.0` under calibration;
    /// estimates `-delta` when `log Z_1` is shifted by `+delta` nats).
    pub calibration_intercept: f64,
    /// Cox (1958) logistic recalibration slope `beta_hat` (`1.0` under calibration;
    /// `< 1` indicates overconfidence, `> 1` indicates underconfidence).
    pub calibration_slope: f64,
    /// Cox joint likelihood-ratio statistic for `H_0: (alpha, beta) = (0, 1)`.
    pub cox_lrt_stat: f64,
    /// Upper-tail chi-squared p-value for `cox_lrt_stat`.
    pub cox_lrt_p: f64,
    /// `true` iff the standardized Cox logistic recalibration optimizer converged cleanly.
    ///
    /// When `false`, `cox_lrt_p` is excluded from the active Bonferroni family rather than
    /// reporting a spurious `p = 1.0`.
    pub cox_converged: bool,
    /// Expected Calibration Error across quantile reliability bins.
    pub ece: f64,
    /// Quantile-bin Pearson chi-squared calibration statistic using exact conditional
    /// variance `sum_{i in bin} p_i (1 - p_i)` per bin.
    pub reliability_chi2: f64,
    /// Effective degrees of freedom for `reliability_chi2` (active bins with positive variance).
    pub reliability_df: usize,
    /// Upper-tail chi-squared p-value for `reliability_chi2`.
    pub reliability_p: f64,
    /// Observed Brier score `mean((M_i - p_i)^2)`.
    pub brier_score: f64,
    /// Expected Brier score under calibration `mean(p_i (1 - p_i))`.
    pub expected_brier_score: f64,
    /// Observed binary log-loss (cross-entropy).
    pub log_loss: f64,
    /// Expected binary log-loss under calibration (mean binary entropy of `p_1(y)`).
    pub expected_log_loss: f64,
    /// Randomized-PIT SBC `log_gamma` statistic (Modrák et al. 2025 SBC equivalence bridge).
    pub pit_log_gamma: f64,
    /// Bonferroni-adjusted global calibration p-value across the active primary tests
    /// (`mean_calibration_p`, `spiegelhalter_p`, `cox_lrt_p`, `reliability_p`).
    pub adjusted_p_value: f64,
    /// Family-wise significance level `alpha` used for `passed`.
    pub alpha: f64,
    /// Total wall-clock elapsed time in milliseconds.
    pub elapsed_ms: u64,
    /// `true` iff zero simulations failed and `adjusted_p_value >= alpha`.
    pub passed: bool,
    /// Quantile-stratified reliability bins.
    pub reliability_bins: Vec<ReliabilityBin>,
    /// Per-simulation draws and estimated marginal likelihoods.
    pub draws: Vec<BayesFactorSimDraw>,
}

impl BayesFactorSbcReport {
    /// Formats a crisp aligned text summary of Bayes-factor binary calibration diagnostics.
    #[must_use]
    pub fn to_text(&self) -> String {
        let status = if self.passed { "PASS" } else { "FAIL" };
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Bayes-Factor SBC Report: {} vs {} [{status}]",
            self.model_0_name, self.model_1_name
        );
        let _ = writeln!(
            out,
            "  Sims: {} completed / {} requested (failed {})  |  pi_1: {:.3}  |  V=sum p(1-p): {:.2}  |  Time: {} ms",
            self.n_completed,
            self.n_sims,
            self.n_failed_sims,
            self.prior_prob_m1,
            self.effective_variance_sum,
            self.elapsed_ms
        );
        let _ = writeln!(
            out,
            "  Mean cal: bias={:+.4}, z={:+.3}, p={:.4e}  |  Spiegelhalter: z={:+.3}, p={:.4e}",
            self.mean_calibration_bias,
            self.mean_calibration_z,
            self.mean_calibration_p,
            self.spiegelhalter_z,
            self.spiegelhalter_p
        );
        let cox_note = if self.cox_converged {
            ""
        } else {
            " [unconverged]"
        };
        let _ = writeln!(
            out,
            "  Cox recal: alpha={:+.4}, beta={:.4}, LRT={:.3}, p={:.4e}{cox_note}  |  Reliability: chi2={:.3} (df={}), p={:.4e}, ECE={:.4}",
            self.calibration_intercept,
            self.calibration_slope,
            self.cox_lrt_stat,
            self.cox_lrt_p,
            self.reliability_chi2,
            self.reliability_df,
            self.reliability_p,
            self.ece
        );
        let _ = writeln!(
            out,
            "  Brier: {:.4} (exp {:.4})  |  LogLoss: {:.4} (exp {:.4})  |  PIT log_gamma: {:.3}  |  adj_p: {:.4e} (alpha={:.4})",
            self.brier_score,
            self.expected_brier_score,
            self.log_loss,
            self.expected_log_loss,
            self.pit_log_gamma,
            self.adjusted_p_value,
            self.alpha
        );
        out
    }
}

/// Evaluates binary-prediction Bayes-factor calibration diagnostics on precomputed draws
/// `(M_i, log Z_0(y_i), log Z_1(y_i))` (Modrák, Stroppel & Bürkner, arXiv:2508.11814).
///
/// Tests calibration of `M_i ~ Bernoulli(p_1(y_i))` where
/// `p_1(y_i) = sigmoid(logit(pi_1) + log Z_1(y_i) - log Z_0(y_i))` using four complementary
/// proper calibration diagnostics:
/// 1. Calibration-in-the-large score z-test `sum(M_i - p_i) / sqrt(sum p_i (1 - p_i))`
///    (optimal power for additive `log Z` shifts);
/// 2. Spiegelhalter (1986) exact Brier-score z-test (detects over/under-confidence even
///    when mean bias vanishes);
/// 3. Cox (1958) logistic recalibration intercept/slope `(alpha, beta)` and joint LRT
///    against `(0, 1)`;
/// 4. Quantile-stratified reliability-bin chi-squared test using exact conditional bin
///    variances `sum p_i (1 - p_i)` plus Expected Calibration Error (ECE).
///
/// Also computes the randomized-PIT SBC `log_gamma` statistic to bridge directly to
/// [`evaluate_sbc_ranks`].
///
/// Validates that `log_z0`, `log_z1`, and `log_z1 - log_z0` are finite for every draw,
/// and canonicalizes `log_bf_10 = log_z1 - log_z0` and
/// `posterior_prob_m1 = sigmoid(logit(pi_1) + log_bf_10)` in all diagnostics and in
/// `report.draws`.
///
/// In sparse/low-variance regimes (`sum p_i (1 - p_i) < 50.0` for the mean score test, or
/// `< 25.0` for asymptotic Spiegelhalter, Cox LRT, and per-bin reliability chi-squared),
/// replaces asymptotic tails with exact Poisson-Binomial / conditional null tails and gates
/// unsupported asymptotic chi-squared tests out of the active Bonferroni family to preserve
/// finite-sample FWER control.
///
/// # Errors
/// Returns an error string if `cfg` is invalid, `draws` is empty, or any `log_z0`, `log_z1`,
/// or `log_z1 - log_z0` is non-finite.
#[allow(clippy::too_many_lines)]
pub fn evaluate_bayes_factor_calibration(
    model_0_name: &str,
    model_1_name: &str,
    draws: &[BayesFactorSimDraw],
    cfg: &BayesFactorSbcConfig,
) -> Result<BayesFactorSbcReport, String> {
    const MIN_EXACT_MEAN_VAR: f64 = 50.0;
    const MIN_ASYMPTOTIC_VAR: f64 = 25.0;

    validate_bf_sbc_config(cfg)?;
    if draws.is_empty() {
        return Err("evaluate_bayes_factor_calibration requires at least one draw".to_owned());
    }

    let prior_lo = prior_log_odds(cfg.prior_prob_m1);
    let n = draws.len();
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f64;

    let mut canonical_draws = Vec::with_capacity(n);
    let mut etas = Vec::with_capacity(n);
    let mut probs = Vec::with_capacity(n);
    let mut vars = Vec::with_capacity(n);
    let mut k_obs = 0usize;
    let mut min_prob = f64::INFINITY;
    let mut max_prob = f64::NEG_INFINITY;
    let mut sum_m = 0.0_f64;
    let mut sum_p = 0.0_f64;
    let mut sum_res = 0.0_f64;
    let mut sum_var = 0.0_f64;
    let mut spiegel_num = 0.0_f64;
    let mut spiegel_var = 0.0_f64;
    let mut spiegel_third = 0.0_f64;
    let mut brier_sum = 0.0_f64;
    let mut log_loss_sum = 0.0_f64;
    let mut exp_log_loss_sum = 0.0_f64;

    for (idx, d) in draws.iter().enumerate() {
        if !(d.log_z0.is_finite() && d.log_z1.is_finite()) {
            return Err(format!(
                "draw {idx} has non-finite marginal log-likelihoods (log_z0={}, log_z1={})",
                d.log_z0, d.log_z1
            ));
        }
        let log_bf_10 = d.log_z1 - d.log_z0;
        if !log_bf_10.is_finite() {
            return Err(format!(
                "draw {idx} has non-finite log_z1 - log_z0 ({log_bf_10})"
            ));
        }
        let eta = prior_lo + log_bf_10;
        if !eta.is_finite() {
            return Err(format!(
                "draw {idx} has non-finite posterior log-odds ({eta})"
            ));
        }
        let p1 = sigmoid(eta);
        let p0 = sigmoid(-eta);
        let m = if d.true_model_is_m1 {
            k_obs += 1;
            1.0
        } else {
            0.0
        };
        let res = m - p1;
        let var_i = p1 * p0;

        canonical_draws.push(BayesFactorSimDraw {
            true_model_is_m1: d.true_model_is_m1,
            log_z0: d.log_z0,
            log_z1: d.log_z1,
            log_bf_10,
            posterior_prob_m1: p1,
        });
        etas.push(eta);
        probs.push(p1);
        vars.push(var_i);
        min_prob = min_prob.min(p1);
        max_prob = max_prob.max(p1);
        sum_m += m;
        sum_p += p1;
        sum_res += res;
        sum_var += var_i;

        let weight = 1.0 - 2.0 * p1;
        let w2_var = weight * weight * var_i;
        spiegel_num += res * weight;
        spiegel_var += w2_var;
        spiegel_third += weight.abs() * w2_var * (p1 * p1 + p0 * p0);

        brier_sum += res * res;
        let loss_i = if d.true_model_is_m1 {
            softplus(-eta)
        } else {
            softplus(eta)
        };
        log_loss_sum += loss_i;
        exp_log_loss_sum += p1 * softplus(-eta) + p0 * softplus(eta);
    }

    let (mean_calibration_z, mean_asym_p, mean_active) = standardized_normal_test(sum_res, sum_var);
    let exact_mean_p = if mean_active && sum_var > 0.0 && sum_var < MIN_EXACT_MEAN_VAR {
        Some(exact_poisson_binomial_two_sided_p(&probs, k_obs))
    } else {
        None
    };
    let mean_calibration_p = exact_mean_p.unwrap_or(mean_asym_p);

    let (spiegelhalter_z, spiegel_asym_p, spiegelhalter_active) =
        standardized_normal_test(spiegel_num, spiegel_var);
    // Scale-invariant Berry-Esseen effective sample size `V_eff = V^3 / (sum E[|X_i|^3])^2`:
    // invariant under rescaling `w_i = 1 - 2 p_i` (so `p = 0.5 + 1e-10` still has `V_eff = N`),
    // while flagging sparse Bernoulli regimes (`p = 2e-4, N = 500` has `V_eff ~= 0.1 < 25.0`).
    let spiegel_v_eff = if spiegel_var > 0.0 && spiegel_third > 0.0 {
        let ratio = (spiegel_var * spiegel_var.sqrt()) / spiegel_third;
        ratio * ratio
    } else {
        0.0
    };
    let constant_probs = max_prob - min_prob <= 1e-15;
    let spiegelhalter_p = if spiegelhalter_active
        && spiegel_var > 0.0
        && (spiegel_v_eff < MIN_ASYMPTOTIC_VAR || (constant_probs && exact_mean_p.is_some()))
    {
        if constant_probs {
            // Constant p_i: Spiegelhalter's statistic is a constant multiple of `sum(M - p)`,
            // so its exact null tail equals the exact Poisson-Binomial tail.
            exact_mean_p.unwrap_or_else(|| exact_poisson_binomial_two_sided_p(&probs, k_obs))
        } else {
            spiegelhalter_conditional_mc_p(&probs, spiegel_num.abs(), cfg.seed)
        }
    } else {
        spiegel_asym_p
    };

    let (
        calibration_intercept,
        calibration_slope,
        cox_lrt_stat,
        cox_lrt_p,
        cox_converged,
        cox_defined,
    ) = fit_cox_recalibration(&etas, &canonical_draws);
    // Gate asymptotic chi-squared Cox LRT in low-variance regimes (`0 < sum_var < 25`),
    // while keeping converged exact-zero-variance violations (`sum_var == 0` with `LRT > 0`) active.
    let cox_active = cox_defined
        && cox_converged
        && (sum_var >= MIN_ASYMPTOTIC_VAR || (sum_var <= 0.0 && cox_lrt_stat > 0.0));

    let (reliability_bins, ece, reliability_chi2, reliability_df, reliability_p) =
        compute_reliability_bins(
            &canonical_draws,
            &probs,
            &vars,
            cfg.n_reliability_bins,
            MIN_ASYMPTOTIC_VAR,
        );

    let pit_log_gamma = compute_binary_pit_log_gamma(&canonical_draws, &probs, cfg.seed);

    let mut active_ps = Vec::with_capacity(4);
    if mean_active {
        active_ps.push(mean_calibration_p);
    }
    if spiegelhalter_active {
        active_ps.push(spiegelhalter_p);
    }
    if cox_active {
        active_ps.push(cox_lrt_p);
    }
    if reliability_df > 0 {
        active_ps.push(reliability_p);
    }
    let adjusted_p_value = if active_ps.is_empty() {
        1.0
    } else {
        let min_p = active_ps.iter().copied().fold(1.0_f64, f64::min);
        #[allow(clippy::cast_precision_loss)]
        (min_p * active_ps.len() as f64).min(1.0)
    };

    let passed = adjusted_p_value.is_finite() && adjusted_p_value >= cfg.alpha;

    Ok(BayesFactorSbcReport {
        model_0_name: model_0_name.to_owned(),
        model_1_name: model_1_name.to_owned(),
        prior_prob_m1: cfg.prior_prob_m1,
        n_sims: n,
        n_completed: n,
        n_failed_sims: 0,
        empirical_m1_rate: sum_m / n_f,
        mean_predicted_m1: sum_p / n_f,
        mean_calibration_bias: sum_res / n_f,
        effective_variance_sum: sum_var,
        mean_calibration_z,
        mean_calibration_p,
        spiegelhalter_z,
        spiegelhalter_p,
        calibration_intercept,
        calibration_slope,
        cox_lrt_stat,
        cox_lrt_p,
        cox_converged,
        ece,
        reliability_chi2,
        reliability_df,
        reliability_p,
        brier_score: brier_sum / n_f,
        expected_brier_score: sum_var / n_f,
        log_loss: log_loss_sum / n_f,
        expected_log_loss: exp_log_loss_sum / n_f,
        pit_log_gamma,
        adjusted_p_value,
        alpha: cfg.alpha,
        elapsed_ms: 0,
        passed,
        reliability_bins,
        draws: canonical_draws,
    })
}

/// Runs binary-prediction Bayes-factor calibration SBC (Modrák, Stroppel & Bürkner,
/// arXiv:2508.11814) against a generic data generator and `(log Z_0, log Z_1)` estimator.
///
/// For each replication `i = 0..cfg.n_sims`:
/// 1. Draws `M_i ~ Bernoulli(cfg.prior_prob_m1)` deterministically from `Philox-4x32-10`;
/// 2. Simulates `y_i ~ p(y | M_i)` via `simulate_data(is_m1, &mut rng)`;
/// 3. Evaluates `(log_z0, log_z1) = eval_log_z(&y_i)` and computes
///    `p_1(y_i) = sigmoid(logit(pi_1) + log_z1 - log_z0)`;
/// 4. Tests calibration of `M` against `p_1(y)` via [`evaluate_bayes_factor_calibration`].
///
/// # Errors
/// Returns an error string if `cfg` is invalid or if every simulation replication fails.
pub fn run_bayes_factor_sbc<Y, Sim, Eval>(
    model_0_name: &str,
    model_1_name: &str,
    cfg: &BayesFactorSbcConfig,
    mut simulate_data: Sim,
    mut eval_log_z: Eval,
) -> Result<BayesFactorSbcReport, String>
where
    Sim: FnMut(bool, &mut Substream) -> Result<Y, String>,
    Eval: FnMut(&Y) -> Result<(f64, f64), String>,
{
    validate_bf_sbc_config(cfg)?;
    let started = Instant::now();

    let mut draws = Vec::with_capacity(cfg.n_sims);
    let mut n_failed_sims = 0usize;
    let mut last_error: Option<String> = None;

    for sim_idx in 0..cfg.n_sims {
        let mut sim_rng = Substream::new(cfg.seed, PhaseDomain::Resampling, 1, sim_idx as u64);
        let is_m1 = sim_rng.uniform_f64_half_open() < cfg.prior_prob_m1;
        let data_seed = sim_rng.next_u64();
        let mut data_rng = Substream::new(data_seed, PhaseDomain::Production, 0, 0);

        let y = match simulate_data(is_m1, &mut data_rng) {
            Ok(data) => data,
            Err(msg) => {
                n_failed_sims += 1;
                last_error = Some(format!("sim {sim_idx} data simulation failed: {msg}"));
                continue;
            }
        };

        let (log_z0, log_z1) = match eval_log_z(&y) {
            Ok((z0, z1)) if z0.is_finite() && z1.is_finite() => (z0, z1),
            Ok((z0, z1)) => {
                n_failed_sims += 1;
                last_error = Some(format!(
                    "sim {sim_idx} returned non-finite marginal log-likelihoods ({z0}, {z1})"
                ));
                continue;
            }
            Err(msg) => {
                n_failed_sims += 1;
                last_error = Some(format!("sim {sim_idx} log Z evaluation failed: {msg}"));
                continue;
            }
        };

        draws.push(BayesFactorSimDraw::from_log_z(
            is_m1,
            log_z0,
            log_z1,
            cfg.prior_prob_m1,
        ));
    }

    if draws.is_empty() {
        let detail = last_error.unwrap_or_else(|| "unknown error".to_owned());
        return Err(format!(
            "all {} Bayes-factor SBC simulations failed: {detail}",
            cfg.n_sims
        ));
    }

    let mut report = evaluate_bayes_factor_calibration(model_0_name, model_1_name, &draws, cfg)?;
    report.n_sims = cfg.n_sims;
    report.n_failed_sims = n_failed_sims;
    report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    report.passed = n_failed_sims == 0 && report.passed;
    Ok(report)
}

/// Runs binary-prediction Bayes-factor calibration SBC using two Numenomics PPL models
/// for forward prior-predictive simulation (`PriorPredictive`) paired with a caller-supplied
/// `(log Z_0, log Z_1)` estimator (e.g., Pass 3/4 exact marginal, bridge sampling, or
/// importance sampling).
///
/// # Errors
/// Returns an error string if `cfg` is invalid, either model is not prior-simulable,
/// or every simulation replication fails.
pub fn run_bayes_factor_sbc_with_models<Eval>(
    model_0: &Model,
    model_1: &Model,
    template_data: &BoundData,
    cfg: &BayesFactorSbcConfig,
    eval_log_z: Eval,
) -> Result<BayesFactorSbcReport, String>
where
    Eval: FnMut(&BoundData) -> Result<(f64, f64), String>,
{
    validate_bf_sbc_config(cfg)?;
    check_simulable(model_0, SbcMode::Prior)?;
    check_simulable(model_1, SbcMode::Prior)?;

    let template_ref = bound_to_ref_data(template_data);
    run_bayes_factor_sbc(
        &model_0.name,
        &model_1.name,
        cfg,
        |is_m1, rng| {
            let model = if is_m1 { model_1 } else { model_0 };
            let seed = rng.next_u64();
            let pp = PriorPredictive::sample_counted(model, &template_ref, seed)
                .map_err(|msg| format!("prior predictive failed for `{}`: {msg}", model.name))?
                .0;
            let (sim_bound, _) = build_sim_data(model, template_data, &template_ref, &pp.y_sim);
            Ok(sim_bound)
        },
        eval_log_z,
    )
}

/// Zero-boilerplate binary-prediction Bayes-factor calibration SBC for two compiled
/// Numenomics PPL models whose latent parameters are completely marginalized by the
/// certified Pass 3/4 pass stack (`reduced_dim == 0`).
///
/// Compiles both models with certificates verified, simulates `y ~ p(y | M)` via
/// `PriorPredictive`, evaluates exact certified marginal `log Z_0(y)` and `log Z_1(y)`
/// through [`ReducedPosterior::eval_value`], and runs the full binary calibration check.
///
/// For models with surviving uneliminated parameters (`reduced_dim > 0`), call
/// [`run_bayes_factor_sbc_with_models`] with an approximate `log Z` estimator.
///
/// # Errors
/// Returns an error string if `cfg` is invalid, compilation or certificate verification
/// fails, either model does not reduce to `reduced_dim == 0`, or every simulation fails.
pub fn run_bayes_factor_sbc_models(
    model_0: &Model,
    model_1: &Model,
    template_data: &BoundData,
    cfg: &BayesFactorSbcConfig,
) -> Result<BayesFactorSbcReport, String> {
    validate_bf_sbc_config(cfg)?;
    let options = CompileOptions {
        optimize: cfg.optimize_level,
        certified: true,
        ..CompileOptions::default()
    };
    let plan_0 = compile_plan_for_data(model_0, options, Some(template_data)).map_err(|e| {
        format!(
            "Bayes-factor SBC compile_plan for `{}` failed: {e}",
            model_0.name
        )
    })?;
    let plan_1 = compile_plan_for_data(model_1, options, Some(template_data)).map_err(|e| {
        format!(
            "Bayes-factor SBC compile_plan for `{}` failed: {e}",
            model_1.name
        )
    })?;
    verify_plan_certificates(&plan_0)?;
    verify_plan_certificates(&plan_1)?;

    for (model, plan) in [(model_0, &plan_0), (model_1, &plan_1)] {
        let reduced_dim = count_state_coords(
            &plan.post_constrained.state_vars,
            &plan.model,
            &template_data.dim_sizes,
        );
        if reduced_dim != 0 {
            return Err(format!(
                "model `{}` has reduced_dim={reduced_dim} after Pass 3/4 (exact marginal log Z \
                 requires reduced_dim == 0); use `run_bayes_factor_sbc_with_models` with a \
                 log Z estimator instead",
                model.name
            ));
        }
    }

    let mut scratch_0 = ReducedScratch::default();
    let mut scratch_1 = ReducedScratch::default();
    run_bayes_factor_sbc_with_models(model_0, model_1, template_data, cfg, |sim_bound| {
        let z0 = eval_exact_marginal_log_z(&plan_0, sim_bound, &mut scratch_0)?;
        let z1 = eval_exact_marginal_log_z(&plan_1, sim_bound, &mut scratch_1)?;
        Ok((z0, z1))
    })
}

fn eval_exact_marginal_log_z(
    plan: &CompiledPlan,
    data: &BoundData,
    scratch: &mut ReducedScratch,
) -> Result<f64, String> {
    let posterior = ReducedPosterior::bind(plan.clone(), data).map_err(|e| {
        format!(
            "ReducedPosterior::bind failed for `{}`: {e}",
            plan.model.name
        )
    })?;
    match posterior.eval_value(&[], scratch) {
        Outcome::Finite(v) => Ok(v),
        Outcome::OutsideSupport => Err(format!(
            "exact marginal log Z evaluated outside support for `{}`",
            plan.model.name
        )),
        Outcome::Fault { kind, message, .. } => Err(format!(
            "exact marginal log Z fault ({kind}) for `{}`: {message}",
            plan.model.name
        )),
    }
}

fn validate_bf_sbc_config(cfg: &BayesFactorSbcConfig) -> Result<(), String> {
    if cfg.n_sims == 0 {
        return Err("BayesFactorSbcConfig requires n_sims >= 1".to_owned());
    }
    if !(cfg.prior_prob_m1.is_finite() && cfg.prior_prob_m1 > 0.0 && cfg.prior_prob_m1 < 1.0) {
        return Err(format!(
            "BayesFactorSbcConfig requires prior_prob_m1 strictly in (0, 1), got {}",
            cfg.prior_prob_m1
        ));
    }
    if !(cfg.alpha.is_finite() && cfg.alpha > 0.0 && cfg.alpha < 1.0) {
        return Err(format!(
            "BayesFactorSbcConfig requires alpha strictly in (0, 1), got {}",
            cfg.alpha
        ));
    }
    if cfg.n_reliability_bins == 0 {
        return Err("BayesFactorSbcConfig requires n_reliability_bins >= 1".to_owned());
    }
    if cfg.optimize_level > 6 {
        return Err(format!(
            "BayesFactorSbcConfig optimize_level must be in 0..=6, got {}",
            cfg.optimize_level
        ));
    }
    Ok(())
}

#[inline]
fn prior_log_odds(prior_prob_m1: f64) -> f64 {
    prior_prob_m1.ln() - (1.0 - prior_prob_m1).ln()
}

/// Computes `(z, two_sided_p, is_active)` for a mean-zero sum `numerator` with exact
/// conditional variance `variance`.
///
/// Only treats exact zero variance (`!(variance > 0.0) || !(variance.sqrt() > 0.0)`) as
/// degenerate so small strictly positive variances (e.g. Spiegelhalter near `p = 0.5`)
/// compute `z = numerator / sqrt(variance)` accurately without spurious `+/-inf`.
fn standardized_normal_test(numerator: f64, variance: f64) -> (f64, f64, bool) {
    let sd = if variance > 0.0 { variance.sqrt() } else { 0.0 };
    if sd > 0.0 && sd.is_finite() {
        let z = numerator / sd;
        let p = erfc(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0);
        (z, p, true)
    } else if numerator.abs() > 0.0 {
        (numerator.signum() * f64::INFINITY, 0.0, true)
    } else {
        (0.0, 1.0, false)
    }
}

/// Exact two-sided p-value `min(1, 2 * min(P(K <= k_obs), P(K >= k_obs)))` for
/// `K = sum_i Bernoulli(probs[i])` via sliding-window Poisson-Binomial DP.
fn exact_poisson_binomial_two_sided_p(probs: &[f64], k_obs: usize) -> f64 {
    const PRUNE_TOL: f64 = 1e-300;
    let mut offset = 0usize;
    let mut pmf = vec![1.0_f64];

    for &p1 in probs {
        let p = p1.clamp(0.0, 1.0);
        if p <= 0.0 {
            continue;
        }
        if p >= 1.0 {
            offset += 1;
            continue;
        }
        let q = 1.0 - p;
        pmf.push(0.0);
        for idx in (1..pmf.len()).rev() {
            pmf[idx] = pmf[idx] * q + pmf[idx - 1] * p;
        }
        pmf[0] *= q;

        while pmf.len() > 1 && pmf[0] < PRUNE_TOL {
            pmf.remove(0);
            offset += 1;
        }
        while pmf.len() > 1 && *pmf.last().unwrap_or(&1.0) < PRUNE_TOL {
            pmf.pop();
        }
    }

    let mut lower = 0.0_f64;
    let mut upper = 0.0_f64;
    for (idx, &prob) in pmf.iter().enumerate() {
        let k = offset + idx;
        if k <= k_obs {
            lower += prob;
        }
        if k >= k_obs {
            upper += prob;
        }
    }
    (2.0 * lower.min(upper)).clamp(0.0, 1.0)
}

/// Exact Phipson-Smyth conditional Monte Carlo two-sided p-value for Spiegelhalter's
/// statistic `T = sum_i (M_i - p_i)(1 - 2 p_i)` in sparse low-effective-variance regimes.
fn spiegelhalter_conditional_mc_p(probs: &[f64], obs_abs_stat: f64, seed: u64) -> f64 {
    const N_MC: usize = 2_000;
    let mut rng = Substream::new(seed, PhaseDomain::Production, 3, 0);
    let tol = 1e-12 * obs_abs_stat.max(1.0);
    let mut ge_count = 0usize;
    for _ in 0..N_MC {
        let mut stat = 0.0_f64;
        for &p1 in probs {
            let m = if rng.uniform_f64_half_open() < p1 {
                1.0
            } else {
                0.0
            };
            stat += (m - p1) * (1.0 - 2.0 * p1);
        }
        if stat.abs() >= obs_abs_stat - tol {
            ge_count += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    ((ge_count + 1) as f64 / (N_MC + 1) as f64).clamp(0.0, 1.0)
}

/// Fits Cox (1958) logistic recalibration `logit P(M=1 | eta) = alpha + beta * eta` in
/// standardized coordinates `z_i = (eta_i - mean_eta) / scale` (`|z_i| <= 1`) via damped
/// Newton-Raphson with trust-region step cap and monotone backtracking ascent.
///
/// Compares the null `(0, 1)` against the intercept-only model `(logit(mean(M)), 0)` for
/// initialization so optimization never stalls on extreme logits and never finishes worse
/// than the intercept-only model.
///
/// Returns `(alpha_hat, beta_hat, lrt_stat, lrt_p, converged, is_defined)`.
#[allow(clippy::too_many_lines)]
fn fit_cox_recalibration(
    etas: &[f64],
    draws: &[BayesFactorSimDraw],
) -> (f64, f64, f64, f64, bool, bool) {
    let n_draws = draws.len();
    if n_draws == 0 {
        return (0.0, 1.0, 0.0, 1.0, false, false);
    }
    #[allow(clippy::cast_precision_loss)]
    let n_f = n_draws as f64;
    let mean_eta = etas.iter().sum::<f64>() / n_f;
    let max_abs_dev = etas
        .iter()
        .map(|&e| (e - mean_eta).abs())
        .fold(0.0_f64, f64::max);

    let log_lik_raw = |alpha: f64, beta: f64| -> f64 {
        let mut ll = 0.0_f64;
        for (&eta, draw) in etas.iter().zip(draws) {
            let lin_pred = alpha + beta * eta;
            ll -= if draw.true_model_is_m1 {
                softplus(-lin_pred)
            } else {
                softplus(lin_pred)
            };
        }
        ll
    };

    let ll_null = log_lik_raw(0.0, 1.0);
    let sum_m = draws.iter().filter(|d| d.true_model_is_m1).count();

    // Constant-predictor edge case (e.g. identical models with log_bf == 0): check directly
    // against `first_eta` so 1-ULP rounding in `sum(etas) / N` (e.g. N = 500, p = 0.25) never
    // tricks a constant predictor into a 2-df fit.
    let first_eta = etas[0];
    let is_constant = etas.iter().all(|&e| (e - first_eta).abs() <= 0.0) || max_abs_dev <= 0.0;
    if is_constant {
        let (alpha_hat, ll_mle) = if sum_m == 0 {
            (-40.0 - first_eta, 0.0)
        } else if sum_m == n_draws {
            (40.0 - first_eta, 0.0)
        } else {
            #[allow(clippy::cast_precision_loss)]
            let emp = sum_m as f64 / n_f;
            let a_hat = emp.ln() - (1.0 - emp).ln() - first_eta;
            (a_hat, log_lik_raw(a_hat, 1.0))
        };
        let lrt = (2.0 * (ll_mle - ll_null)).max(0.0);
        let p_val = gamma_q(0.5, 0.5 * lrt).clamp(0.0, 1.0);
        return (alpha_hat, 1.0, lrt, p_val, true, true);
    }

    // Standardize `z_i = (eta_i - mean_eta) / max_abs_dev` so `|z_i| <= 1` and the Hessian
    // is scale-invariant for both extreme (`+/-1000`) and tiny (`+/-1e-8`) predictors.
    let scale = max_abs_dev;
    let zs: Vec<f64> = etas.iter().map(|&e| (e - mean_eta) / scale).collect();
    let log_lik_std = |a_std: f64, b_std: f64| -> f64 {
        let mut ll = 0.0_f64;
        for (&z_i, draw) in zs.iter().zip(draws) {
            let lin_pred = a_std + b_std * z_i;
            ll -= if draw.true_model_is_m1 {
                softplus(-lin_pred)
            } else {
                softplus(lin_pred)
            };
        }
        ll
    };

    // Intercept-only baseline `(logit(emp), 0)` in standardized coordinates.
    let a_int = if sum_m == 0 {
        -35.0
    } else if sum_m == n_draws {
        35.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let emp = sum_m as f64 / n_f;
        emp.ln() - (1.0 - emp).ln()
    };
    let ll_int = log_lik_std(a_int, 0.0);

    // Start from whichever of null `(mean_eta, scale)` or intercept-only `(a_int, 0)` has
    // higher log-likelihood so optimization never starts trapped in a flat saturated region.
    let (mut a_std, mut b_std, mut ll_curr) = if ll_int > ll_null {
        (a_int, 0.0, ll_int)
    } else {
        (mean_eta, scale, ll_null)
    };

    let grad_tol = 1e-7 * n_f.max(1.0);
    let mut converged = false;

    for _ in 0..80 {
        let mut g0 = 0.0_f64;
        let mut g1 = 0.0_f64;
        let mut h00 = 0.0_f64;
        let mut h01 = 0.0_f64;
        let mut h11 = 0.0_f64;

        for (&z_i, draw) in zs.iter().zip(draws) {
            let lin_pred = a_std + b_std * z_i;
            let q1 = sigmoid(lin_pred);
            let q0 = sigmoid(-lin_pred);
            let obs = if draw.true_model_is_m1 { 1.0 } else { 0.0 };
            let resid = obs - q1;
            let weight = q1 * q0;
            g0 += resid;
            g1 += resid * z_i;
            h00 += weight;
            h01 += weight * z_i;
            h11 += weight * z_i * z_i;
        }

        let grad_inf = g0.abs().max(g1.abs());
        if grad_inf <= grad_tol || ll_curr >= -1e-12 {
            converged = true;
            break;
        }

        // Solve `(H + ridge * I) delta = g` with Levenberg-Marquardt damping for stability.
        let mut step_dir: Option<(f64, f64)> = None;
        for ridge in [0.0_f64, 1e-12, 1e-9, 1e-6, 1e-3, 1.0] {
            let d00 = h00 + ridge;
            let d11 = h11 + ridge;
            let det = d00 * d11 - h01 * h01;
            if det <= 1e-24 {
                continue;
            }
            let mut da = (d11 * g0 - h01 * g1) / det;
            let mut db = (-h01 * g0 + d00 * g1) / det;
            if !(da.is_finite() && db.is_finite()) {
                continue;
            }
            // Trust-region cap on a single standardized step (no artificial box clamp on `(a, b)`).
            let max_step = da.abs().max(db.abs());
            if max_step > 20.0 {
                let shrink = 20.0 / max_step;
                da *= shrink;
                db *= shrink;
            }
            if g0 * da + g1 * db > 0.0 {
                step_dir = Some((da, db));
                break;
            }
        }
        let Some((da, db)) = step_dir else {
            break;
        };

        let mut step = 1.0_f64;
        let mut improved = false;
        for _ in 0..30 {
            let next_a = a_std + step * da;
            let next_b = b_std + step * db;
            let ll_next = log_lik_std(next_a, next_b);
            if ll_next.is_finite() && ll_next >= ll_curr - 1e-14 {
                a_std = next_a;
                b_std = next_b;
                ll_curr = ll_next;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
        if (step * da.abs()).max(step * db.abs()) < 1e-10 {
            converged = grad_inf <= 1e-4 * n_f.max(1.0) || ll_curr >= -1e-10;
            break;
        }
    }

    // Guarantee we never finish worse than the intercept-only model or null.
    if ll_int > ll_curr {
        a_std = a_int;
        b_std = 0.0;
        ll_curr = ll_int;
    }

    if !(a_std.is_finite() && b_std.is_finite() && ll_curr.is_finite()) {
        return (0.0, 1.0, 0.0, 1.0, false, true);
    }

    let raw_beta = b_std / scale;
    let beta_hat = if raw_beta.is_finite() {
        raw_beta
    } else {
        raw_beta.signum() * f64::MAX
    };
    let raw_alpha = a_std - beta_hat * mean_eta;
    let alpha_hat = if raw_alpha.is_finite() {
        raw_alpha
    } else {
        raw_alpha.signum() * f64::MAX
    };

    let lrt = (2.0 * (ll_curr - ll_null)).max(0.0);
    let p_val = gamma_q(1.0, 0.5 * lrt).clamp(0.0, 1.0);
    (alpha_hat, beta_hat, lrt, p_val, converged, true)
}

fn merge_sparse_bin_ranges(
    ranges: &mut Vec<(usize, usize)>,
    order: &[usize],
    vars: &[f64],
    min_bin_var: f64,
) {
    let mut range_vars: Vec<f64> = ranges
        .iter()
        .map(|&(s, e)| order[s..e].iter().map(|&idx| vars[idx]).sum::<f64>())
        .collect();
    while ranges.len() > 1 {
        let Some((min_idx, &min_v)) = range_vars
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
        else {
            break;
        };
        if min_v >= min_bin_var {
            break;
        }
        let merge_left = if min_idx == 0 {
            false
        } else if min_idx + 1 == ranges.len() {
            true
        } else {
            range_vars[min_idx - 1] <= range_vars[min_idx + 1]
        };
        if merge_left {
            ranges[min_idx - 1].1 = ranges[min_idx].1;
            range_vars[min_idx - 1] += range_vars[min_idx];
            ranges.remove(min_idx);
            range_vars.remove(min_idx);
        } else {
            ranges[min_idx].1 = ranges[min_idx + 1].1;
            range_vars[min_idx] += range_vars[min_idx + 1];
            ranges.remove(min_idx + 1);
            range_vars.remove(min_idx + 1);
        }
    }
}

/// Groups identical predicted probabilities into atomic runs and packs them into up to
/// `n_bins` quantile ranges without ever splitting tied probabilities across bins.
fn pack_tie_preserving_quantile_ranges(
    order: &[usize],
    probs: &[f64],
    n_bins: usize,
) -> Vec<(usize, usize)> {
    let n = order.len();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start = 0usize;
    while run_start < n {
        let p_bits = probs[order[run_start]].to_bits();
        let mut run_end = run_start + 1;
        while run_end < n && probs[order[run_end]].to_bits() == p_bits {
            run_end += 1;
        }
        runs.push((run_start, run_end));
        run_start = run_end;
    }

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_bins.min(runs.len()));
    let mut cur_start = 0usize;
    let mut cur_end = 0usize;
    let mut target_idx = 1usize;
    for (r_start, r_end) in runs {
        if cur_end == cur_start {
            cur_start = r_start;
        }
        cur_end = r_end;
        let target_end = (target_idx * n) / n_bins;
        if cur_end >= target_end && target_idx < n_bins {
            ranges.push((cur_start, cur_end));
            cur_start = cur_end;
            while target_idx < n_bins && (target_idx * n) / n_bins <= cur_end {
                target_idx += 1;
            }
        }
    }
    if cur_end > cur_start {
        ranges.push((cur_start, cur_end));
    }
    ranges
}

fn compute_reliability_bins(
    draws: &[BayesFactorSimDraw],
    probs: &[f64],
    vars: &[f64],
    target_bins: usize,
    min_bin_var: f64,
) -> (Vec<ReliabilityBin>, f64, f64, usize, f64) {
    let n = draws.len();
    let max_bins = (n / 10).max(1);
    let n_bins = target_bins.clamp(1, max_bins);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| probs[a].total_cmp(&probs[b]).then_with(|| a.cmp(&b)));

    let mut ranges = pack_tie_preserving_quantile_ranges(&order, probs, n_bins);

    let total_var: f64 = vars.iter().sum();

    // When overall variance supports at least one asymptotic bin (`total_var >= min_bin_var`),
    // merge contiguous under-supported bins into their lower-variance neighbor so every bin
    // entering the asymptotic chi-squared test satisfies Cochran's `expected_var >= min_bin_var`.
    if total_var >= min_bin_var {
        merge_sparse_bin_ranges(&mut ranges, &order, vars, min_bin_var);
    }

    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f64;
    let mut bins = Vec::with_capacity(ranges.len());
    let mut ece = 0.0_f64;
    let mut chi2 = 0.0_f64;
    let mut active_df = 0usize;

    for (start, end) in ranges {
        let slice = &order[start..end];
        let count = slice.len();
        #[allow(clippy::cast_precision_loss)]
        let count_f = count as f64;

        let min_predicted = probs[slice[0]];
        let max_predicted = probs[slice[count - 1]];
        let mut sum_p = 0.0_f64;
        let mut sum_m = 0.0_f64;
        let mut expected_var = 0.0_f64;

        for &idx in slice {
            let p1 = probs[idx];
            let m = if draws[idx].true_model_is_m1 {
                1.0
            } else {
                0.0
            };
            sum_p += p1;
            sum_m += m;
            expected_var += vars[idx];
        }

        let mean_predicted = sum_p / count_f;
        let empirical_rate = sum_m / count_f;
        ece += (count_f / n_f) * (empirical_rate - mean_predicted).abs();

        let sum_res = sum_m - sum_p;
        let sd = if expected_var > 0.0 {
            expected_var.sqrt()
        } else {
            0.0
        };
        let z_score = if sd > 0.0 && sd.is_finite() {
            let z = sum_res / sd;
            if expected_var >= min_bin_var {
                chi2 += z * z;
                active_df += 1;
            }
            z
        } else if sum_res.abs() > 0.0 {
            chi2 = f64::INFINITY;
            active_df += 1;
            sum_res.signum() * f64::INFINITY
        } else {
            0.0
        };

        bins.push(ReliabilityBin {
            count,
            min_predicted,
            max_predicted,
            mean_predicted,
            empirical_rate,
            expected_var,
            z_score,
        });
    }

    let reliability_p = if active_df == 0 {
        1.0
    } else if !chi2.is_finite() {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        gamma_q(0.5 * active_df as f64, 0.5 * chi2).clamp(0.0, 1.0)
    };

    (bins, ece, chi2, active_df, reliability_p)
}

/// Randomized-PIT SBC `log_gamma` for binary predictions `M_i ~ Bernoulli(p_i)`
/// (Modrák, Stroppel & Bürkner, arXiv:2508.11814).
fn compute_binary_pit_log_gamma(draws: &[BayesFactorSimDraw], probs: &[f64], seed: u64) -> f64 {
    const PIT_MAX_RANK: usize = 100;
    let mut rng = Substream::new(seed, PhaseDomain::Production, 2, 0);
    #[allow(clippy::cast_precision_loss)]
    let scale = (PIT_MAX_RANK + 1) as f64;
    let mut ranks = Vec::with_capacity(draws.len());
    for (d, &p1) in draws.iter().zip(probs) {
        let u_tie = rng.uniform_f64_half_open();
        let pit = if d.true_model_is_m1 {
            (1.0 - p1) + u_tie * p1
        } else {
            u_tie * (1.0 - p1)
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rank = (pit.clamp(0.0, 1.0) * scale).floor() as usize;
        ranks.push(rank.min(PIT_MAX_RANK));
    }
    evaluate_sbc_ranks("model_indicator_pit", &ranks, PIT_MAX_RANK, -6.0).log_gamma
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The posterior fit that supplies `theta*` runs on the root seed itself.
    #[test]
    fn no_simulation_reuses_the_seed_of_the_baseline_fit() {
        for root in [0, 1, 42, u64::MAX] {
            let seeds: Vec<u64> = (0..500)
                .map(|idx| SimSeeds::new(root, idx))
                .flat_map(|s| [s.data, s.sampler, s.ties])
                .collect();
            let distinct: BTreeSet<u64> = seeds.iter().copied().collect();
            assert_eq!(distinct.len(), seeds.len());
            assert!(!distinct.contains(&root));
        }
    }

    #[test]
    fn verify_plan_certificates_includes_pass1_alone_and_with_pass4() {
        let pass1_only = numenomics_syntax::compile_source(
            r"
model pass1_only(y: real) {
    x ~ normal(0, 1)
    observe y ~ normal(log(1 + exp(x)), 1)
}
",
            &numenomics_syntax::ModuleRegistry::new(),
            None,
        )
        .expect("compile pass1_only");
        let plan1 = numenomics_passes::compile_plan(&pass1_only, CompileOptions::default())
            .expect("compile plan1");
        assert_eq!(plan1.fp_stabilizations.len(), 1);
        assert_eq!(verify_plan_certificates(&plan1).expect("replay pass1"), 1);

        let composed = numenomics_syntax::compile_source(
            r"
model pass1_and_4[G](y: real[G], z: real) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    raw ~ normal(0, 1)
    plate g in G {
        alpha[g] ~ normal(mu, tau)
        observe y[g] ~ normal(alpha[g], 1)
    }
    observe z ~ normal(log(1 + exp(raw)), 1)
}
",
            &numenomics_syntax::ModuleRegistry::new(),
            None,
        )
        .expect("compile composed");
        let plan2 = numenomics_passes::compile_plan(&composed, CompileOptions::default())
            .expect("compile plan2");
        assert_eq!(plan2.fp_stabilizations.len(), 1);
        assert_eq!(plan2.eliminations.len(), 1);
        assert_eq!(
            verify_plan_certificates(&plan2).expect("replay composed"),
            2
        );
    }

    #[test]
    fn bayes_factor_sbc_rejects_invalid_config_and_inputs() {
        let base = BayesFactorSbcConfig::default();
        let draw = BayesFactorSimDraw::from_log_bf(true, 0.25, 0.5);

        let bad_configs = [
            BayesFactorSbcConfig {
                n_sims: 0,
                ..base.clone()
            },
            BayesFactorSbcConfig {
                prior_prob_m1: 0.0,
                ..base.clone()
            },
            BayesFactorSbcConfig {
                prior_prob_m1: 1.0,
                ..base.clone()
            },
            BayesFactorSbcConfig {
                prior_prob_m1: f64::NAN,
                ..base.clone()
            },
            BayesFactorSbcConfig {
                alpha: 0.0,
                ..base.clone()
            },
            BayesFactorSbcConfig {
                alpha: 1.0,
                ..base.clone()
            },
            BayesFactorSbcConfig {
                n_reliability_bins: 0,
                ..base.clone()
            },
            BayesFactorSbcConfig {
                optimize_level: 7,
                ..base.clone()
            },
        ];
        for cfg in &bad_configs {
            assert!(
                evaluate_bayes_factor_calibration("m0", "m1", &[draw], cfg).is_err(),
                "expected invalid config to error: {cfg:?}"
            );
        }
        assert!(evaluate_bayes_factor_calibration("m0", "m1", &[], &base).is_err());

        let nan_draw = BayesFactorSimDraw::from_log_bf(false, f64::NAN, 0.5);
        assert!(evaluate_bayes_factor_calibration("m0", "m1", &[nan_draw], &base).is_err());
    }

    #[test]
    fn bayes_factor_sbc_handles_constant_and_extreme_logits() {
        let cfg = BayesFactorSbcConfig {
            n_sims: 200,
            seed: 17,
            ..BayesFactorSbcConfig::default()
        };
        // Identical models: log_bf_10 == 0 everywhere, constant p1 = 0.5.
        let report_const = run_bayes_factor_sbc(
            "same_0",
            "same_1",
            &cfg,
            |_is_m1, _rng| Ok(()),
            |()| Ok((0.0, 0.0)),
        )
        .expect("identical models should evaluate cleanly");
        assert!(report_const.passed, "{}", report_const.to_text());
        assert!(report_const.calibration_slope.is_finite());
        assert!(report_const.cox_lrt_stat.is_finite());
        assert!(report_const.log_loss.is_finite());
        assert!(report_const.expected_log_loss.is_finite());

        // Extreme completely separable logits (+/- 1000) must stay finite without NaN.
        let report_sep = run_bayes_factor_sbc(
            "sep_0",
            "sep_1",
            &cfg,
            |is_m1, _rng| Ok(is_m1),
            |&is_m1| Ok(if is_m1 { (0.0, 1000.0) } else { (1000.0, 0.0) }),
        )
        .expect("separable models should evaluate cleanly");
        assert!(report_sep.passed, "{}", report_sep.to_text());
        assert!(report_sep.log_loss < 1e-12);
        assert!(report_sep.brier_score < 1e-12);
    }

    #[test]
    fn bayes_factor_sbc_detects_zero_mean_overconfidence_and_underconfidence() {
        // M0: y ~ N(-0.7, 1), M1: y ~ N(+0.7, 1) -> exact log BF_10 = 1.4 * y (symmetric around 0).
        let cfg = BayesFactorSbcConfig {
            n_sims: 500,
            seed: 123,
            ..BayesFactorSbcConfig::default()
        };
        let sim = |is_m1: bool, rng: &mut Substream| -> Result<f64, String> {
            let mu = if is_m1 { 0.7 } else { -0.7 };
            Ok(mu + rng.normal_f64())
        };

        // True scale = 1.0 passes.
        let exact = run_bayes_factor_sbc("m0", "m1", &cfg, sim, |&y| Ok((0.0, 1.4 * y)))
            .expect("exact symmetric normal");
        assert!(exact.passed, "{}", exact.to_text());

        // Overconfident (2.5x log BF): zero mean bias, yet Spiegelhalter & Cox strongly reject!
        let over = run_bayes_factor_sbc("m0", "m1", &cfg, sim, |&y| Ok((0.0, 2.5 * 1.4 * y)))
            .expect("overconfident");
        assert!(!over.passed, "overconfident must fail:\n{}", over.to_text());
        assert!(
            over.spiegelhalter_z > 3.5 && over.spiegelhalter_p < 1e-3,
            "expected positive Spiegelhalter z for overconfidence:\n{}",
            over.to_text()
        );
        assert!(
            over.calibration_slope < 0.6,
            "expected calibration_slope < 0.6, got {}",
            over.calibration_slope
        );

        // Underconfident (0.25x log BF): zero mean bias, yet Spiegelhalter & Cox strongly reject!
        let under = run_bayes_factor_sbc("m0", "m1", &cfg, sim, |&y| Ok((0.0, 0.25 * 1.4 * y)))
            .expect("underconfident");
        assert!(
            !under.passed,
            "underconfident must fail:\n{}",
            under.to_text()
        );
        assert!(
            under.spiegelhalter_z < -3.5 && under.spiegelhalter_p < 1e-3,
            "expected negative Spiegelhalter z for underconfidence:\n{}",
            under.to_text()
        );
        assert!(
            under.calibration_slope > 2.0,
            "expected calibration_slope > 2.0, got {}",
            under.calibration_slope
        );

        // Determinism and serde round-trip.
        let exact_again = run_bayes_factor_sbc("m0", "m1", &cfg, sim, |&y| Ok((0.0, 1.4 * y)))
            .expect("repeat exact");
        assert_eq!(exact.draws, exact_again.draws);
        assert_eq!(exact.mean_calibration_z, exact_again.mean_calibration_z);
        assert_eq!(exact.adjusted_p_value, exact_again.adjusted_p_value);
        let json = serde_json::to_string(&exact).expect("serialize report");
        let parsed: BayesFactorSbcReport = serde_json::from_str(&json).expect("deserialize report");
        assert_eq!(exact, parsed);
    }

    #[test]
    fn bayes_factor_sbc_p1_small_positive_spiegelhalter_variance_is_not_infinite() {
        // Astra R1 P1 #1 counterexample: p = 0.5000000001, N = 500, 251 successes.
        // True Spiegelhalter variance is ~5e-18 (> 0), numerator ~ -2e-10, true z ~ -0.08944.
        let p_target = 0.500_000_000_1_f64;
        let log_bf = p_target.ln() - (1.0 - p_target).ln();
        let draws: Vec<BayesFactorSimDraw> = (0..500)
            .map(|i| BayesFactorSimDraw::from_log_bf(i < 251, log_bf, 0.5))
            .collect();
        let cfg = BayesFactorSbcConfig {
            n_sims: 500,
            prior_prob_m1: 0.5,
            alpha: 0.01,
            ..BayesFactorSbcConfig::default()
        };
        let report = evaluate_bayes_factor_calibration("m0", "m1", &draws, &cfg)
            .expect("small positive Spiegelhalter variance");
        assert!(
            report.spiegelhalter_z.is_finite() && (report.spiegelhalter_z - (-0.0894)).abs() < 0.01,
            "expected spiegelhalter_z ~= -0.0894, got {}:\n{}",
            report.spiegelhalter_z,
            report.to_text()
        );
        assert!(
            report.spiegelhalter_p > 0.9,
            "expected spiegelhalter_p > 0.9, got {}:\n{}",
            report.spiegelhalter_p,
            report.to_text()
        );
        assert!(report.passed, "{}", report.to_text());
    }

    #[test]
    fn bayes_factor_sbc_p1_sparse_regime_preserves_fwer() {
        // Astra R1 P1 #2 counterexample: N = 500, identical models, prior = 0.0002, 1 success.
        // Expected successes = 0.1; 1 success occurs 9.05% of the time under exact calibration
        // and must NOT falsely reject at alpha = 0.01.
        let cfg = BayesFactorSbcConfig {
            n_sims: 500,
            prior_prob_m1: 0.0002,
            seed: 42,
            alpha: 0.01,
            n_reliability_bins: 10,
            optimize_level: 6,
        };
        let draws: Vec<BayesFactorSimDraw> = (0..500)
            .map(|i| BayesFactorSimDraw::from_log_z(i == 0, 0.0, 0.0, cfg.prior_prob_m1))
            .collect();
        let single = evaluate_bayes_factor_calibration("same_0", "same_1", &draws, &cfg)
            .expect("sparse single-success evaluation");
        assert!(
            single.passed,
            "1 success at prior=0.0002, N=500 must NOT falsely reject:\n{}",
            single.to_text()
        );
        assert_eq!(single.reliability_df, 0);
        assert!(
            single.mean_calibration_p > 0.15,
            "expected exact Poisson-Binomial p ~= 0.1903, got {}",
            single.mean_calibration_p
        );

        // Empirical FWER check across 200 calibrated sparse runs at prior = 0.0002, alpha = 0.01.
        let mut false_rejects = 0usize;
        for seed in 1_u64..=200 {
            let run_cfg = BayesFactorSbcConfig {
                seed: seed * 997,
                ..cfg.clone()
            };
            let rep = run_bayes_factor_sbc(
                "same_0",
                "same_1",
                &run_cfg,
                |_is_m1, _rng| Ok(()),
                |()| Ok((0.0, 0.0)),
            )
            .expect("sparse calibrated run");
            if !rep.passed {
                false_rejects += 1;
            }
        }
        assert!(
            false_rejects <= 2,
            "expected sparse FWER <= 1% (<= 2/200 false rejects), got {false_rejects}/200"
        );

        // Heterogeneous sparse probabilities also stay calibrated via conditional MC Spiegelhalter.
        let hetero_draws: Vec<BayesFactorSimDraw> = (0..500)
            .map(|i| {
                let bf = if i % 2 == 0 { 0.0 } else { 0.5 };
                BayesFactorSimDraw::from_log_bf(i == 0, bf, 0.0002)
            })
            .collect();
        let hetero = evaluate_bayes_factor_calibration("h0", "h1", &hetero_draws, &cfg)
            .expect("heterogeneous sparse evaluation");
        assert!(hetero.passed, "{}", hetero.to_text());
        assert_eq!(hetero.reliability_df, 0);
    }

    #[test]
    fn bayes_factor_sbc_p2_scale_invariant_cox_recalibration_on_extreme_logits() {
        // Astra R1 P2 #3 counterexample: logits = [-1000, -1000, 1000, 1000], labels = [0, 1, 0, 1].
        // Exact optimum is (alpha, beta) = (0, 0) with LRT = 2 * (2000 - 4 ln 2) ~= 3994.4548.
        let draws = vec![
            BayesFactorSimDraw::from_log_bf(false, -1000.0, 0.5),
            BayesFactorSimDraw::from_log_bf(true, -1000.0, 0.5),
            BayesFactorSimDraw::from_log_bf(false, 1000.0, 0.5),
            BayesFactorSimDraw::from_log_bf(true, 1000.0, 0.5),
        ];
        let cfg = BayesFactorSbcConfig {
            n_sims: 4,
            prior_prob_m1: 0.5,
            alpha: 0.01,
            ..BayesFactorSbcConfig::default()
        };
        let report = evaluate_bayes_factor_calibration("m0", "m1", &draws, &cfg)
            .expect("extreme logits Cox recalibration");
        let expected_lrt = 2.0 * (2000.0 - 4.0 * LN_2);
        assert!(report.cox_converged, "{}", report.to_text());
        assert!(
            report.calibration_intercept.abs() < 1e-6 && report.calibration_slope.abs() < 1e-6,
            "expected (alpha, beta) ~= (0, 0), got ({}, {}):\n{}",
            report.calibration_intercept,
            report.calibration_slope,
            report.to_text()
        );
        assert!(
            (report.cox_lrt_stat - expected_lrt).abs() < 1e-2,
            "expected LRT ~= {expected_lrt:.4}, got {}:\n{}",
            report.cox_lrt_stat,
            report.to_text()
        );
        assert!(
            report.cox_lrt_p < 1e-100,
            "expected cox_lrt_p < 1e-100, got {}",
            report.cox_lrt_p
        );
        assert!(!report.passed, "{}", report.to_text());
    }

    #[test]
    fn bayes_factor_sbc_p2_validates_and_canonicalizes_precomputed_draws() {
        let cfg = BayesFactorSbcConfig {
            n_sims: 2,
            prior_prob_m1: 0.35,
            alpha: 0.01,
            ..BayesFactorSbcConfig::default()
        };

        // 1. Non-finite log_z0 must be rejected even if cached log_bf_10 looks finite.
        let bad_z0 = BayesFactorSimDraw {
            true_model_is_m1: false,
            log_z0: f64::NAN,
            log_z1: 1.0,
            log_bf_10: 1.0,
            posterior_prob_m1: 0.73,
        };
        assert!(
            evaluate_bayes_factor_calibration("m0", "m1", &[bad_z0], &cfg).is_err(),
            "non-finite log_z0 must error"
        );

        // 2. Non-finite log_z1 and overflowing log_z1 - log_z0 must be rejected.
        let bad_z1 = BayesFactorSimDraw {
            true_model_is_m1: true,
            log_z0: 0.0,
            log_z1: f64::INFINITY,
            log_bf_10: 0.0,
            posterior_prob_m1: 0.5,
        };
        assert!(evaluate_bayes_factor_calibration("m0", "m1", &[bad_z1], &cfg).is_err());

        let overflow_bf = BayesFactorSimDraw {
            true_model_is_m1: true,
            log_z0: -f64::MAX,
            log_z1: f64::MAX,
            log_bf_10: 0.0,
            posterior_prob_m1: 0.5,
        };
        assert!(evaluate_bayes_factor_calibration("m0", "m1", &[overflow_bf], &cfg).is_err());

        // 3. Mismatched cached log_bf_10 and posterior_prob_m1 are canonicalized from
        //    (log_z0, log_z1, cfg.prior_prob_m1).
        let tampered = vec![
            BayesFactorSimDraw {
                true_model_is_m1: true,
                log_z0: -10.0,
                log_z1: -8.0,
                log_bf_10: -999.0,
                posterior_prob_m1: 0.01,
            },
            BayesFactorSimDraw {
                true_model_is_m1: false,
                log_z0: -5.0,
                log_z1: -6.0,
                log_bf_10: 999.0,
                posterior_prob_m1: 0.99,
            },
        ];
        let report = evaluate_bayes_factor_calibration("m0", "m1", &tampered, &cfg)
            .expect("canonicalize tampered draws");
        let p0_expected = sigmoid(prior_log_odds(0.35) + 2.0);
        let p1_expected = sigmoid(prior_log_odds(0.35) - 1.0);
        assert!((report.draws[0].log_bf_10 - 2.0).abs() < 1e-12);
        assert!((report.draws[1].log_bf_10 - (-1.0)).abs() < 1e-12);
        assert!((report.draws[0].posterior_prob_m1 - p0_expected).abs() < 1e-12);
        assert!((report.draws[1].posterior_prob_m1 - p1_expected).abs() < 1e-12);
        assert!(
            (report.mean_predicted_m1 - f64::midpoint(p0_expected, p1_expected)).abs() < 1e-12,
            "diagnostics must use canonical probabilities, not stale cached values"
        );
    }

    #[test]
    fn bayes_factor_sbc_p1_exact_binomial_fwer_across_boundary_priors() {
        // Astra R2 P1 #2 exact finite-sample FWER check across all K = 0..=500 at N = 500,
        // alpha = 0.01, including the boundary regime p = 0.0102 (sum_var ~= 5.048).
        const N: usize = 500;
        let mut log_fact = Vec::with_capacity(N + 1);
        log_fact.push(0.0_f64);
        for k in 1..=N {
            #[allow(clippy::cast_precision_loss)]
            let next = log_fact[k - 1] + (k as f64).ln();
            log_fact.push(next);
        }

        for p_prior in [0.0002_f64, 0.0102, 0.05, 0.055, 0.1, 0.25, 0.5] {
            let cfg = BayesFactorSbcConfig {
                n_sims: N,
                prior_prob_m1: p_prior,
                seed: 42,
                alpha: 0.01,
                n_reliability_bins: 10,
                optimize_level: 6,
            };
            let ln_p = p_prior.ln();
            let ln_q = (1.0 - p_prior).ln();
            let mut exact_fwer = 0.0_f64;

            for k in 0..=N {
                #[allow(clippy::cast_precision_loss)]
                let log_pmf = log_fact[N] - log_fact[k] - log_fact[N - k]
                    + (k as f64) * ln_p
                    + ((N - k) as f64) * ln_q;
                let pmf = log_pmf.exp();
                if pmf < 1e-15 {
                    continue;
                }
                let draws: Vec<BayesFactorSimDraw> = (0..N)
                    .map(|i| BayesFactorSimDraw::from_log_z(i < k, 0.0, 0.0, p_prior))
                    .collect();
                let rep = evaluate_bayes_factor_calibration("same_0", "same_1", &draws, &cfg)
                    .expect("constant-p evaluation");
                if !rep.passed {
                    exact_fwer += pmf;
                }
            }

            assert!(
                exact_fwer <= 0.01,
                "exact binomial FWER exceeded alpha=0.01 at p={p_prior}: {exact_fwer:.6}"
            );
        }
    }

    #[test]
    fn bayes_factor_sbc_p2_scale_invariant_cox_recalibration_on_tiny_logits() {
        // Astra R2 P2 #3 counterexample: tiny non-constant logits [-1e-8, -1e-8, 1e-8, 1e-8]
        // with completely separable labels [0, 0, 1, 1] -> true LRT = 8 ln 2 ~= 5.545177.
        let expected_lrt = 8.0 * LN_2;
        let cfg = BayesFactorSbcConfig {
            n_sims: 4,
            prior_prob_m1: 0.5,
            alpha: 0.01,
            ..BayesFactorSbcConfig::default()
        };

        for scale in [1e-8_f64, 1e-310_f64] {
            let draws = vec![
                BayesFactorSimDraw::from_log_bf(false, -scale, 0.5),
                BayesFactorSimDraw::from_log_bf(false, -scale, 0.5),
                BayesFactorSimDraw::from_log_bf(true, scale, 0.5),
                BayesFactorSimDraw::from_log_bf(true, scale, 0.5),
            ];
            let report = evaluate_bayes_factor_calibration("m0", "m1", &draws, &cfg)
                .expect("tiny-logit Cox recalibration");
            assert!(
                report.cox_converged,
                "scale={scale:e}: Cox should converge:\n{}",
                report.to_text()
            );
            assert!(
                (report.cox_lrt_stat - expected_lrt).abs() < 1e-3,
                "scale={scale:e}: expected LRT ~= {expected_lrt:.6}, got {}:\n{}",
                report.cox_lrt_stat,
                report.to_text()
            );
            assert!(
                report.calibration_intercept.is_finite() && report.calibration_slope.is_finite(),
                "scale={scale:e}: mapped (alpha, beta) must stay finite: ({}, {})",
                report.calibration_intercept,
                report.calibration_slope
            );
        }

        // Astra R3 catch: constant predictor N = 500, p = 0.25 (all eta == -ln(3)) has 1-ULP
        // rounding in `sum(eta) / N`, yet must take the exact 1-df intercept-only Cox fit.
        let const_cfg = BayesFactorSbcConfig {
            n_sims: 500,
            prior_prob_m1: 0.25,
            alpha: 0.01,
            ..BayesFactorSbcConfig::default()
        };
        let const_draws: Vec<BayesFactorSimDraw> = (0..500)
            .map(|i| BayesFactorSimDraw::from_log_z(i < 140, 0.0, 0.0, 0.25))
            .collect();
        let const_rep = evaluate_bayes_factor_calibration("m0", "m1", &const_draws, &const_cfg)
            .expect("constant p=0.25 Cox fit");
        let expected_1df_p = gamma_q(0.5, 0.5 * const_rep.cox_lrt_stat);
        assert!(const_rep.cox_converged);
        assert!(
            (const_rep.calibration_slope - 1.0).abs() < 1e-12,
            "expected 1-df fixed slope 1.0, got {}",
            const_rep.calibration_slope
        );
        assert!(
            const_rep.cox_lrt_stat > 1.0 && (const_rep.cox_lrt_p - expected_1df_p).abs() < 1e-12,
            "expected exact 1-df chi2 p-value {expected_1df_p}, got {} (LRT={})",
            const_rep.cox_lrt_p,
            const_rep.cox_lrt_stat
        );
    }
}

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
use crate::effects::{
    Condition, ContinuationPrefix, PointwiseLogLik, PriorPredictive, any_reachable,
    draw_to_param_env, is_ref_to, outcome_to_string, root_var_id, shape_len,
};
use crate::replicate::{ReplicatedModel, SeqContinuedDim};
use crate::target::check_prior;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{
    Atom, DimId, DimKind, Draw, Dtype, ExprId, ExprKind, FactorKind, FactorRole, Literal, MapOp,
    Model, PotentialRole, Size, Support, VarDecl, VarKind,
};
use numenomics_passes::{BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan};
use numenomics_ref::tensor::{compute_strides, unflatten};
use numenomics_ref::{DataEnv, EvalContext, ParamEnv};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;
use std::fmt::{self, Write as _};
use std::time::Instant;

/// Name of the Modrák et al. (2023) derived joint log-likelihood test quantity.
pub const JOINT_LOG_LIK_NAME: &str = "joint_log_lik";

/// Version of the calibration procedure and of [`SbcReport`], keyed into persistent caches.
///
/// Bump it whenever a change to the simulation loop, tie-breaking, tracked quantities, or
/// statistics alters the report for a fixed model, data, and configuration.
pub const SBC_ABI_VERSION: u32 = 4;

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
    let plan = compile_plan(
        model,
        CompileOptions {
            optimize: cfg.optimize_level,
            certified: true,
            ..CompileOptions::default()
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
    let plan = compile_plan(model, options)
        .map_err(|e| format!("Posterior SBC compile_plan failed: {e}"))?;
    let certificates_verified = verify_plan_certificates(&plan)?;
    let replicated = ReplicatedModel::build_with_policy(model, config.seq_policy)?;
    let replicated_plan = compile_plan(&replicated.model, options)
        .map_err(|e| format!("Posterior SBC compile_plan of the replicated model failed: {e}"))?;
    verify_plan_certificates(&replicated_plan)?;
    let continuation_lens = replicated.resolve_continuation_lens(observed_data)?;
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
        let plan1 = compile_plan(&pass1_only, CompileOptions::default()).expect("compile plan1");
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
        let plan2 = compile_plan(&composed, CompileOptions::default()).expect("compile plan2");
        assert_eq!(plan2.fp_stabilizations.len(), 1);
        assert_eq!(plan2.eliminations.len(), 1);
        assert_eq!(
            verify_plan_certificates(&plan2).expect("replay composed"),
            2
        );
    }
}

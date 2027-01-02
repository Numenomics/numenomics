//! [`NativeCascadeSession`] construction, probing, Cascade sampling, and fast inference modes.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use numenomics_cascade::cascade::engine::{CascadeConfig, OutputContract, run_cascade_with_model};
use numenomics_cascade::target::Target;
use numenomics_cascade::{
    LaplaceConfig, OptimizeConfig, PathfinderModeConfig, run_laplace, run_optimize, run_pathfinder,
};
use numenomics_core::oracle::{ExactNorm, NormGuard, NormalizationProvenance};
use numenomics_ir::ModelGraph;
use numenomics_model::{DecisionStatus, Outcome, Posterior, VarKind};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, FlatUncSource, ReducedPosterior, ReducedScratch,
    compile_black_box, compile_plan_for_data,
};
use numenomics_stan_import::{import_stan, sanitize_model_name};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde_json::{Map, Value};

use super::collapsed_core::CollapsedCore1DAttempt;
use super::reconstruct::{build_output_slots, build_unconstrained_slots};
use super::{
    BenchOutput, CascadeRegime, NativeCascadeSession, NativeFlatRunResult, NativeLaplaceResult,
    NativeOptimizeResult, NativePathfinderResult, NativeRunConfig, NativeRunResult,
    ParityProbeResult, ReducedPosteriorTarget, WorkerDiagMeta,
    audit_normalization_provenance_with_data, cached_rayon_pool, load_bound_data_from_value,
};

impl NativeCascadeSession {
    /// Opens a native `.num` file in either [`CascadeRegime::FullNative`] or [`CascadeRegime::BlackBox`].
    ///
    /// # Errors
    /// Returns an error string on file read, parse, pass compilation, certificate verification,
    /// or data binding failure.
    pub fn open_num_file(
        num_path: &Path,
        data_path: Option<&Path>,
        regime: CascadeRegime,
        model_name: Option<&str>,
    ) -> Result<Self, String> {
        Self::open_num_file_with_rebase(num_path, data_path, regime, model_name, &[])
    }

    /// Opens a native `.num` file with optional 1-based index rebasing for Stan JSON data.
    ///
    /// # Errors
    /// Returns an error string on file read, parse, pass compilation, certificate verification,
    /// or data binding failure.
    pub fn open_num_file_with_rebase(
        num_path: &Path,
        data_path: Option<&Path>,
        regime: CascadeRegime,
        model_name: Option<&str>,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        let source = fs::read_to_string(num_path)
            .map_err(|e| format!("failed to read .num file {}: {e}", num_path.display()))?;
        let data_val = match data_path {
            Some(p) => {
                let text = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read data file {}: {e}", p.display()))?;
                serde_json::from_str(&text)
                    .map_err(|e| format!("failed to parse JSON data {}: {e}", p.display()))?
            }
            None => Value::Object(Map::new()),
        };
        Self::open_num_source_with_rebase(&source, model_name, &data_val, regime, rebase_1based)
    }

    /// Opens a native `.num` source string with parsed JSON data.
    ///
    /// # Errors
    /// Returns an error string on parse, pass compilation, certificate verification, or bind failure.
    pub fn open_num_source(
        source: &str,
        model_name: Option<&str>,
        data_json: &Value,
        regime: CascadeRegime,
    ) -> Result<Self, String> {
        Self::open_num_source_with_rebase(source, model_name, data_json, regime, &[])
    }

    /// Opens a native `.num` source string with parsed JSON data and explicit 1-based index rebasing.
    ///
    /// # Errors
    /// Returns an error string on parse, pass compilation, certificate verification, or bind failure.
    pub fn open_num_source_with_rebase(
        source: &str,
        model_name: Option<&str>,
        data_json: &Value,
        regime: CascadeRegime,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        if regime == CascadeRegime::Ported {
            return Err(
                "open_num_source requires FullNative or BlackBox regime (use open_stan_import_* for Ported)"
                    .to_owned(),
            );
        }
        let t0 = Instant::now();
        let registry = ModuleRegistry::new();
        let model = compile_source(source, &registry, model_name)
            .map_err(|e| format!("compile .num source: {e}"))?;
        let data = load_bound_data_from_value(data_json, &model, rebase_1based)?;
        let plan = match regime {
            CascadeRegime::FullNative => compile_plan_for_data(
                &model,
                CompileOptions {
                    optimize: 6,
                    certified: true,
                    ..CompileOptions::default()
                },
                Some(&data),
            )
            .map_err(|e| format!("compile_plan failed: {e}"))?,
            CascadeRegime::BlackBox => {
                compile_black_box(&model).map_err(|e| format!("compile_black_box failed: {e}"))?
            }
            CascadeRegime::Ported => unreachable!(),
        };
        Self::from_plan(regime, plan, &data, false, Vec::new(), t0)
    }

    /// Imports a `.stan` file via zero-`stanc` `numenomics-stan-import` (`CascadeRegime::Ported`).
    ///
    /// # Errors
    /// Returns an error string on file read, Stan import, compilation, certificate verification,
    /// or data binding failure.
    pub fn open_stan_import_file(
        stan_path: &Path,
        data_path: Option<&Path>,
        model_name: Option<&str>,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        let stan_source = fs::read_to_string(stan_path)
            .map_err(|e| format!("failed to read .stan file {}: {e}", stan_path.display()))?;
        let raw_name = model_name.map_or_else(
            || {
                stan_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imported_stan")
                    .to_owned()
            },
            str::to_owned,
        );
        let derived_name = sanitize_model_name(&raw_name);
        let data_val = match data_path {
            Some(p) => {
                let text = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read data file {}: {e}", p.display()))?;
                serde_json::from_str(&text)
                    .map_err(|e| format!("failed to parse JSON data {}: {e}", p.display()))?
            }
            None => Value::Object(Map::new()),
        };
        Self::open_stan_import_source(&stan_source, &derived_name, &data_val, rebase_1based)
    }

    /// Imports a `.stan` source string via zero-`stanc` `numenomics-stan-import` (`CascadeRegime::Ported`).
    ///
    /// # Errors
    /// Returns an error string on Stan import, compilation, certificate verification, or bind failure.
    pub fn open_stan_import_source(
        stan_source: &str,
        model_name: &str,
        data_json: &Value,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let imported = import_stan(stan_source, model_name, None)
            .map_err(|e| format!("stan-import failed: {e}"))?;
        let mut merged_rebase: Vec<String> = imported
            .model
            .vars
            .iter()
            .filter(|v| {
                v.kind == VarKind::Data && matches!(v.ty.dtype, numenomics_model::Dtype::Index(_))
            })
            .map(|v| v.name.clone())
            .collect();
        for name in rebase_1based {
            if !merged_rebase.contains(name) {
                merged_rebase.push(name.clone());
            }
        }
        let data = load_bound_data_from_value(data_json, &imported.model, &merged_rebase)?;
        let plan = compile_plan_for_data(
            &imported.model,
            CompileOptions {
                optimize: 6,
                certified: true,
                ..CompileOptions::default()
            },
            Some(&data),
        )
        .map_err(|e| format!("compile_plan on imported stan failed: {e}"))?;
        Self::from_plan(
            CascadeRegime::Ported,
            plan,
            &data,
            true,
            imported.warnings,
            t0,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn from_plan(
        regime: CascadeRegime,
        plan: CompiledPlan,
        data: &BoundData,
        is_stan_import: bool,
        import_warnings: Vec<String>,
        t0: Instant,
    ) -> Result<Self, String> {
        // Independently replay every emitted rewrite certificate through `numenomics-cert`.
        let certificates_verified = verify_all_plan_certificates(&plan)?;
        let provenance =
            audit_normalization_provenance_with_data(&plan.model, data, is_stan_import);

        let passes_fired: Vec<String> = plan
            .decisions
            .iter()
            .filter(|d| d.status == DecisionStatus::Fired)
            .map(|d| format!("pass{}:{}", d.pass, d.rule))
            .collect();

        let posterior = ReducedPosterior::bind_with_stan_tp(plan, data, is_stan_import)
            .map_err(|e| format!("ReducedPosterior::bind: {e}"))?;
        let model_graph = match regime {
            CascadeRegime::BlackBox => None,
            CascadeRegime::FullNative => posterior.build_model_graph(data, "num"),
            CascadeRegime::Ported => posterior.build_model_graph(data, "stan_import"),
        };
        let posterior = Arc::new(posterior);
        let (output_slots, param_names) =
            build_output_slots(posterior.plan(), data, is_stan_import)?;
        let (unc_slots, unc_dim) = build_unconstrained_slots(&posterior, data)?;
        let slot_refs: Vec<(&str, usize)> = output_slots
            .iter()
            .map(|s| (s.var_name.as_str(), s.row_major_index))
            .collect();
        let unc_sources: Vec<FlatUncSource> = unc_slots
            .iter()
            .map(|s| match s.surviving_q_range {
                Some((offset, len)) => FlatUncSource::SurvivingQ { offset, len },
                None => FlatUncSource::Reconstructed {
                    var_name: s.var_name.clone(),
                    len: s.expected_len,
                },
            })
            .collect();
        let flat_plan = posterior
            .compile_flat_reconstruct_plan(&slot_refs, &unc_sources)
            .ok();
        let compile_s = t0.elapsed().as_secs_f64();

        Ok(Self {
            regime,
            posterior,
            model_graph,
            provenance,
            compile_s,
            certificates_verified,
            passes_fired,
            output_slots,
            param_names,
            unc_slots,
            unc_dim,
            flat_plan,
            import_warnings,
        })
    }

    /// Evaluation regime.
    #[must_use]
    pub const fn regime(&self) -> CascadeRegime {
        self.regime
    }

    /// Surviving reduced target dimension seen by Cascade.
    #[must_use]
    pub fn reduced_dim(&self) -> usize {
        self.posterior.layout().total_dim
    }

    /// Original continuous unconstrained dimension.
    #[must_use]
    pub const fn unc_dim(&self) -> usize {
        self.unc_dim
    }

    /// Constrained output dimension (parameters + emits).
    #[must_use]
    pub fn constrained_dim(&self) -> usize {
        self.param_names.len()
    }

    /// Stan-style 1-based parameter and emit names matching `draws_constrained`.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Audited normalization provenance.
    #[must_use]
    pub fn provenance(&self) -> NormalizationProvenance {
        self.provenance.clone()
    }

    /// Underlying [`ReducedPosterior`].
    #[must_use]
    pub fn posterior(&self) -> &Arc<ReducedPosterior> {
        &self.posterior
    }

    /// Optional Layer-2 [`ModelGraph`] bridged from the reduced posterior (`None` for
    /// [`CascadeRegime::BlackBox`] and Pass-3/4 eliminated models).
    #[must_use]
    pub const fn model_graph(&self) -> Option<&ModelGraph> {
        self.model_graph.as_ref()
    }

    /// Evaluates `(logp, grad, theta, log_jac)` at one or more unconstrained probes `q`
    /// for automated differential parity checks against `BridgeStan` and `RefInterpreter`.
    ///
    /// # Errors
    /// Returns an error string if any probe has the wrong dimension.
    pub fn probe_unconstrained(
        &self,
        points: &[Vec<f64>],
    ) -> Result<Vec<ParityProbeResult>, String> {
        let dim = self.reduced_dim();
        let mut scratch = ReducedScratch::default();
        let mut results = Vec::with_capacity(points.len());
        for q in points {
            if q.len() != dim {
                return Err(format!("probe length {} != reduced_dim {dim}", q.len()));
            }
            let mut grad = vec![0.0_f64; dim];
            let outcome = self.posterior.eval_value_grad(q, &mut grad, &mut scratch);
            let (theta, log_jac) = self
                .posterior
                .forward_transform(q)
                .unwrap_or_else(|_| (Vec::new(), f64::NAN));
            let (logp, status, message) = match outcome {
                Outcome::Finite(v) => (Some(v), "finite".to_owned(), None),
                Outcome::OutsideSupport => (None, "outside_support".to_owned(), None),
                Outcome::Fault { message, .. } => (None, "fault".to_owned(), Some(message)),
            };
            results.push(ParityProbeResult {
                q: q.clone(),
                logp,
                grad,
                theta,
                log_jac,
                status,
                message,
            });
        }
        Ok(results)
    }

    /// Runs Cascade inference on the reduced target, reconstructs full constrained/unconstrained
    /// draws and `emits`, and returns both [`BenchOutput`] and `approx_v2.bin`-ready chains.
    ///
    /// Handles `reduced_dim == 0` analytically before calling Cascade (which abstains on 0-D).
    ///
    /// # Errors
    /// Returns an error string if reconstruction or thread-pool creation fails.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn run(&self, cfg: &NativeRunConfig) -> Result<NativeRunResult, String> {
        let n_chains = cfg.n_chains.max(1);
        let draws_per_chain = cfg.draws_per_chain.max(2);
        let reduced_dim = self.reduced_dim();
        let plan = self.posterior.plan();
        let model_hash = plan.model_hash.to_hex()[..16].to_owned();
        let engine_name = match self.regime {
            CascadeRegime::FullNative => "Cascade_Native",
            CascadeRegime::Ported => "Cascade_Ported",
            CascadeRegime::BlackBox => "Cascade_BlackBox",
        }
        .to_owned();

        let effective_target_ess = cfg.effective_target_ess_config();
        if let Some(te) = effective_target_ess.as_ref() {
            te.validate()?;
        }

        // Special case: 0-D exact elimination (all latents analytically marginalized).
        if reduced_dim == 0 {
            return self.run_exact_zero_dim(
                cfg,
                n_chains,
                draws_per_chain,
                effective_target_ess.as_ref(),
                &engine_name,
                &model_hash,
            );
        }

        // Structurally general 1D collapsed-core exact TV=0 squeeze rejection + certified
        // `[log Z_lb, log Z_ub]` enclosure (Pass 4 collapsed 1D scale core or 2D with
        // 1D Gaussian-conjugate global location `mu`).
        let mut squeeze_fallback_note: Option<String> = None;
        let mut squeeze_spent_evals: u64 = 0;
        if effective_target_ess.is_none()
            && let Some((spec, hierarchy, probe_evals)) =
                self.prepare_verified_collapsed_core_1d(cfg)
        {
            match self.run_exact_collapsed_core_1d(
                &spec,
                &hierarchy,
                probe_evals,
                cfg,
                n_chains,
                draws_per_chain,
                &engine_name,
                &model_hash,
            )? {
                CollapsedCore1DAttempt::Completed(res) => return Ok(*res),
                CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                    squeeze_fallback_note = Some(note);
                    squeeze_spent_evals = spent_evals;
                }
            }
        }

        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let exact_norm_guard = NormGuard::<_, ExactNorm>::try_exact(&target).ok();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let output_contract = if cfg.with_evidence && exact_norm_guard.is_some() {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };

        let model_graph = self
            .model_graph
            .as_ref()
            .filter(|mg| mg.dim == target.dim());
        let fallback_max_evals = if cfg.max_evals == 0 {
            0
        } else {
            cfg.max_evals
                .saturating_sub(usize::try_from(squeeze_spent_evals).unwrap_or(usize::MAX))
                .max(1)
        };
        let cascade_cfg = CascadeConfig {
            max_evals: fallback_max_evals,
            max_seconds: cfg
                .max_seconds
                .and_then(|s| (s > 0.0 && s.is_finite()).then_some((s * 0.96).max(0.05))),
            n_chains,
            draws_per_chain,
            warmup_frac: cfg.warmup_frac,
            seed: cfg.seed,
            parallel_chains,
            output_contract,
            force_kernel: cfg.force_kernel,
            require_certified_lift: model_graph.is_some(),
            target_ess: effective_target_ess,
            ..CascadeConfig::default()
        };

        let t_infer = Instant::now();
        let run_body = || -> Result<_, String> {
            let out = if let Some(exact_guard) = exact_norm_guard {
                run_cascade_with_model(&exact_guard, model_graph, &cascade_cfg)
            } else {
                run_cascade_with_model(&target, model_graph, &cascade_cfg)
            };
            let t_recon = Instant::now();
            let abstained = out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2;
            let (chains_constrained, draws_constrained, draws_unconstrained) = if abstained {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                self.reconstruct_chains_full(&out.chains, cfg.seed, parallel_chains)?
            };
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok((
                out,
                chains_constrained,
                draws_constrained,
                draws_unconstrained,
                abstained,
                reconstruct_s,
            ))
        };
        let (
            mut out,
            chains_constrained,
            draws_constrained,
            draws_unconstrained,
            abstained,
            reconstruct_s,
        ) = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = cached_rayon_pool(k)?;
            pool.install(run_body)?
        } else {
            run_body()?
        };
        if let Some(note) = squeeze_fallback_note {
            out.diagnostics.notes.push(note);
        }
        if squeeze_spent_evals > 0 {
            out.diagnostics.total_evals = out
                .diagnostics
                .total_evals
                .saturating_add(squeeze_spent_evals);
            out.diagnostics.max_evals = cfg.max_evals as u64;
        }

        let n_faults = target.faults();
        let route = out
            .diagnostics
            .kernel
            .map_or_else(|| "Abstained".to_owned(), |k| format!("{k:?}"));
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = match &out.integral_estimate
        {
            Some(ie) if ie.is_absolute_evidence => (
                ie.reliable_log_z(),
                ie.log_z_lb,
                ie.log_z_ub,
                Some(ie.log_z_mcse),
                Some(ie.log_z_reliability),
            ),
            _ => (
                None,
                out.diagnostics.log_z_lb,
                out.diagnostics.log_z_ub,
                None,
                None,
            ),
        };
        let wall_time_s = t_infer.elapsed().as_secs_f64();

        let ret_chains = chains_constrained.len();
        let ret_draws = chains_constrained.first().map_or(0, Vec::len);
        let evals_source = "native_engine_counter".to_owned();
        let bench = BenchOutput {
            engine: engine_name,
            seed: cfg.seed,
            unc_dim: self.unc_dim,
            constrained_dim: self.param_names.len(),
            param_names: self.param_names.clone(),
            mir_level: Some(format!("NumPassStack(O{})", plan.optimize)),
            route,
            completed: !abstained,
            wall_time_s,
            n_evals: out.diagnostics.total_evals,
            n_divergences: out.diagnostics.n_divergent,
            log_z,
            log_z_lb,
            log_z_ub,
            draws_constrained,
            draws_unconstrained,
            regime: self.regime.as_str().to_owned(),
            optimize_level: plan.optimize,
            reduced_dim,
            passes_fired: self.passes_fired.clone(),
            certificates_verified: self.certificates_verified,
            model_hash: model_hash.clone(),
            n_faults,
            n_chains: ret_chains,
            n_draws: ret_draws,
            compile_s: self.compile_s,
            reconstruct_s,
            log_z_se,
            log_z_reliability,
            evals_source: evals_source.clone(),
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &out.diagnostics,
            &WorkerDiagMeta {
                regime: &bench.regime,
                optimize_level: bench.optimize_level,
                reduced_dim: bench.reduced_dim,
                constrained_dim: bench.constrained_dim,
                passes_fired: &bench.passes_fired,
                certificates_verified: bench.certificates_verified,
                model_hash: &bench.model_hash,
                n_faults: bench.n_faults,
                compile_s: bench.compile_s,
                reconstruct_s: bench.reconstruct_s,
                log_z: bench.log_z,
                log_z_lb: bench.log_z_lb,
                log_z_ub: bench.log_z_ub,
                log_z_se: bench.log_z_se,
                log_z_reliability: bench.log_z_reliability,
            },
            &evals_source,
            out.abstain_reason.as_deref(),
        )?;

        Ok(NativeRunResult {
            bench,
            chains_constrained,
            log_weights: out.log_weights,
            abstained,
            abstain_reason: out.abstain_reason,
            worker_diagnostics,
        })
    }

    /// Runs L-BFGS MAP (`jacobian = true`) or penalized-MLE (`jacobian = false`) optimization
    /// over the reduced posterior and reconstructs constrained parameters and emits at the mode.
    ///
    /// # Errors
    /// Returns an error string if optimization or reconstruction fails.
    pub fn optimize(
        &self,
        cfg: &OptimizeConfig,
        jacobian: bool,
    ) -> Result<NativeOptimizeResult, String> {
        let t0 = Instant::now();
        let target = ReducedPosteriorTarget::with_jacobian(
            Arc::clone(&self.posterior),
            self.provenance.clone(),
            jacobian,
        );
        let opt = run_optimize(&target, cfg).map_err(|e| e.to_string())?;
        let chains = vec![vec![opt.mode.clone()]];
        let (_, draws_c, draws_u) = self.reconstruct_chains_full(&chains, cfg.seed, false)?;
        let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(NativeOptimizeResult {
            param_names: self.param_names.clone(),
            mode_constrained: draws_c.into_iter().next().unwrap_or_default(),
            mode_unconstrained: draws_u.into_iter().next().unwrap_or_default(),
            log_density: opt.log_density,
            grad_norm: opt.grad_norm,
            converged: opt.converged,
            jacobian,
            iterations: opt.iterations,
            n_evals: opt.n_evals,
            wall_ms,
        })
    }

    /// Runs Laplace Gaussian approximation at the MAP mode using exact AD HVP / FD Hessian
    /// and reconstructs constrained draws (including Pass 3/4/5 latents and emits).
    ///
    /// # Errors
    /// Returns an error string if optimization, Hessian factorization, or reconstruction fails.
    pub fn laplace(&self, cfg: &LaplaceConfig) -> Result<NativeLaplaceResult, String> {
        let t0 = Instant::now();
        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let lap = run_laplace(&target, cfg).map_err(|e| e.to_string())?;
        let mode_chains = vec![vec![lap.mode.clone()]];
        let (_, mode_c, _) = self.reconstruct_chains_full(&mode_chains, cfg.seed, false)?;
        let draw_chains = vec![lap.draws];
        let (_, draws_constrained, draws_unconstrained) =
            self.reconstruct_chains_full(&draw_chains, cfg.seed, true)?;
        let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(NativeLaplaceResult {
            param_names: self.param_names.clone(),
            mode_constrained: mode_c.into_iter().next().unwrap_or_default(),
            draws_constrained,
            draws_unconstrained,
            log_density_mode: lap.log_density_mode,
            grad_norm: lap.grad_norm,
            converged: lap.converged,
            log_det_cov: lap.log_det_cov,
            laplace_log_z: lap.laplace_log_z,
            hessian_method: lap.hessian_method,
            hessian_regularized: lap.hessian_regularized,
            n_evals: lap.n_evals,
            wall_ms,
        })
    }

    /// Runs multi-path Pathfinder with PSIS resampling and reconstructs constrained draws
    /// (including Pass 3/4/5 latents and emits).
    ///
    /// # Errors
    /// Returns an error string if Pathfinder, PSIS resampling, or reconstruction fails.
    pub fn pathfinder(&self, cfg: &PathfinderModeConfig) -> Result<NativePathfinderResult, String> {
        let t0 = Instant::now();
        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let pf = run_pathfinder(&target, cfg).map_err(|e| e.to_string())?;
        let draw_chains = vec![pf.draws];
        let (_, draws_constrained, draws_unconstrained) =
            self.reconstruct_chains_full(&draw_chains, cfg.seed, true)?;
        let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(NativePathfinderResult {
            param_names: self.param_names.clone(),
            draws_constrained,
            draws_unconstrained,
            pareto_k: pf.pareto_k,
            elbo: pf.elbo,
            n_paths_succeeded: pf.n_paths_succeeded,
            n_evals: pf.n_evals,
            wall_ms,
        })
    }

    /// Runs Cascade inference and reconstructs constrained draws directly into a single flat
    /// `Vec<f64>` (`C * N * constrained_dim`) for `numenomics-worker`, skipping discarded
    /// `draws_unconstrained` and nested `Vec<Vec<Vec<f64>>>` / `draws_constrained` clones.
    ///
    /// Produces bit-identical constrained draws and identical `worker_diagnostics` to
    /// [`Self::run`].
    ///
    /// # Errors
    /// Returns an error string if reconstruction or thread-pool creation fails.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn run_flat(&self, cfg: &NativeRunConfig) -> Result<NativeFlatRunResult, String> {
        let n_chains = cfg.n_chains.max(1);
        let draws_per_chain = cfg.draws_per_chain.max(2);
        let reduced_dim = self.reduced_dim();
        let plan = self.posterior.plan();
        let model_hash = plan.model_hash.to_hex()[..16].to_owned();

        let effective_target_ess = cfg.effective_target_ess_config();
        if let Some(te) = effective_target_ess.as_ref() {
            te.validate()?;
        }

        if reduced_dim == 0 {
            return self.run_exact_zero_dim_flat(
                cfg,
                n_chains,
                draws_per_chain,
                effective_target_ess.as_ref(),
                &model_hash,
            );
        }

        let mut squeeze_fallback_note: Option<String> = None;
        let mut squeeze_spent_evals: u64 = 0;
        if effective_target_ess.is_none()
            && let Some((spec, hierarchy, probe_evals)) =
                self.prepare_verified_collapsed_core_1d(cfg)
        {
            match self.run_exact_collapsed_core_1d_flat(
                &spec,
                &hierarchy,
                probe_evals,
                cfg,
                n_chains,
                draws_per_chain,
                &model_hash,
            )? {
                CollapsedCore1DAttempt::Completed(res) => return Ok(*res),
                CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                    squeeze_fallback_note = Some(note);
                    squeeze_spent_evals = spent_evals;
                }
            }
        }

        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let exact_norm_guard = NormGuard::<_, ExactNorm>::try_exact(&target).ok();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let output_contract = if cfg.with_evidence && exact_norm_guard.is_some() {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };

        let model_graph = self
            .model_graph
            .as_ref()
            .filter(|mg| mg.dim == target.dim());
        let fallback_max_evals = if cfg.max_evals == 0 {
            0
        } else {
            cfg.max_evals
                .saturating_sub(usize::try_from(squeeze_spent_evals).unwrap_or(usize::MAX))
                .max(1)
        };
        let cascade_cfg = CascadeConfig {
            max_evals: fallback_max_evals,
            max_seconds: cfg
                .max_seconds
                .and_then(|s| (s > 0.0 && s.is_finite()).then_some((s * 0.96).max(0.05))),
            n_chains,
            draws_per_chain,
            warmup_frac: cfg.warmup_frac,
            seed: cfg.seed,
            parallel_chains,
            output_contract,
            force_kernel: cfg.force_kernel,
            require_certified_lift: model_graph.is_some(),
            target_ess: effective_target_ess,
            ..CascadeConfig::default()
        };

        let t_infer = Instant::now();
        let run_body = || -> Result<_, String> {
            let out = if let Some(exact_guard) = exact_norm_guard {
                run_cascade_with_model(&exact_guard, model_graph, &cascade_cfg)
            } else {
                run_cascade_with_model(&target, model_graph, &cascade_cfg)
            };
            let t_recon = Instant::now();
            let abstained = out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2;
            let flat_draws = if abstained {
                Vec::new()
            } else {
                self.reconstruct_chains_flat(&out.chains, cfg.seed, parallel_chains)?
            };
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok((out, flat_draws, abstained, reconstruct_s))
        };
        let (mut out, flat_draws, abstained, reconstruct_s) = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = cached_rayon_pool(k)?;
            pool.install(run_body)?
        } else {
            run_body()?
        };
        if let Some(note) = squeeze_fallback_note {
            out.diagnostics.notes.push(note);
        }
        if squeeze_spent_evals > 0 {
            out.diagnostics.total_evals = out
                .diagnostics
                .total_evals
                .saturating_add(squeeze_spent_evals);
            out.diagnostics.max_evals = cfg.max_evals as u64;
        }

        let n_faults = target.faults();
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = match &out.integral_estimate
        {
            Some(ie) if ie.is_absolute_evidence => (
                ie.reliable_log_z(),
                ie.log_z_lb,
                ie.log_z_ub,
                Some(ie.log_z_mcse),
                Some(ie.log_z_reliability),
            ),
            _ => (
                None,
                out.diagnostics.log_z_lb,
                out.diagnostics.log_z_ub,
                None,
                None,
            ),
        };
        let wall_time_s = t_infer.elapsed().as_secs_f64();
        let ret_chains = if abstained { 0 } else { out.n_chains() };
        let ret_draws = if abstained { 0 } else { out.draws_per_chain() };
        let evals_source = "native_engine_counter";
        let regime_str = self.regime.as_str();

        let worker_diagnostics = self.build_worker_diagnostics(
            &out.diagnostics,
            &WorkerDiagMeta {
                regime: regime_str,
                optimize_level: plan.optimize,
                reduced_dim,
                constrained_dim: self.param_names.len(),
                passes_fired: &self.passes_fired,
                certificates_verified: self.certificates_verified,
                model_hash: &model_hash,
                n_faults,
                compile_s: self.compile_s,
                reconstruct_s,
                log_z,
                log_z_lb,
                log_z_ub,
                log_z_se,
                log_z_reliability,
            },
            evals_source,
            out.abstain_reason.as_deref(),
        )?;

        Ok(NativeFlatRunResult {
            n_chains: ret_chains,
            draws_per_chain: ret_draws,
            constrained_dim: self.param_names.len(),
            flat_draws,
            log_weights: out.log_weights,
            abstained,
            abstain_reason: out.abstain_reason,
            worker_diagnostics,
            wall_time_s,
            reconstruct_s,
        })
    }
}

fn verify_all_plan_certificates(plan: &CompiledPlan) -> Result<usize, String> {
    plan.replay_certificates()
        .map(|steps| steps.len())
        .map_err(|e| format!("certificate replay failed: {e}"))
}

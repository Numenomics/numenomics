//! Verified Pass-4 1D collapsed-core exact TV=0 squeeze rejection paths.

use std::time::Instant;

use numenomics_cascade::cascade::engine::{
    CascadeDiagnostics, CascadeKernel, CollapsedNormalGroup, CollapsedNormalHierarchy,
    DEFAULT_SQUEEZE_BINS, GaussianLocationPrior, GroupSuffBounds, LogZReliability, OutputContract,
    ScalePrior1D, SqueezeError,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_model::Outcome;
use numenomics_passes::{Pass4CollapsedCore1D, Pass4ScalePrior1D, ReducedScratch};

use super::{
    BenchOutput, NativeCascadeSession, NativeFlatRunResult, NativeRunConfig, NativeRunResult,
    WorkerDiagMeta, cached_rayon_pool,
};

pub(super) enum CollapsedCore1DAttempt<T> {
    Completed(Box<T>),
    Fallback { note: String, spent_evals: u64 },
}

impl NativeCascadeSession {
    /// Structurally detects and verifies a Pass-4 1D collapsed-core hierarchical normal
    /// posterior against [`ReducedPosterior::eval_value`] at 4 deterministic probe points
    /// (zero-offset exact Bayes identity check; fails closed cleanly on any discrepancy).
    pub(super) fn prepare_verified_collapsed_core_1d(
        &self,
        cfg: &NativeRunConfig,
    ) -> Option<(Pass4CollapsedCore1D, CollapsedNormalHierarchy, u64)> {
        if let Some(k) = cfg.force_kernel
            && k != CascadeKernel::SqueezeRejection1D
        {
            return None;
        }
        let spec = self.posterior.extract_collapsed_core_1d()?;
        let mu_prior = spec.mu.map(|m| GaussianLocationPrior {
            mean: m.mean,
            sd: m.sd,
        });
        let tau_prior = match spec.tau_prior {
            Pass4ScalePrior1D::HalfCauchy { scale } => ScalePrior1D::HalfCauchy { scale },
            Pass4ScalePrior1D::HalfNormal { scale } => ScalePrior1D::HalfNormal { scale },
            Pass4ScalePrior1D::HalfStudentT { df, scale } => {
                ScalePrior1D::HalfStudentT { df, scale }
            }
            Pass4ScalePrior1D::Exponential { rate } => ScalePrior1D::Exponential { rate },
        };
        let groups: Vec<CollapsedNormalGroup> = spec
            .groups
            .iter()
            .map(|g| CollapsedNormalGroup {
                y_bar: g.y_bar,
                obs_weight: g.obs_weight,
                count: g.count,
                scatter: g.scatter,
                log_scale_sum: g.log_scale_sum,
                exact_single_sigma: g.exact_single_sigma,
                suff_bounds: if g.exact_single_sigma.is_some() {
                    None
                } else {
                    Some(GroupSuffBounds {
                        y_bar: g.y_bar_bounds,
                        obs_weight: g.obs_weight_bounds,
                        scatter: g.scatter_bounds,
                        log_scale_sum: g.log_scale_bounds,
                    })
                },
            })
            .collect();
        let hierarchy =
            CollapsedNormalHierarchy::new(mu_prior, spec.fixed_mu, tau_prior, &groups).ok()?;

        // Respect tight `max_evals` caps before spending probe evaluations.
        if cfg.max_evals > 0 && (cfg.max_evals as u64) < 4 {
            return None;
        }
        // Zero-offset exact Bayes-identity certification at 4 deterministic probes.
        let mut scratch = ReducedScratch::default();
        let mut q = vec![0.0_f64; spec.reduced_dim];
        let probes: [(f64, f64); 4] = [(0.0, -1.5), (1.25, 0.0), (-0.75, 1.0), (0.5, 2.0)];
        for &(mu_z, log_tau) in &probes {
            let mu_val = spec.mu.map(|m| {
                let v = m.mean + mu_z * m.sd;
                q[m.u_idx] = v;
                v
            });
            q[spec.tau_u_idx] = log_tau;
            let Outcome::Finite(actual) = self.posterior.eval_value(&q, &mut scratch) else {
                return None;
            };
            let expected = hierarchy.expected_unconstrained_logp(mu_val, log_tau);
            if !actual.is_finite()
                || !expected.is_finite()
                || (actual - expected).abs() > 1e-11 * (1.0 + actual.abs())
            {
                return None;
            }
        }
        Some((spec, hierarchy, probes.len() as u64))
    }

    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::similar_names
    )]
    pub(super) fn run_exact_collapsed_core_1d(
        &self,
        spec: &Pass4CollapsedCore1D,
        hierarchy: &CollapsedNormalHierarchy,
        probe_evals: u64,
        cfg: &NativeRunConfig,
        n_chains: usize,
        draws_per_chain: usize,
        engine_name: &str,
        model_hash: &str,
    ) -> Result<CollapsedCore1DAttempt<NativeRunResult>, String> {
        let plan = self.posterior.plan();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let max_squeeze_evals =
            (cfg.max_evals > 0).then(|| (cfg.max_evals as u64).saturating_sub(probe_evals));
        let t_infer = Instant::now();

        let run_body = || -> Result<_, String> {
            let sample_out = match hierarchy.sample_exact_budgeted(
                DEFAULT_SQUEEZE_BINS,
                n_chains,
                draws_per_chain,
                cfg.seed,
                parallel_chains,
                max_squeeze_evals,
            ) {
                Ok(out) => out,
                Err(err) => {
                    let extra_spent = match &err {
                        SqueezeError::BudgetExceeded { used_evals, .. } => *used_evals,
                        _ => (DEFAULT_SQUEEZE_BINS as u64).saturating_add(90),
                    };
                    return Ok(CollapsedCore1DAttempt::Fallback {
                        note: format!(
                            "1D collapsed-core squeeze rejection failed closed and fell back to Cascade: {err}"
                        ),
                        spent_evals: probe_evals.saturating_add(extra_spent),
                    });
                }
            };
            let mut red_chains = Vec::with_capacity(n_chains);
            for ch in &sample_out.draws {
                let mut r_ch = Vec::with_capacity(ch.len());
                for &(mu_opt, log_tau) in ch {
                    let mut q = vec![0.0_f64; spec.reduced_dim];
                    if let (Some(m), Some(mu_val)) = (spec.mu, mu_opt) {
                        q[m.u_idx] = mu_val;
                    }
                    q[spec.tau_u_idx] = log_tau;
                    r_ch.push(q);
                }
                red_chains.push(r_ch);
            }
            let t_recon = Instant::now();
            let (chains_constrained, draws_constrained, draws_unconstrained) =
                self.reconstruct_chains_full(&red_chains, cfg.seed, parallel_chains)?;
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok(CollapsedCore1DAttempt::Completed(Box::new((
                sample_out,
                chains_constrained,
                draws_constrained,
                draws_unconstrained,
                reconstruct_s,
            ))))
        };

        let attempt = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = cached_rayon_pool(k)?;
            pool.install(run_body)?
        } else {
            run_body()?
        };

        let (sample_out, chains_constrained, draws_constrained, draws_unconstrained, reconstruct_s) =
            match attempt {
                CollapsedCore1DAttempt::Completed(data) => *data,
                CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                    return Ok(CollapsedCore1DAttempt::Fallback { note, spent_evals });
                }
            };

        let wall_time_s = t_infer.elapsed().as_secs_f64();
        let enc = sample_out.enclosure;
        let tel = sample_out.telemetry;
        let warmup_evals = probe_evals.saturating_add(tel.setup_evals);
        let total_evals = warmup_evals.saturating_add(tel.n_full_evals);
        let exact_norm = self.provenance == NormalizationProvenance::Exact;
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = if exact_norm {
            let se = 0.5 * (enc.log_z_ub - enc.log_z_lb).max(0.0);
            let rel = LogZReliability::from_mcse(se);
            (
                if rel.is_reliable() {
                    enc.log_z_point
                } else {
                    None
                },
                Some(enc.log_z_lb),
                Some(enc.log_z_ub),
                Some(se),
                Some(rel),
            )
        } else {
            (None, None, None, None, None)
        };
        let evals_source = "exact_1d_squeeze_rejection".to_owned();
        let output_contract = if cfg.with_evidence && exact_norm {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };
        let note = if exact_norm {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={} logZ_enclosure=[{:.6}, {:.6}] width={:.3e}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
                enc.log_z_lb,
                enc.log_z_ub,
                enc.width,
            )
        } else {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
            )
        };
        let diag = CascadeDiagnostics {
            cascade_version: "0.9.0-squeeze-1d".to_owned(),
            output_contract,
            dim: spec.reduced_dim,
            kernel: Some(CascadeKernel::SqueezeRejection1D),
            whitebox_active: true,
            squeeze_rejection_active: true,
            squeeze_bins: enc.n_bins,
            squeeze_accept_rate: Some(tel.squeeze_accept_rate),
            log_z_lb,
            log_z_ub,
            n_divergent: 0,
            warmup_evals,
            sampling_evals: tel.n_full_evals,
            total_evals,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: (wall_time_s - reconstruct_s).max(0.0),
            total_seconds: wall_time_s,
            n_chains: chains_constrained.len(),
            draws_per_chain: chains_constrained.first().map_or(0, Vec::len),
            requested_draws_per_chain: draws_per_chain,
            notes: vec![note],
            ..CascadeDiagnostics::default()
        };

        let bench = BenchOutput {
            engine: engine_name.to_owned(),
            seed: cfg.seed,
            unc_dim: self.unc_dim,
            constrained_dim: self.param_names.len(),
            param_names: self.param_names.clone(),
            mir_level: Some(format!("NumPassStack(O{})", plan.optimize)),
            route: "SqueezeRejection1D".to_owned(),
            completed: true,
            wall_time_s,
            n_evals: total_evals,
            n_divergences: 0,
            log_z,
            log_z_lb,
            log_z_ub,
            draws_constrained,
            draws_unconstrained,
            regime: self.regime.as_str().to_owned(),
            optimize_level: plan.optimize,
            reduced_dim: spec.reduced_dim,
            passes_fired: self.passes_fired.clone(),
            certificates_verified: self.certificates_verified,
            model_hash: model_hash.to_owned(),
            n_faults: 0,
            n_chains: chains_constrained.len(),
            n_draws: chains_constrained.first().map_or(0, Vec::len),
            compile_s: self.compile_s,
            reconstruct_s,
            log_z_se,
            log_z_reliability,
            evals_source: evals_source.clone(),
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &diag,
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
            None,
        )?;

        Ok(CollapsedCore1DAttempt::Completed(Box::new(
            NativeRunResult {
                bench,
                chains_constrained,
                log_weights: None,
                abstained: false,
                abstain_reason: None,
                worker_diagnostics,
            },
        )))
    }

    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::similar_names
    )]
    pub(super) fn run_exact_collapsed_core_1d_flat(
        &self,
        spec: &Pass4CollapsedCore1D,
        hierarchy: &CollapsedNormalHierarchy,
        probe_evals: u64,
        cfg: &NativeRunConfig,
        n_chains: usize,
        draws_per_chain: usize,
        model_hash: &str,
    ) -> Result<CollapsedCore1DAttempt<NativeFlatRunResult>, String> {
        let plan = self.posterior.plan();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let max_squeeze_evals =
            (cfg.max_evals > 0).then(|| (cfg.max_evals as u64).saturating_sub(probe_evals));
        let t_infer = Instant::now();

        let run_body = || -> Result<_, String> {
            let sample_out = match hierarchy.sample_exact_budgeted(
                DEFAULT_SQUEEZE_BINS,
                n_chains,
                draws_per_chain,
                cfg.seed,
                parallel_chains,
                max_squeeze_evals,
            ) {
                Ok(out) => out,
                Err(err) => {
                    let extra_spent = match &err {
                        SqueezeError::BudgetExceeded { used_evals, .. } => *used_evals,
                        _ => (DEFAULT_SQUEEZE_BINS as u64).saturating_add(90),
                    };
                    return Ok(CollapsedCore1DAttempt::Fallback {
                        note: format!(
                            "1D collapsed-core squeeze rejection failed closed and fell back to Cascade: {err}"
                        ),
                        spent_evals: probe_evals.saturating_add(extra_spent),
                    });
                }
            };
            let mut red_chains = Vec::with_capacity(n_chains);
            for ch in &sample_out.draws {
                let mut r_ch = Vec::with_capacity(ch.len());
                for &(mu_opt, log_tau) in ch {
                    let mut q = vec![0.0_f64; spec.reduced_dim];
                    if let (Some(m), Some(mu_val)) = (spec.mu, mu_opt) {
                        q[m.u_idx] = mu_val;
                    }
                    q[spec.tau_u_idx] = log_tau;
                    r_ch.push(q);
                }
                red_chains.push(r_ch);
            }
            let t_recon = Instant::now();
            let flat_draws =
                self.reconstruct_chains_flat(&red_chains, cfg.seed, parallel_chains)?;
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok(CollapsedCore1DAttempt::Completed(Box::new((
                sample_out,
                flat_draws,
                reconstruct_s,
            ))))
        };

        let attempt = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = cached_rayon_pool(k)?;
            pool.install(run_body)?
        } else {
            run_body()?
        };

        let (sample_out, flat_draws, reconstruct_s) = match attempt {
            CollapsedCore1DAttempt::Completed(data) => *data,
            CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                return Ok(CollapsedCore1DAttempt::Fallback { note, spent_evals });
            }
        };

        let wall_time_s = t_infer.elapsed().as_secs_f64();
        let enc = sample_out.enclosure;
        let tel = sample_out.telemetry;
        let warmup_evals = probe_evals.saturating_add(tel.setup_evals);
        let total_evals = warmup_evals.saturating_add(tel.n_full_evals);
        let exact_norm = self.provenance == NormalizationProvenance::Exact;
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = if exact_norm {
            let se = 0.5 * (enc.log_z_ub - enc.log_z_lb).max(0.0);
            let rel = LogZReliability::from_mcse(se);
            (
                if rel.is_reliable() {
                    enc.log_z_point
                } else {
                    None
                },
                Some(enc.log_z_lb),
                Some(enc.log_z_ub),
                Some(se),
                Some(rel),
            )
        } else {
            (None, None, None, None, None)
        };
        let evals_source = "exact_1d_squeeze_rejection";
        let output_contract = if cfg.with_evidence && exact_norm {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };
        let note = if exact_norm {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={} logZ_enclosure=[{:.6}, {:.6}] width={:.3e}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
                enc.log_z_lb,
                enc.log_z_ub,
                enc.width,
            )
        } else {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
            )
        };
        let diag = CascadeDiagnostics {
            cascade_version: "0.9.0-squeeze-1d".to_owned(),
            output_contract,
            dim: spec.reduced_dim,
            kernel: Some(CascadeKernel::SqueezeRejection1D),
            whitebox_active: true,
            squeeze_rejection_active: true,
            squeeze_bins: enc.n_bins,
            squeeze_accept_rate: Some(tel.squeeze_accept_rate),
            log_z_lb,
            log_z_ub,
            n_divergent: 0,
            warmup_evals,
            sampling_evals: tel.n_full_evals,
            total_evals,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: (wall_time_s - reconstruct_s).max(0.0),
            total_seconds: wall_time_s,
            n_chains,
            draws_per_chain,
            requested_draws_per_chain: draws_per_chain,
            notes: vec![note],
            ..CascadeDiagnostics::default()
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &diag,
            &WorkerDiagMeta {
                regime: self.regime.as_str(),
                optimize_level: plan.optimize,
                reduced_dim: spec.reduced_dim,
                constrained_dim: self.param_names.len(),
                passes_fired: &self.passes_fired,
                certificates_verified: self.certificates_verified,
                model_hash,
                n_faults: 0,
                compile_s: self.compile_s,
                reconstruct_s,
                log_z,
                log_z_lb,
                log_z_ub,
                log_z_se,
                log_z_reliability,
            },
            evals_source,
            None,
        )?;

        Ok(CollapsedCore1DAttempt::Completed(Box::new(
            NativeFlatRunResult {
                n_chains,
                draws_per_chain,
                constrained_dim: self.param_names.len(),
                flat_draws,
                log_weights: None,
                abstained: false,
                abstain_reason: None,
                worker_diagnostics,
                wall_time_s,
                reconstruct_s,
            },
        )))
    }
}

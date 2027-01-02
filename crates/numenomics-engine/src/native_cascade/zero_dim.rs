//! Exact 0-D analytical elimination execution paths (`reduced_dim == 0`).

use std::time::Instant;

use numenomics_cascade::cascade::engine::{CascadeDiagnostics, LogZReliability, OutputContract};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_model::Outcome;
use numenomics_passes::ReducedScratch;

use super::{
    BenchOutput, NativeCascadeSession, NativeFlatRunResult, NativeRunConfig, NativeRunResult,
    WorkerDiagMeta,
};

impl NativeCascadeSession {
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::cast_precision_loss)]
    fn build_zero_dim_target_ess_receipt(
        te: &numenomics_cascade::TargetEssConfig,
        n_chains: usize,
        draws_per_chain: usize,
        abstained: bool,
    ) -> numenomics_cascade::TargetEssReceipt {
        let gate_input = te.gate_input(
            numenomics_cascade::TargetEssTopology::SingleChainPerCore,
            n_chains as u64,
            1,
        );
        let achieved_ess = if abstained {
            0.0
        } else {
            (n_chains * draws_per_chain) as f64
        };
        let rhat_threshold = te.rhat_threshold_x1000 as f64 / 1000.0;
        numenomics_cascade::TargetEssReceipt {
            target_ess: te.target_ess,
            chosen_topology: numenomics_cascade::TargetEssTopology::SingleChainPerCore,
            extension_mode: te.extension_mode,
            receipt_tag: numenomics_cascade::classify_target_ess_receipt_tag(te.extension_mode),
            n_superchains: n_chains as u64,
            lanes_per_superchain: 1,
            n_chains,
            pilot_ess_per_draw: 1.0,
            initial_horizon: draws_per_chain as u64,
            committed_horizon: draws_per_chain as u64,
            n_extensions: 0,
            discarded_production_draws: 0,
            achieved_min_bulk_ess: achieved_ess,
            achieved_min_tail_ess: achieved_ess,
            achieved_min_ess: achieved_ess,
            achieved_max_rhat: 1.0,
            used_nested_rhat: false,
            rhat_threshold,
            target_reached: !abstained && achieved_ess >= te.target_ess as f64,
            gate_passed: numenomics_cascade::check_target_ess_gate(&gate_input),
            gate_input,
            topology_reason: "Exact 0-D analytical elimination (i.i.d. conditional draws)"
                .to_owned(),
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn run_exact_zero_dim(
        &self,
        cfg: &NativeRunConfig,
        n_chains: usize,
        requested_draws_per_chain: usize,
        target_ess_cfg: Option<&numenomics_cascade::TargetEssConfig>,
        engine_name: &str,
        model_hash: &str,
    ) -> Result<NativeRunResult, String> {
        let draws_per_chain = if let Some(te) = target_ess_cfg {
            let h = numenomics_cascade::compute_pilot_sized_horizon(
                te.target_ess,
                te.safety_x1000,
                n_chains,
                1.0,
                te.n_min,
                te.n_max,
            );
            usize::try_from(h).unwrap_or(usize::MAX)
        } else {
            requested_draws_per_chain
        };
        let plan = self.posterior.plan();
        let t_infer = Instant::now();
        let mut scratch = ReducedScratch::default();
        let outcome = self.posterior.eval_value(&[], &mut scratch);
        let (logp, abstained, abstain_reason) = match outcome {
            Outcome::Finite(v) if v.is_finite() => (Some(v), false, None),
            Outcome::OutsideSupport => (
                None,
                true,
                Some("0-D exact elimination evaluated outside support".to_owned()),
            ),
            Outcome::Finite(_) => (
                None,
                true,
                Some("0-D exact elimination returned non-finite log-density".to_owned()),
            ),
            Outcome::Fault { message, .. } => (
                None,
                true,
                Some(format!("0-D exact elimination fault: {message}")),
            ),
        };

        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let t_recon = Instant::now();
        let (chains_constrained, draws_constrained, draws_unconstrained) = if abstained {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let empty_chains = vec![vec![Vec::new(); draws_per_chain]; n_chains];
            self.reconstruct_chains_full(&empty_chains, cfg.seed, parallel_chains)?
        };
        let reconstruct_s = t_recon.elapsed().as_secs_f64();
        let wall_time_s = t_infer.elapsed().as_secs_f64();
        // Zero Monte Carlo SE for exact 0-D analytic evaluation (asserted by
        // `zero_dim_exact_elimination_returns_analytic_log_z_and_draws`); `log_z_lb`/`log_z_ub`
        // stay `None` because 0-D does not compute outward-rounded interval bounds.
        let (log_z, log_z_se, log_z_reliability) = match (logp, &self.provenance) {
            (Some(v), NormalizationProvenance::Exact) => {
                (Some(v), Some(0.0), Some(LogZReliability::Reliable))
            }
            _ => (None, None, None),
        };
        let target_ess_receipt = target_ess_cfg.map(|te| {
            Self::build_zero_dim_target_ess_receipt(te, n_chains, draws_per_chain, abstained)
        });
        let evals_source = "exact_0d_analytic".to_owned();
        let diag = CascadeDiagnostics {
            cascade_version: "native-0d-exact".to_owned(),
            output_contract: OutputContract::IndependentBatch,
            dim: 0,
            whitebox_active: true,
            total_evals: 1,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: reconstruct_s,
            total_seconds: wall_time_s,
            n_chains: chains_constrained.len(),
            draws_per_chain: chains_constrained.first().map_or(0, Vec::len),
            requested_draws_per_chain: draws_per_chain,
            target_ess_receipt,
            notes: vec!["0-D exact analytic elimination + conditional reconstruction".to_owned()],
            ..CascadeDiagnostics::default()
        };

        let bench = BenchOutput {
            engine: engine_name.to_owned(),
            seed: cfg.seed,
            unc_dim: self.unc_dim,
            constrained_dim: self.param_names.len(),
            param_names: self.param_names.clone(),
            mir_level: Some(format!("NumPassStack(O{})", plan.optimize)),
            route: "ExactElimination0D".to_owned(),
            completed: !abstained,
            wall_time_s,
            n_evals: 1,
            n_divergences: 0,
            log_z,
            // 0-D evaluates a round-to-nearest FP64 point without outward-rounded interval
            // arithmetic, so certified enclosure bounds are honestly omitted (`None`).
            log_z_lb: None,
            log_z_ub: None,
            draws_constrained,
            draws_unconstrained,
            regime: self.regime.as_str().to_owned(),
            optimize_level: plan.optimize,
            reduced_dim: 0,
            passes_fired: self.passes_fired.clone(),
            certificates_verified: self.certificates_verified,
            model_hash: model_hash.to_owned(),
            n_faults: u64::from(abstained),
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
            abstain_reason.as_deref(),
        )?;

        Ok(NativeRunResult {
            bench,
            chains_constrained,
            log_weights: None,
            abstained,
            abstain_reason,
            worker_diagnostics,
        })
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn run_exact_zero_dim_flat(
        &self,
        cfg: &NativeRunConfig,
        n_chains: usize,
        requested_draws_per_chain: usize,
        target_ess_cfg: Option<&numenomics_cascade::TargetEssConfig>,
        model_hash: &str,
    ) -> Result<NativeFlatRunResult, String> {
        let draws_per_chain = if let Some(te) = target_ess_cfg {
            let h = numenomics_cascade::compute_pilot_sized_horizon(
                te.target_ess,
                te.safety_x1000,
                n_chains,
                1.0,
                te.n_min,
                te.n_max,
            );
            usize::try_from(h).unwrap_or(usize::MAX)
        } else {
            requested_draws_per_chain
        };
        let plan = self.posterior.plan();
        let t_infer = Instant::now();
        let mut scratch = ReducedScratch::default();
        let outcome = self.posterior.eval_value(&[], &mut scratch);
        let (logp, abstained, abstain_reason) = match outcome {
            Outcome::Finite(v) if v.is_finite() => (Some(v), false, None),
            Outcome::OutsideSupport => (
                None,
                true,
                Some("0-D exact elimination evaluated outside support".to_owned()),
            ),
            Outcome::Finite(_) => (
                None,
                true,
                Some("0-D exact elimination returned non-finite log-density".to_owned()),
            ),
            Outcome::Fault { message, .. } => (
                None,
                true,
                Some(format!("0-D exact elimination fault: {message}")),
            ),
        };

        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let t_recon = Instant::now();
        let flat_draws = if abstained {
            Vec::new()
        } else {
            let empty_chains = vec![vec![Vec::new(); draws_per_chain]; n_chains];
            self.reconstruct_chains_flat(&empty_chains, cfg.seed, parallel_chains)?
        };
        let reconstruct_s = t_recon.elapsed().as_secs_f64();
        let wall_time_s = t_infer.elapsed().as_secs_f64();
        // Zero Monte Carlo SE for exact 0-D analytic evaluation (asserted by
        // `zero_dim_exact_elimination_returns_analytic_log_z_and_draws`); `log_z_lb`/`log_z_ub`
        // stay `None` because 0-D does not compute outward-rounded interval bounds.
        let (log_z, log_z_se, log_z_reliability) = match (logp, &self.provenance) {
            (Some(v), NormalizationProvenance::Exact) => {
                (Some(v), Some(0.0), Some(LogZReliability::Reliable))
            }
            _ => (None, None, None),
        };
        let ret_chains = if abstained { 0 } else { n_chains };
        let ret_draws = if abstained { 0 } else { draws_per_chain };
        let target_ess_receipt = target_ess_cfg.map(|te| {
            Self::build_zero_dim_target_ess_receipt(te, n_chains, draws_per_chain, abstained)
        });
        let evals_source = "exact_0d_analytic";
        let diag = CascadeDiagnostics {
            cascade_version: "native-0d-exact".to_owned(),
            output_contract: OutputContract::IndependentBatch,
            dim: 0,
            whitebox_active: true,
            total_evals: 1,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: reconstruct_s,
            total_seconds: wall_time_s,
            n_chains: ret_chains,
            draws_per_chain: ret_draws,
            requested_draws_per_chain: draws_per_chain,
            target_ess_receipt,
            notes: vec!["0-D exact analytic elimination + conditional reconstruction".to_owned()],
            ..CascadeDiagnostics::default()
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &diag,
            &WorkerDiagMeta {
                regime: self.regime.as_str(),
                optimize_level: plan.optimize,
                reduced_dim: 0,
                constrained_dim: self.param_names.len(),
                passes_fired: &self.passes_fired,
                certificates_verified: self.certificates_verified,
                model_hash,
                n_faults: u64::from(abstained),
                compile_s: self.compile_s,
                reconstruct_s,
                log_z,
                log_z_lb: None,
                log_z_ub: None,
                log_z_se,
                log_z_reliability,
            },
            evals_source,
            abstain_reason.as_deref(),
        )?;

        Ok(NativeFlatRunResult {
            n_chains: ret_chains,
            draws_per_chain: ret_draws,
            constrained_dim: self.param_names.len(),
            flat_draws,
            log_weights: None,
            abstained,
            abstain_reason,
            worker_diagnostics,
            wall_time_s,
            reconstruct_s,
        })
    }
}

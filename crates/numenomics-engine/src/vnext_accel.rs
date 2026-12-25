//! Acceleration and Stan ingestion bridges for Cascade vNext.
//!
//! Provides:
//! - [`EngineSoaBackend`]: implements [`numenomics_vnext::SoaBackend`] over
//!   [`numenomics_gpu::vnext_soa::run_persistent_chees_hmc_soa`], keeping `numenomics-vnext`
//!   free of any GPU dependency (`wasm32`-clean).
//! - [`StanVNextSession`]: opens a `BridgeStan` `.so` + `.json`, optionally lifts `stanc3`
//!   MIR (`--debug-mir` + `--info`) to a white-box [`numenomics_ir::FactorGraph`] when L2
//!   complete (zero `OpaqueLeaf` factors), or falls back seamlessly to
//!   [`numenomics_vnext::target::SyncOracleTarget`].

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use numenomics_core::oracle::{LocalOracle, OracleError, SyncOracle};
use numenomics_gpu::vnext_soa::{
    CheesHmcSoaConfig, ForcePrecisionMode, SoaParticleBuffer, SoaTarget,
    run_persistent_chees_hmc_soa,
};
use numenomics_ir::stan_mir::{LiftLevel, lift_stan_mir};
use numenomics_stan::{
    BatchGqSeeds, BridgeStanConfig, BridgeStanError, BridgeStanEvaluator, BridgeStanOracle,
    StanDomainAdapter,
};
use numenomics_vnext::target::SyncOracleTarget;
use numenomics_vnext::{ModelInput, SoaBackend, SoaCheesOutput, Target, VNextError};
use rayon::prelude::*;

/// Bridges any `&dyn numenomics_vnext::Target` into [`SoaTarget`].
struct TargetSoaAdapter<'a> {
    target: &'a dyn Target,
    eval_count: AtomicU64,
}

impl SoaTarget for TargetSoaAdapter<'_> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn eval_soa(
        &self,
        q_buf: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let dim = q_buf.dim();
        let n_particles = q_buf.n_particles();
        let mut pos = vec![0.0_f64; dim];
        let mut grad = vec![0.0_f64; dim];
        for (particle, lp_slot) in logp_out.iter_mut().enumerate().take(n_particles) {
            for (coord, x_slot) in pos.iter_mut().enumerate().take(dim) {
                *x_slot = q_buf.get(coord, particle);
            }
            let lp = self.target.log_density_grad(&pos, &mut grad);
            *lp_slot = lp;
            for (coord, &gv) in grad.iter().enumerate().take(dim) {
                grad_out.set(coord, particle, if lp.is_finite() { gv } else { 0.0 });
            }
        }
        self.eval_count
            .fetch_add(n_particles as u64, Ordering::Relaxed);
    }
}

/// Native `numenomics-gpu::vnext_soa` backend implementing [`numenomics_vnext::SoaBackend`].
#[derive(Clone, Copy, Debug)]
pub struct EngineSoaBackend {
    /// Force precision policy passed to [`CheesHmcSoaConfig`].
    pub force_precision: ForcePrecisionMode,
}

impl Default for EngineSoaBackend {
    fn default() -> Self {
        Self::fp64()
    }
}

impl EngineSoaBackend {
    /// Construct a backend with exact `f64` forces and Metropolis verification.
    #[must_use]
    pub const fn fp64() -> Self {
        Self {
            force_precision: ForcePrecisionMode::Fp64,
        }
    }

    /// Construct a backend using automatic `f32`/`f64` force precision selection.
    #[must_use]
    pub const fn auto_precision(integrator_err_budget: f64) -> Self {
        Self {
            force_precision: ForcePrecisionMode::Auto {
                integrator_err_budget,
            },
        }
    }
}

impl SoaBackend for EngineSoaBackend {
    fn run_chees_soa(
        &self,
        target: &dyn Target,
        inits: &[Vec<f64>],
        n_steps: usize,
        n_leapfrog: usize,
        step_size: f64,
        inv_mass_diag: &[f64],
        seed: u64,
    ) -> Result<SoaCheesOutput, VNextError> {
        let n_chains = inits.len();
        let dim = target.dim();
        if n_chains == 0 || dim == 0 {
            return Ok(SoaCheesOutput::default());
        }
        let mut q_buf = SoaParticleBuffer::with_default_align(dim, n_chains)
            .map_err(|e| VNextError::Numerical(format!("SoA buffer init failed: {e}")))?;
        let mut p_buf = SoaParticleBuffer::with_default_align(dim, n_chains)
            .map_err(|e| VNextError::Numerical(format!("SoA momentum init failed: {e}")))?;
        for (chain_idx, init) in inits.iter().enumerate() {
            if init.len() != dim {
                return Err(VNextError::InvalidInput(format!(
                    "SoA init length mismatch: expected {dim}, got {}",
                    init.len()
                )));
            }
            for (coord, &val) in init.iter().enumerate() {
                q_buf.set(coord, chain_idx, val);
            }
        }

        let adapter = TargetSoaAdapter {
            target,
            eval_count: AtomicU64::new(0),
        };
        let mut chains = vec![Vec::with_capacity(n_steps); n_chains];
        let mut total_accept = 0.0_f64;

        for step in 0..n_steps {
            let cfg = CheesHmcSoaConfig {
                n_steps: 1,
                n_leapfrog: n_leapfrog.max(1),
                step_size,
                momentum_persistence: 0.0,
                halton_jitter: true,
                inv_mass_diag: inv_mass_diag.to_vec(),
                force_precision: self.force_precision,
                seed,
                step_offset: step as u64,
            };
            let res = run_persistent_chees_hmc_soa(&adapter, &mut q_buf, &mut p_buf, &cfg)
                .map_err(|e| VNextError::Numerical(format!("SoA ChEES step failed: {e}")))?;
            total_accept += res.accept_rate;
            for (chain_idx, chain) in chains.iter_mut().enumerate() {
                let mut draw = Vec::with_capacity(dim);
                for coord in 0..dim {
                    draw.push(q_buf.get(coord, chain_idx));
                }
                chain.push(draw);
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let mean_accept = if n_steps > 0 {
            total_accept / (n_steps as f64)
        } else {
            0.0
        };
        Ok(SoaCheesOutput {
            chains,
            n_divergent: 0,
            mean_accept,
            // Evaluations through `target` are already counted by `Counted<T>` inside `Target`.
            external_evals: 0,
        })
    }
}

/// Prepared `BridgeStan` + optional `stanc3` MIR session for Cascade vNext / v0.2 benchmarking.
#[derive(Debug)]
pub struct StanVNextSession {
    oracle: Arc<StanDomainAdapter<BridgeStanOracle>>,
    raw_oracle: Arc<BridgeStanOracle>,
    constrain_worker: Mutex<Option<BridgeStanEvaluator>>,
    unc_dim: usize,
    constrained_dim: usize,
    param_names: Vec<String>,
    mir_level: Option<LiftLevel>,
    model_input: ModelInput,
}

impl StanVNextSession {
    /// Open a compiled `BridgeStan` shared library + data JSON, optionally lifting `stanc3`
    /// MIR (`--debug-mir`) and `--info` JSON into a white-box `FactorGraph` when L2-complete.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] if the shared library or data JSON fails to load.
    pub fn open<P: AsRef<Path>>(
        library_path: P,
        data_json: Option<&str>,
        mir_text: Option<&str>,
        info_json: Option<&str>,
        seed: u32,
        memory_bytes: usize,
    ) -> Result<Self, BridgeStanError> {
        let mut cfg = BridgeStanConfig::new(library_path.as_ref())
            .with_model_construction_seed(seed)
            .with_gq_seed(seed.wrapping_add(1));
        if let Some(data) = data_json {
            cfg = cfg.with_data_json(data);
        }
        // Open the BridgeStan oracle exactly once (avoiding 3x .so hashing & probe-worker spawns).
        let base_oracle = BridgeStanOracle::open(cfg)?;
        let unc_dim = base_oracle.descriptor().dim;
        let constrained_dim = base_oracle.constrained_dim();
        let param_names = base_oracle.descriptor().param_names.clone();

        let oracle = Arc::new(StanDomainAdapter::new(base_oracle.clone()));

        let mut mir_level = None;
        let mut model_input = None;
        if let (Some(mir), Some(data)) = (mir_text, data_json)
            && let Ok(lifted) = lift_stan_mir(mir, info_json, data)
        {
            mir_level = Some(lifted.report.level);
            if !lifted.graph.has_opaque()
                && lifted.graph.dim() == unc_dim
                && let Ok(mi) = ModelInput::from_graph(&lifted.graph, memory_bytes)
            {
                model_input = Some(mi);
            }
        }

        let model_input = if let Some(mi) = model_input {
            mi
        } else {
            ModelInput::Opaque(Arc::new(SyncOracleTarget::new(StanDomainAdapter::new(
                base_oracle.clone(),
            ))))
        };
        let raw_oracle = Arc::new(base_oracle);

        Ok(Self {
            oracle,
            raw_oracle,
            constrain_worker: Mutex::new(None),
            unc_dim,
            constrained_dim,
            param_names,
            mir_level,
            model_input,
        })
    }

    /// Reference to the [`ModelInput`] for [`numenomics_vnext::infer`].
    #[must_use]
    pub const fn model_input(&self) -> &ModelInput {
        &self.model_input
    }

    /// Domain-adapted `BridgeStan` oracle for Cascade v0.2 comparison runs.
    #[must_use]
    pub fn stan_oracle(&self) -> &StanDomainAdapter<BridgeStanOracle> {
        &self.oracle
    }

    /// Unconstrained parameter dimension.
    #[must_use]
    pub const fn unc_dim(&self) -> usize {
        self.unc_dim
    }

    /// Constrained parameter dimension (excluding TP/GQ).
    #[must_use]
    pub const fn constrained_dim(&self) -> usize {
        self.constrained_dim
    }

    /// Parameter names reported by `BridgeStan`.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// `stanc3` MIR lifting level if MIR was provided and parsed.
    #[must_use]
    pub const fn mir_level(&self) -> Option<LiftLevel> {
        self.mir_level
    }

    /// Transform unconstrained draws `[n_draws][unc_dim]` to constrained Stan parameters
    /// `[n_draws][constrained_dim]` via `BridgeStan::constrain(include_tp=false, include_gq=false)`.
    ///
    /// - When backed by a `STAN_THREADS=true` library: constrains in parallel across Rayon
    ///   threads using the lock-free `BridgeStanModel::param_constrain` fast path.
    /// - When backed by `WorkerProcessPool`: packs draws into a single `REQ_CONSTRAIN_BATCH`
    ///   IPC round-trip (eliminating per-draw pipe overhead).
    ///
    /// # Errors
    /// Returns [`VNextError::Oracle`] if `BridgeStan` evaluation fails.
    pub fn constrain_draws(&self, draws_unc: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, VNextError> {
        let n_draws = draws_unc.len();
        if n_draws == 0 {
            return Ok(Vec::new());
        }

        let unc_dim = self.unc_dim;
        let cdim = self.constrained_dim;

        if let Some(model) = self.raw_oracle.in_process_model() {
            if self.raw_oracle.build_flags().stan_threads && n_draws >= 128 {
                let n_threads = rayon::current_num_threads().max(1);
                let chunk_size = n_draws.div_ceil(n_threads).clamp(64, 512);
                let chunks: Result<Vec<Vec<Vec<f64>>>, OracleError> = draws_unc
                    .par_chunks(chunk_size)
                    .map(|chunk| {
                        let mut local = Vec::with_capacity(chunk.len());
                        for draw in chunk {
                            if draw.len() != unc_dim {
                                return Err(OracleError::DimensionMismatch {
                                    expected: unc_dim,
                                    actual: draw.len(),
                                });
                            }
                            let mut constrained = vec![0.0_f64; cdim];
                            model
                                .param_constrain(draw, false, false, None, &mut constrained)
                                .map_err(map_bs_error)?;
                            local.push(constrained);
                        }
                        Ok(local)
                    })
                    .collect();
                let chunks = chunks?;
                let mut out = Vec::with_capacity(n_draws);
                for mut chunk in chunks {
                    out.append(&mut chunk);
                }
                return Ok(out);
            }

            let mut out = Vec::with_capacity(n_draws);
            for draw in draws_unc {
                if draw.len() != unc_dim {
                    return Err(OracleError::DimensionMismatch {
                        expected: unc_dim,
                        actual: draw.len(),
                    }
                    .into());
                }
                let mut constrained = vec![0.0_f64; cdim];
                model
                    .param_constrain(draw, false, false, None, &mut constrained)
                    .map_err(map_bs_error)?;
                out.push(constrained);
            }
            return Ok(out);
        }

        // WorkerProcessPool path: pack unconstrained draws and dispatch via REQ_CONSTRAIN_BATCH
        // reusing a warm cached worker evaluator when available.
        let mut flat_in = Vec::with_capacity(n_draws.saturating_mul(unc_dim));
        for draw in draws_unc {
            if draw.len() != unc_dim {
                return Err(OracleError::DimensionMismatch {
                    expected: unc_dim,
                    actual: draw.len(),
                }
                .into());
            }
            flat_in.extend_from_slice(draw);
        }
        let mut flat_out = vec![0.0_f64; n_draws.saturating_mul(cdim)];
        let mut ev = match self
            .constrain_worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            Some(existing) => existing,
            None => self.raw_oracle.spawn_worker_evaluator()?,
        };
        ev.constrain_batch(
            &flat_in,
            n_draws,
            false,
            false,
            false,
            BatchGqSeeds::None,
            &mut flat_out,
            None,
        )?;
        // Return healthy worker to cache so subsequent calls pay zero fork/exec overhead.
        *self
            .constrain_worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(ev);
        let mut out = Vec::with_capacity(n_draws);
        for chunk in flat_out.chunks_exact(cdim) {
            out.push(chunk.to_vec());
        }
        Ok(out)
    }
}

fn map_bs_error(err: BridgeStanError) -> OracleError {
    match err {
        BridgeStanError::EvaluationFailed(message) => OracleError::DomainError { message },
        BridgeStanError::InvalidDimension(message) => OracleError::BackendFailure { message },
        other => OracleError::BackendFailure {
            message: other.to_string(),
        },
    }
}

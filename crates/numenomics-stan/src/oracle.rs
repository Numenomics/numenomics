//! High-level `BridgeStanOracle` implementing `LocalOracle`, `DensityOracle`, and `SyncOracle`.
//!
//! Enforces:
//! - Strict `KEY=VALUE` `STAN_THREADS` and `BRIDGESTAN_AD_HESSIAN` semantics
//! - Non-`STAN_THREADS` safety via isolated `numenomics-stan-worker` processes (default)
//!   or opt-in process-global `STAN_GLOBAL_AD_LOCK` (`AnyThreadSerialized`)
//! - Honest `DensitySemantics` (`propto = false` defaults to `NormalizationProvenance::Unknown`
//!   unless explicitly attested via `with_attested_normalization`)
//! - Strict separation of `model_construction_seed` (`transformed data`) from `gq_seed`
//!   (`generated quantities` via per-worker `bs_rng*`).

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use numenomics_core::oracle::{
    BatchLogDensityEvaluator, CapabilitySet, CoordinateSpace, DensityEvaluator, DensityOracle,
    DensitySemantics, DerivativeSource, EvalError, EvalOutcome, ExecutionAffinity, GradEvaluator,
    HessianEvaluator, HvpEvaluator, LocalOracle, NormalizationProvenance, OracleDescriptor,
    OracleError, OracleKind, ReferenceMeasure, SyncOracle,
};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use serde::{Deserialize, Serialize};

use crate::abi::{
    BridgeStanAbiVersion, BridgeStanBuildFlags, BridgeStanError, BridgeStanLibrary,
    BridgeStanModel, BridgeStanRng,
};
use crate::sha256::sha256_file_hex;
use crate::worker::{
    BatchGqSeeds, StanPoolConfig, WORKER_PROTOCOL_VERSION, WorkerClient, WorkerHandshakeRequest,
    compute_data_json_sha256, compute_param_names_hash, discover_worker_binary,
};

/// Derive a deterministic `model_construction_seed` from a `Philox-4x32-10` root seed
/// under [`PhaseDomain::StanModelConstruction`] (strictly isolated from GQ seeds).
#[must_use]
pub const fn model_construction_seed_from_root(root_seed: u64) -> u32 {
    Philox4x32::derive_phase_key(root_seed, PhaseDomain::StanModelConstruction)[0]
}

/// Derive a deterministic per-worker `generated quantities` `bs_rng*` seed from a
/// `Philox-4x32-10` root seed and worker ID under [`PhaseDomain::StanGeneratedQuantities`].
#[must_use]
pub const fn gq_seed_from_root(root_seed: u64, worker_id: u32) -> u32 {
    let key = Philox4x32::derive_phase_key(root_seed, PhaseDomain::StanGeneratedQuantities);
    Philox4x32::block([worker_id, 0, 0, 0], key)[0]
}

/// Policy governing how `BridgeStan` libraries compiled with `STAN_THREADS=false` are executed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonThreadedPolicy {
    /// **Default (Recommended)**: route non-`STAN_THREADS` libraries exclusively through
    /// isolated `numenomics-stan-worker` child processes (each with its own OS address space
    /// and isolated Stan Math `AutodiffStackStorage`). Reports [`ExecutionAffinity::ConcurrentWorkers`].
    WorkerProcessPool(StanPoolConfig),
    /// **Opt-in in-process fallback**: serialize `bs_model_construct`, EVERY evaluation call,
    /// AND `bs_model_destruct` across ALL non-threaded handles in this process under the
    /// single process-global `STAN_GLOBAL_AD_LOCK`. Reports [`ExecutionAffinity::AnyThreadSerialized`].
    ProcessGlobalLock,
}

impl Default for NonThreadedPolicy {
    fn default() -> Self {
        Self::WorkerProcessPool(StanPoolConfig::default())
    }
}

/// Explicit caller attestation upgrading `BridgeStan` normalization provenance.
///
/// `BridgeStan` `propto = false` retains Stan's built-in distribution constants, but
/// cannot prove that user-written `target +=` offsets were not dropped or that priors
/// are proper. Callers requiring [`NormalizationProvenance::Exact`] or
/// [`NormalizationProvenance::KnownRelative`] must supply this explicit attestation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstantAttestation {
    /// Caller attests `propto == false`, proper priors, and zero dropped likelihood offsets.
    Exact {
        /// Human-readable audit justification recorded in provenance.
        justification: String,
    },
    /// Caller attests shared additive log-constant matching another Oracle with `ref_id`.
    KnownRelative {
        /// Shared reference identifier for relative evidence comparisons.
        ref_id: String,
        /// Human-readable audit justification.
        justification: String,
    },
}

/// Configuration for opening a [`BridgeStanOracle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeStanConfig {
    /// Path to the `BridgeStan`-compiled shared library (`.so`/`.dylib`/`.dll`).
    pub library_path: PathBuf,
    /// Optional data JSON string literal or `.json` file path.
    pub data_json: Option<String>,
    /// Seed used exclusively during `bs_model_construct` for `transformed data` RNG.
    pub model_construction_seed: u32,
    /// Base seed used for `generated quantities` `bs_rng*` (strictly distinct from `model_construction_seed`).
    pub gq_seed: u32,
    /// `BridgeStan` `propto` flag (drops additive constants when `true`).
    pub propto: bool,
    /// `BridgeStan` `jacobian` flag (includes unconstrained change-of-variables `log|det J|` when `true`).
    pub jacobian: bool,
    /// Execution policy when `STAN_THREADS != "true"`.
    pub non_threaded_policy: NonThreadedPolicy,
    /// Optional explicit normalization attestation.
    pub normalization_attestation: Option<ConstantAttestation>,
}

impl BridgeStanConfig {
    /// Create a default configuration for `library_path` with `propto = true`, `jacobian = true`,
    /// `NonThreadedPolicy::WorkerProcessPool`, and deterministic seeds derived from `root_seed = 0`.
    #[must_use]
    pub fn new<P: Into<PathBuf>>(library_path: P) -> Self {
        Self {
            library_path: library_path.into(),
            data_json: None,
            model_construction_seed: model_construction_seed_from_root(0),
            gq_seed: gq_seed_from_root(0, 0),
            propto: true,
            jacobian: true,
            non_threaded_policy: NonThreadedPolicy::default(),
            normalization_attestation: None,
        }
    }

    /// Set optional data JSON literal or `.json` file path.
    #[must_use]
    pub fn with_data_json<S: Into<String>>(mut self, data_json: S) -> Self {
        self.data_json = Some(data_json.into());
        self
    }

    /// Set `model_construction_seed` (for `transformed data` RNG) explicitly.
    #[must_use]
    pub const fn with_model_construction_seed(mut self, seed: u32) -> Self {
        self.model_construction_seed = seed;
        self
    }

    /// Set `gq_seed` (for `generated quantities` `bs_rng*`) explicitly.
    #[must_use]
    pub const fn with_gq_seed(mut self, seed: u32) -> Self {
        self.gq_seed = seed;
        self
    }

    /// Set `propto` flag. Note that `propto = false` still defaults to
    /// [`NormalizationProvenance::Unknown`] unless [`Self::with_attested_normalization`] is called.
    #[must_use]
    pub const fn with_propto(mut self, propto: bool) -> Self {
        self.propto = propto;
        self
    }

    /// Set `jacobian` flag.
    #[must_use]
    pub const fn with_jacobian(mut self, jacobian: bool) -> Self {
        self.jacobian = jacobian;
        self
    }

    /// Set the execution policy for non-`STAN_THREADS` libraries.
    #[must_use]
    pub fn with_non_threaded_policy(mut self, policy: NonThreadedPolicy) -> Self {
        self.non_threaded_policy = policy;
        self
    }

    /// Explicitly attest normalization provenance (required to promote `propto = false`
    /// from [`NormalizationProvenance::Unknown`] to [`NormalizationProvenance::Exact`]).
    #[must_use]
    pub fn with_attested_normalization(mut self, attestation: ConstantAttestation) -> Self {
        self.normalization_attestation = Some(attestation);
        self
    }
}

/// Active execution backend selected for a [`BridgeStanOracle`].
#[derive(Clone)]
enum OracleBackend {
    /// In-process `BridgeStanModel` (`STAN_THREADS=true`, OR opt-in `ProcessGlobalLock`).
    InProcess { model: Arc<BridgeStanModel> },
    /// Isolated `numenomics-stan-worker` process pool (`STAN_THREADS=false` default).
    WorkerPool {
        worker_binary: PathBuf,
        handshake: WorkerHandshakeRequest,
        /// Already-verified, SHM-attached probe worker kept warm for the first evaluator.
        idle_probe: Arc<Mutex<Option<WorkerClient>>>,
    },
}

/// Cached constrained parameter name tables for all `(include_tp, include_gq)` selections.
#[derive(Clone, Debug)]
struct ConstrainedParamNames {
    params_only: Vec<String>,
    with_transformed: Vec<String>,
    with_generated: Vec<String>,
    all: Vec<String>,
}

impl ConstrainedParamNames {
    fn from_model(model: &BridgeStanModel) -> Result<Self, BridgeStanError> {
        Ok(Self {
            params_only: model.param_names(false, false)?,
            with_transformed: model.param_names(true, false)?,
            with_generated: model.param_names(false, true)?,
            all: model.param_names(true, true)?,
        })
    }

    fn select(&self, include_tp: bool, include_gq: bool) -> &[String] {
        match (include_tp, include_gq) {
            (false, false) => &self.params_only,
            (true, false) => &self.with_transformed,
            (false, true) => &self.with_generated,
            (true, true) => &self.all,
        }
    }
}

/// `BridgeStan` 2.9+ Oracle implementing [`LocalOracle`], [`DensityOracle`], and [`SyncOracle`].
#[derive(Clone)]
pub struct BridgeStanOracle {
    backend: OracleBackend,
    descriptor: OracleDescriptor,
    abi_version: BridgeStanAbiVersion,
    build_flags: BridgeStanBuildFlags,
    propto: bool,
    jacobian: bool,
    model_construction_seed: u32,
    base_gq_seed: u32,
    next_worker_id: Arc<AtomicU32>,
    constrained_dim: usize,
    constrained_names: Arc<ConstrainedParamNames>,
    attestation: Option<ConstantAttestation>,
}

impl fmt::Debug for BridgeStanOracle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BridgeStanOracle")
            .field("descriptor", &self.descriptor)
            .field("abi_version", &self.abi_version)
            .field("build_flags", &self.build_flags)
            .field("propto", &self.propto)
            .field("jacobian", &self.jacobian)
            .field("model_construction_seed", &self.model_construction_seed)
            .field("base_gq_seed", &self.base_gq_seed)
            .field("attestation", &self.attestation)
            .finish_non_exhaustive()
    }
}

impl BridgeStanOracle {
    /// Open and validate a `BridgeStan` 2.9+ shared library according to `config`.
    ///
    /// - Validates ABI version (`major == 2 && minor >= 0`).
    /// - Parses `bs_model_info()` strictly line-by-line (`KEY=VALUE`) for `STAN_THREADS`
    ///   and `BRIDGESTAN_AD_HESSIAN`.
    /// - When `STAN_THREADS == "true"`: runs in-process with `ExecutionAffinity::ConcurrentWorkers`.
    /// - When `STAN_THREADS != "true"` and `NonThreadedPolicy::WorkerProcessPool` (default):
    ///   destructs the probe handle immediately and routes all evaluations through isolated
    ///   `numenomics-stan-worker` processes with mandatory startup handshake verification
    ///   (`ExecutionAffinity::ConcurrentWorkers`).
    /// - When `STAN_THREADS != "true"` and `NonThreadedPolicy::ProcessGlobalLock`:
    ///   guards construct/eval/destruct under the process-global `STAN_GLOBAL_AD_LOCK`
    ///   (`ExecutionAffinity::AnyThreadSerialized`).
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] if the library cannot be loaded, ABI version mismatches,
    /// configuration is invalid, or worker discovery/handshake fails.
    pub fn open(config: BridgeStanConfig) -> Result<Self, BridgeStanError> {
        let normalization =
            resolve_normalization(config.propto, config.normalization_attestation.as_ref())?;
        let canonical_path = std::fs::canonicalize(&config.library_path)
            .unwrap_or_else(|_| config.library_path.clone());

        let lib = BridgeStanLibrary::open(&canonical_path)?;
        let abi_version = lib.abi_version();
        let probe_model = BridgeStanModel::new(
            &lib,
            config.data_json.as_deref(),
            config.model_construction_seed,
        )?;

        let build_flags = probe_model.build_flags().clone();
        let model_name = probe_model.model_name().to_owned();
        let unc_dim = probe_model.unc_dim();
        let constrained_dim = probe_model.constrained_dim();
        let param_unc_names = probe_model.param_unc_names().to_vec();
        let constrained_names = ConstrainedParamNames::from_model(&probe_model)?;

        let (backend, affinity) = if build_flags.stan_threads {
            (
                OracleBackend::InProcess {
                    model: Arc::new(probe_model),
                },
                ExecutionAffinity::ConcurrentWorkers,
            )
        } else {
            match &config.non_threaded_policy {
                NonThreadedPolicy::WorkerProcessPool(pool_cfg) => {
                    // Drop the probe model immediately under STAN_GLOBAL_AD_LOCK so no
                    // in-process non-threaded model remains alive.
                    drop(probe_model);
                    let worker_binary = discover_worker_binary(pool_cfg)
                        .map_err(|e| BridgeStanError::Worker(e.to_string()))?;
                    let handshake = WorkerHandshakeRequest {
                        protocol_version: WORKER_PROTOCOL_VERSION,
                        library_path: canonical_path.to_string_lossy().into_owned(),
                        library_sha256: sha256_file_hex(&canonical_path)?,
                        abi_version,
                        data_json: config.data_json.clone(),
                        data_json_sha256: compute_data_json_sha256(config.data_json.as_deref())?,
                        model_construction_seed: config.model_construction_seed,
                        unc_dim,
                        constrained_dim,
                        param_names_hash: compute_param_names_hash(&param_unc_names),
                        propto: config.propto,
                        jacobian: config.jacobian,
                    };

                    // Verify handshake eagerly at open time so broken workers fail fast,
                    // and keep the verified worker warm for the first evaluator.
                    let probe_worker =
                        WorkerClient::spawn(worker_binary.clone(), handshake.clone())
                            .map_err(|e| BridgeStanError::Worker(e.to_string()))?;

                    (
                        OracleBackend::WorkerPool {
                            worker_binary,
                            handshake,
                            idle_probe: Arc::new(Mutex::new(Some(probe_worker))),
                        },
                        ExecutionAffinity::ConcurrentWorkers,
                    )
                }
                NonThreadedPolicy::ProcessGlobalLock => (
                    OracleBackend::InProcess {
                        model: Arc::new(probe_model),
                    },
                    ExecutionAffinity::AnyThreadSerialized,
                ),
            }
        };

        let semantics = DensitySemantics {
            reference_measure: ReferenceMeasure::Lebesgue,
            coordinate_space: CoordinateSpace::UnconstrainedEuclidean,
            normalization,
            includes_jacobian: config.jacobian,
        };

        let descriptor = OracleDescriptor {
            name: model_name,
            dim: unc_dim,
            kind: OracleKind::Density(semantics),
            affinity,
            capabilities: CapabilitySet::LOG_DENSITY
                | CapabilitySet::CONSTRAIN
                | CapabilitySet::GRAD
                | CapabilitySet::HVP
                | CapabilitySet::HESSIAN
                | CapabilitySet::BATCH_LOG_DENSITY,
            grad_source: Some(DerivativeSource::ExactAd),
            hessian_source: Some(build_flags.hessian_source),
            param_names: param_unc_names,
        };

        Ok(Self {
            backend,
            descriptor,
            abi_version,
            build_flags,
            propto: config.propto,
            jacobian: config.jacobian,
            model_construction_seed: config.model_construction_seed,
            base_gq_seed: config.gq_seed,
            next_worker_id: Arc::new(AtomicU32::new(0)),
            constrained_dim,
            constrained_names: Arc::new(constrained_names),
            attestation: config.normalization_attestation,
        })
    }

    /// Choose the best available [`NonThreadedPolicy`] for a multi-chain run.
    ///
    /// - When `n_chains <= 1`: returns [`NonThreadedPolicy::ProcessGlobalLock`] (zero lock
    ///   contention and zero IPC overhead).
    /// - When `n_chains > 1` and `numenomics-stan-worker` is discoverable via `NUMENOMICS_STAN_WORKER`,
    ///   `search_dirs`, or `PATH`: returns [`NonThreadedPolicy::WorkerProcessPool`] (unlocking
    ///   full multi-core parallelism over the SHM SPSC fast path).
    /// - Otherwise: falls back gracefully to [`NonThreadedPolicy::ProcessGlobalLock`].
    #[must_use]
    pub fn recommended_non_threaded_policy(
        n_chains: usize,
        search_dirs: Vec<PathBuf>,
    ) -> NonThreadedPolicy {
        if n_chains <= 1 {
            return NonThreadedPolicy::ProcessGlobalLock;
        }
        let pool_cfg = StanPoolConfig {
            worker_binary: None,
            search_dirs,
        };
        if discover_worker_binary(&pool_cfg).is_ok() {
            NonThreadedPolicy::WorkerProcessPool(pool_cfg)
        } else {
            NonThreadedPolicy::ProcessGlobalLock
        }
    }

    /// Return the in-process [`BridgeStanModel`] handle when backed in-process (`STAN_THREADS=true`
    /// or `ProcessGlobalLock`), or `None` when backed by `WorkerProcessPool`.
    #[must_use]
    pub const fn in_process_model(&self) -> Option<&Arc<BridgeStanModel>> {
        match &self.backend {
            OracleBackend::InProcess { model } => Some(model),
            OracleBackend::WorkerPool { .. } => None,
        }
    }

    /// Convenience helper opening a library with default configuration.
    ///
    /// # Errors
    /// Returns [`BridgeStanError`] on load or validation failure.
    pub fn open_path<P: AsRef<Path>>(path: P) -> Result<Self, BridgeStanError> {
        Self::open(BridgeStanConfig::new(path.as_ref()))
    }

    /// Return the verified `BridgeStan` ABI version.
    #[must_use]
    pub const fn abi_version(&self) -> BridgeStanAbiVersion {
        self.abi_version
    }

    /// Return the parsed `bs_model_info()` build flags.
    #[must_use]
    pub const fn build_flags(&self) -> &BridgeStanBuildFlags {
        &self.build_flags
    }

    /// Return the `model_construction_seed` used for `transformed data` RNG.
    #[must_use]
    pub const fn model_construction_seed(&self) -> u32 {
        self.model_construction_seed
    }

    /// Return the base `gq_seed` used for `generated quantities`.
    #[must_use]
    pub const fn base_gq_seed(&self) -> u32 {
        self.base_gq_seed
    }

    /// Return the constrained parameter dimension (excluding TP/GQ).
    #[must_use]
    pub const fn constrained_dim(&self) -> usize {
        self.constrained_dim
    }

    /// Return the constrained parameter names for the requested `(include_tp, include_gq)`
    /// combination, matching `BridgeStan::bs_param_names(include_tp, include_gq)`.
    #[must_use]
    pub fn param_names_for(&self, include_tp: bool, include_gq: bool) -> &[String] {
        self.constrained_names.select(include_tp, include_gq)
    }

    /// Return the constrained parameter count for the requested `(include_tp, include_gq)`
    /// combination, matching `BridgeStan::bs_param_num(include_tp, include_gq)`.
    #[must_use]
    pub fn param_num_for(&self, include_tp: bool, include_gq: bool) -> usize {
        self.param_names_for(include_tp, include_gq).len()
    }

    /// Return `true` if this Oracle routes evaluations through isolated `numenomics-stan-worker` processes.
    #[must_use]
    pub const fn is_worker_pool(&self) -> bool {
        matches!(self.backend, OracleBackend::WorkerPool { .. })
    }

    /// Return the optional normalization attestation supplied by the caller.
    #[must_use]
    pub const fn attestation(&self) -> Option<&ConstantAttestation> {
        self.attestation.as_ref()
    }

    fn make_evaluator(&self) -> Result<BridgeStanEvaluator, OracleError> {
        let worker_idx = self.next_worker_id.fetch_add(1, Ordering::Relaxed);
        let gq_seed = self.base_gq_seed.wrapping_add(worker_idx);
        let inner = match &self.backend {
            OracleBackend::InProcess { model } => EvaluatorBackend::InProcess {
                model: Arc::clone(model),
                propto: self.propto,
                jacobian: self.jacobian,
                gq_rng: None,
            },
            OracleBackend::WorkerPool {
                worker_binary,
                handshake,
                idle_probe,
            } => {
                let cached = idle_probe
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                let client = match cached {
                    Some(c) => c,
                    None => WorkerClient::spawn(worker_binary.clone(), handshake.clone())
                        .map_err(OracleError::from)?,
                };
                EvaluatorBackend::Worker(Box::new(client))
            }
        };
        Ok(BridgeStanEvaluator {
            dim: self.descriptor.dim,
            constrained_dim: self.constrained_dim,
            gq_seed,
            gq_draw_index: 0,
            inner,
        })
    }
}

impl LocalOracle for BridgeStanOracle {
    fn descriptor(&self) -> OracleDescriptor {
        self.descriptor.clone()
    }
}

impl DensityOracle for BridgeStanOracle {
    type Evaluator<'a> = BridgeStanEvaluator;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        self.make_evaluator()
    }
}

impl SyncOracle for BridgeStanOracle {
    type WorkerEvaluator = BridgeStanEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        self.make_evaluator()
    }
}

enum EvaluatorBackend {
    InProcess {
        model: Arc<BridgeStanModel>,
        propto: bool,
        jacobian: bool,
        /// Persistent per-evaluator `bs_rng*` initialized once from `gq_seed` so
        /// consecutive GQ draws without an explicit `Substream` advance PRNG state.
        gq_rng: Option<BridgeStanRng>,
    },
    Worker(Box<WorkerClient>),
}

/// Per-worker evaluator for [`BridgeStanOracle`].
///
/// Implements [`DensityEvaluator`], [`GradEvaluator`], [`HvpEvaluator`],
/// [`HessianEvaluator`], and [`BatchLogDensityEvaluator`].
pub struct BridgeStanEvaluator {
    dim: usize,
    constrained_dim: usize,
    gq_seed: u32,
    gq_draw_index: u32,
    inner: EvaluatorBackend,
}

impl fmt::Debug for BridgeStanEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BridgeStanEvaluator")
            .field("dim", &self.dim)
            .field("constrained_dim", &self.constrained_dim)
            .field("gq_seed", &self.gq_seed)
            .field(
                "is_worker",
                &matches!(self.inner, EvaluatorBackend::Worker(_)),
            )
            .finish_non_exhaustive()
    }
}

impl BridgeStanEvaluator {
    /// Return the OS PID of the backing `numenomics-stan-worker` process, if running out-of-process.
    #[must_use]
    pub fn worker_pid(&self) -> Option<u32> {
        match &self.inner {
            EvaluatorBackend::InProcess { .. } => None,
            EvaluatorBackend::Worker(client) => Some(client.pid()),
        }
    }

    /// Return `Some(true)` if this evaluator is using the Unix SHM fast path,
    /// `Some(false)` if using worker binary pipes, or `None` if in-process.
    #[must_use]
    pub fn worker_shm_active(&self) -> Option<bool> {
        match &self.inner {
            EvaluatorBackend::InProcess { .. } => None,
            EvaluatorBackend::Worker(client) => Some(client.shm_active()),
        }
    }

    /// Return `Some(true)` if the backing worker is currently parked on its SHM wake pipe.
    #[must_use]
    pub fn worker_shm_sleeping(&self) -> Option<bool> {
        match &self.inner {
            EvaluatorBackend::InProcess { .. } => None,
            EvaluatorBackend::Worker(client) => Some(client.shm_worker_sleeping()),
        }
    }

    /// Batched `bs_param_constrain` over `n_draws` packed unconstrained draws (`[n_draws * dim]`),
    /// optionally fusing `log_density` evaluation and deterministic `gq_seed`s in a single
    /// `REQ_CONSTRAIN_BATCH` worker round-trip.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch, invalid `gq_seeds`, or evaluation failure.
    #[allow(
        clippy::too_many_arguments,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    pub fn constrain_batch(
        &mut self,
        theta_unc_flat: &[f64],
        n_draws: usize,
        include_tp: bool,
        include_gq: bool,
        include_lp: bool,
        gq_seeds: BatchGqSeeds<'_>,
        out_flat: &mut [f64],
        mut lps_out: Option<&mut [EvalOutcome<f64>]>,
    ) -> Result<(), OracleError> {
        let expected_in =
            n_draws
                .checked_mul(self.dim)
                .ok_or_else(|| OracleError::BackendFailure {
                    message: "n_draws * dim overflow".to_owned(),
                })?;
        check_len(theta_unc_flat.len(), expected_in)?;
        if include_lp {
            let lps = lps_out
                .as_deref()
                .ok_or_else(|| OracleError::BackendFailure {
                    message: "include_lp == true requires lps_out slice".to_owned(),
                })?;
            check_len(lps.len(), n_draws)?;
        }

        match &mut self.inner {
            EvaluatorBackend::InProcess {
                model,
                propto,
                jacobian,
                ..
            } => {
                let out_dim = model.param_num_cached(include_tp, include_gq);
                let expected_out =
                    n_draws
                        .checked_mul(out_dim)
                        .ok_or_else(|| OracleError::BackendFailure {
                            message: "n_draws * out_dim overflow".to_owned(),
                        })?;
                check_len(out_flat.len(), expected_out)?;

                let mut stream_rng = match (include_gq, gq_seeds) {
                    (false, BatchGqSeeds::None) => None,
                    (true, BatchGqSeeds::Stream(seed)) => {
                        Some(model.new_rng(seed).map_err(map_bs_error)?)
                    }
                    (true, BatchGqSeeds::PerDraw(seeds)) => {
                        check_len(seeds.len(), n_draws)?;
                        None
                    }
                    (false, _) => {
                        return Err(OracleError::BackendFailure {
                            message: "gq_seeds provided while include_gq == false".to_owned(),
                        });
                    }
                    (true, BatchGqSeeds::None) => {
                        return Err(OracleError::BackendFailure {
                            message: "include_gq == true requires gq_seeds".to_owned(),
                        });
                    }
                };

                for i in 0..n_draws {
                    let in_slice = &theta_unc_flat[i * self.dim..(i + 1) * self.dim];
                    let out_slice = &mut out_flat[i * out_dim..(i + 1) * out_dim];
                    if let BatchGqSeeds::PerDraw(seeds) = gq_seeds {
                        let mut one_shot = model.new_rng(seeds[i]).map_err(map_bs_error)?;
                        model
                            .param_constrain(
                                in_slice,
                                include_tp,
                                true,
                                Some(&mut one_shot),
                                out_slice,
                            )
                            .map_err(map_bs_error)?;
                    } else {
                        model
                            .param_constrain(
                                in_slice,
                                include_tp,
                                include_gq,
                                stream_rng.as_mut(),
                                out_slice,
                            )
                            .map_err(map_bs_error)?;
                    }
                    if include_lp {
                        let lp = model
                            .log_density(in_slice, *propto, *jacobian)
                            .map_err(map_bs_error)?;
                        if let Some(lps) = lps_out.as_deref_mut() {
                            lps[i] = classify_lp_oracle(lp)?;
                        }
                    }
                }
                Ok(())
            }
            EvaluatorBackend::Worker(client) => {
                let resp = client
                    .constrain_batch(
                        theta_unc_flat,
                        n_draws,
                        include_tp,
                        include_gq,
                        include_lp,
                        gq_seeds,
                    )
                    .map_err(OracleError::from)?;
                check_len(out_flat.len(), resp.constrained_flat.len())?;
                out_flat.copy_from_slice(&resp.constrained_flat);
                if let Some(wire_lps) = resp.log_densities
                    && let Some(lps) = lps_out
                {
                    check_len(lps.len(), wire_lps.len())?;
                    for (dst, src) in lps.iter_mut().zip(wire_lps) {
                        *dst = src.into_oracle_result()?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Deterministically restart the backing `numenomics-stan-worker` child process with the
    /// exact same `model_construction_seed` and handshake parameters.
    ///
    /// No-op for in-process evaluators.
    ///
    /// # Errors
    /// Returns [`OracleError::BackendFailure`] if worker respawn or handshake verification fails.
    pub fn restart_worker(&mut self) -> Result<(), OracleError> {
        match &mut self.inner {
            EvaluatorBackend::InProcess { .. } => Ok(()),
            EvaluatorBackend::Worker(client) => client.restart().map_err(OracleError::from),
        }
    }

    /// Map a constrained parameter vector back to unconstrained coordinates (`bs_param_unconstrain`).
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or evaluation failure.
    pub fn unconstrain(
        &mut self,
        theta: &[f64],
        theta_unc_out: &mut [f64],
    ) -> Result<(), OracleError> {
        if theta.len() != self.constrained_dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.constrained_dim,
                actual: theta.len(),
            });
        }
        if theta_unc_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta_unc_out.len(),
            });
        }
        match &mut self.inner {
            EvaluatorBackend::InProcess { model, .. } => model
                .param_unconstrain(theta, theta_unc_out)
                .map_err(map_bs_error),
            EvaluatorBackend::Worker(client) => {
                let vals = client.unconstrain(theta).map_err(OracleError::from)?;
                if vals.len() != theta_unc_out.len() {
                    return Err(OracleError::DimensionMismatch {
                        expected: theta_unc_out.len(),
                        actual: vals.len(),
                    });
                }
                theta_unc_out.copy_from_slice(&vals);
                Ok(())
            }
        }
    }
}

impl DensityEvaluator for BridgeStanEvaluator {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        check_len(theta.len(), self.dim)?;
        match &mut self.inner {
            EvaluatorBackend::InProcess {
                model,
                propto,
                jacobian,
                ..
            } => {
                let lp = model
                    .log_density(theta, *propto, *jacobian)
                    .map_err(map_bs_error)?;
                classify_lp_oracle(lp)
            }
            EvaluatorBackend::Worker(client) => client
                .log_density(theta)
                .map_err(OracleError::from)?
                .into_oracle_result(),
        }
    }

    fn constrain(
        &mut self,
        theta_unc: &[f64],
        include_tp: bool,
        include_gq: bool,
        substream: Option<&mut Substream>,
        out: &mut [f64],
    ) -> Result<(), OracleError> {
        check_len(theta_unc.len(), self.dim)?;

        match &mut self.inner {
            EvaluatorBackend::InProcess { model, gq_rng, .. } => {
                if !include_gq {
                    return model
                        .param_constrain(theta_unc, include_tp, false, None, out)
                        .map_err(map_bs_error);
                }
                if let Some(sub) = substream {
                    let seed = sub.next_u32();
                    let mut one_shot = model.new_rng(seed).map_err(map_bs_error)?;
                    model
                        .param_constrain(theta_unc, include_tp, true, Some(&mut one_shot), out)
                        .map_err(map_bs_error)
                } else {
                    if gq_rng.is_none() {
                        *gq_rng = Some(model.new_rng(self.gq_seed).map_err(map_bs_error)?);
                    }
                    model
                        .param_constrain(theta_unc, include_tp, true, gq_rng.as_mut(), out)
                        .map_err(map_bs_error)
                }
            }
            EvaluatorBackend::Worker(client) => {
                let gq_seed = if include_gq {
                    let seed = if let Some(sub) = substream {
                        sub.next_u32()
                    } else {
                        let s = self.gq_seed.wrapping_add(self.gq_draw_index);
                        self.gq_draw_index = self.gq_draw_index.wrapping_add(1);
                        s
                    };
                    Some(seed)
                } else {
                    None
                };
                client
                    .constrain_into(theta_unc, include_tp, include_gq, gq_seed, out)
                    .map_err(OracleError::from)
            }
        }
    }
}

impl GradEvaluator for BridgeStanEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_len(theta.len(), self.dim)?;
        check_len(grad_out.len(), self.dim)?;
        match &mut self.inner {
            EvaluatorBackend::InProcess {
                model,
                propto,
                jacobian,
                ..
            } => {
                let lp = model
                    .log_density_gradient(theta, *propto, *jacobian, grad_out)
                    .map_err(map_bs_error)?;
                let outcome = classify_lp_oracle(lp)?;
                if matches!(outcome, EvalOutcome::Finite(_)) && !all_finite(grad_out) {
                    return Err(OracleError::NonFiniteOutput {
                        detail: "gradient contains non-finite values".to_owned(),
                    });
                }
                Ok(outcome)
            }
            EvaluatorBackend::Worker(client) => client
                .log_density_grad_into(theta, grad_out)
                .map_err(OracleError::from)?
                .into_oracle_result(),
        }
    }
}

impl HvpEvaluator for BridgeStanEvaluator {
    fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_len(theta.len(), self.dim)?;
        check_len(v.len(), self.dim)?;
        check_len(hvp_out.len(), self.dim)?;
        match &mut self.inner {
            EvaluatorBackend::InProcess {
                model,
                propto,
                jacobian,
                ..
            } => {
                let lp = model
                    .log_density_hvp(theta, v, *propto, *jacobian, hvp_out)
                    .map_err(map_bs_error)?;
                let outcome = classify_lp_oracle(lp)?;
                if matches!(outcome, EvalOutcome::Finite(_)) && !all_finite(hvp_out) {
                    return Err(OracleError::NonFiniteOutput {
                        detail: "hvp contains non-finite values".to_owned(),
                    });
                }
                Ok(outcome)
            }
            EvaluatorBackend::Worker(client) => {
                let outcome = client
                    .log_density_hvp(theta, v)
                    .map_err(OracleError::from)?
                    .into_oracle_result()?;
                match outcome {
                    EvalOutcome::Finite((lp, hvp)) => {
                        check_len(hvp.len(), self.dim)?;
                        hvp_out.copy_from_slice(&hvp);
                        Ok(EvalOutcome::Finite(lp))
                    }
                    EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
                }
            }
        }
    }
}

impl HessianEvaluator for BridgeStanEvaluator {
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let hess_len =
            self.dim
                .checked_mul(self.dim)
                .ok_or_else(|| OracleError::BackendFailure {
                    message: "dim * dim overflow".to_owned(),
                })?;
        check_len(theta.len(), self.dim)?;
        check_len(grad_out.len(), self.dim)?;
        check_len(hessian_out.len(), hess_len)?;
        match &mut self.inner {
            EvaluatorBackend::InProcess {
                model,
                propto,
                jacobian,
                ..
            } => {
                let lp = model
                    .log_density_hessian(theta, *propto, *jacobian, grad_out, hessian_out)
                    .map_err(map_bs_error)?;
                let outcome = classify_lp_oracle(lp)?;
                if matches!(outcome, EvalOutcome::Finite(_))
                    && (!all_finite(grad_out) || !all_finite(hessian_out))
                {
                    return Err(OracleError::NonFiniteOutput {
                        detail: "gradient or hessian contains non-finite values".to_owned(),
                    });
                }
                Ok(outcome)
            }
            EvaluatorBackend::Worker(client) => {
                let outcome = client
                    .log_density_hessian(theta)
                    .map_err(OracleError::from)?
                    .into_oracle_result()?;
                match outcome {
                    EvalOutcome::Finite((lp, grad, hess)) => {
                        check_len(grad.len(), self.dim)?;
                        check_len(hess.len(), hess_len)?;
                        grad_out.copy_from_slice(&grad);
                        hessian_out.copy_from_slice(&hess);
                        Ok(EvalOutcome::Finite(lp))
                    }
                    EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
                }
            }
        }
    }
}

impl BatchLogDensityEvaluator for BridgeStanEvaluator {
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        let expected_flat =
            n_states
                .checked_mul(self.dim)
                .ok_or_else(|| OracleError::BackendFailure {
                    message: "n_states * dim overflow".to_owned(),
                })?;
        check_len(states_flat.len(), expected_flat)?;
        check_len(lps_out.len(), n_states)?;

        match &mut self.inner {
            EvaluatorBackend::InProcess {
                model,
                propto,
                jacobian,
                ..
            } => {
                for (i, slot) in lps_out.iter_mut().enumerate() {
                    let start = i * self.dim;
                    let theta = &states_flat[start..start + self.dim];
                    let lp = model
                        .log_density(theta, *propto, *jacobian)
                        .map_err(map_bs_error)?;
                    *slot = classify_lp_oracle(lp)?;
                }
                Ok(())
            }
            EvaluatorBackend::Worker(client) => {
                let wire = client
                    .log_density_batch(states_flat, n_states)
                    .map_err(OracleError::from)?;
                check_len(wire.len(), n_states)?;
                for (dst, src) in lps_out.iter_mut().zip(wire) {
                    *dst = src.into_oracle_result()?;
                }
                Ok(())
            }
        }
    }
}

fn resolve_normalization(
    propto: bool,
    attestation: Option<&ConstantAttestation>,
) -> Result<NormalizationProvenance, BridgeStanError> {
    if propto {
        if matches!(attestation, Some(ConstantAttestation::Exact { .. })) {
            return Err(BridgeStanError::InvalidConfig(
                "cannot attest Exact normalization when propto == true".to_owned(),
            ));
        }
        return Ok(NormalizationProvenance::Unnormalized);
    }

    match attestation {
        None => Ok(NormalizationProvenance::Unknown),
        Some(ConstantAttestation::Exact { .. }) => Ok(NormalizationProvenance::Exact),
        Some(ConstantAttestation::KnownRelative { ref_id, .. }) => {
            Ok(NormalizationProvenance::KnownRelative {
                ref_id: ref_id.clone(),
            })
        }
    }
}

fn check_len(actual: usize, expected: usize) -> Result<(), OracleError> {
    if actual != expected {
        return Err(OracleError::DimensionMismatch { expected, actual });
    }
    Ok(())
}

fn classify_lp_oracle(lp: f64) -> Result<EvalOutcome<f64>, OracleError> {
    if lp.is_finite() {
        Ok(EvalOutcome::Finite(lp))
    } else if lp == f64::NEG_INFINITY {
        Ok(EvalOutcome::OutsideSupport)
    } else {
        Err(OracleError::NonFiniteOutput {
            detail: format!("BridgeStan returned non-finite log_density: {lp}"),
        })
    }
}

fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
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

/// Translates recoverable Stan domain rejections (`OracleError::DomainError` and
/// `OracleError::Eval(EvalError::DomainError | EvalError::OutsideSupport)`) into
/// [`EvalOutcome::OutsideSupport`] while propagating all fatal errors unchanged.
#[inline]
fn translate_stan_domain_result(
    res: Result<EvalOutcome<f64>, OracleError>,
) -> Result<EvalOutcome<f64>, OracleError> {
    match res {
        Err(
            OracleError::DomainError { .. }
            | OracleError::Eval(EvalError::DomainError { .. } | EvalError::OutsideSupport),
        ) => Ok(EvalOutcome::OutsideSupport),
        other => other,
    }
}

/// Adapter wrapping a [`DensityOracle`] (such as [`BridgeStanOracle`]) so that recoverable
/// Stan domain rejections (`OracleError::DomainError`) are mapped to
/// [`EvalOutcome::OutsideSupport`], while fatal errors (`WrongThread`, `Cancelled`,
/// `BackendFailure`, `DimensionMismatch`, `NonFiniteOutput`) still propagate cleanly.
#[derive(Debug)]
pub struct StanDomainAdapter<O> {
    inner: O,
}

impl<O> StanDomainAdapter<O> {
    /// Wrap `inner` in a [`StanDomainAdapter`].
    #[must_use]
    pub const fn new(inner: O) -> Self {
        Self { inner }
    }
}

/// Evaluator wrapper produced by [`StanDomainAdapter`].
#[derive(Debug)]
pub struct StanDomainEvaluator<E> {
    inner: E,
}

impl<O: LocalOracle> LocalOracle for StanDomainAdapter<O> {
    fn descriptor(&self) -> OracleDescriptor {
        self.inner.descriptor()
    }
}

impl<O: DensityOracle> DensityOracle for StanDomainAdapter<O> {
    type Evaluator<'a>
        = StanDomainEvaluator<O::Evaluator<'a>>
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(StanDomainEvaluator {
            inner: self.inner.acquire_evaluator()?,
        })
    }
}

impl<O: SyncOracle> SyncOracle for StanDomainAdapter<O> {
    type WorkerEvaluator = StanDomainEvaluator<O::WorkerEvaluator>;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(StanDomainEvaluator {
            inner: self.inner.spawn_worker_evaluator()?,
        })
    }
}

impl<E: DensityEvaluator> DensityEvaluator for StanDomainEvaluator<E> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        translate_stan_domain_result(self.inner.log_density(theta))
    }

    fn constrain(
        &mut self,
        theta_unc: &[f64],
        include_tp: bool,
        include_gq: bool,
        substream: Option<&mut Substream>,
        out: &mut [f64],
    ) -> Result<(), OracleError> {
        self.inner
            .constrain(theta_unc, include_tp, include_gq, substream, out)
    }
}

impl<E: GradEvaluator> GradEvaluator for StanDomainEvaluator<E> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        translate_stan_domain_result(self.inner.log_density_grad(theta, grad_out))
    }
}

impl<E: HvpEvaluator> HvpEvaluator for StanDomainEvaluator<E> {
    fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        translate_stan_domain_result(self.inner.log_density_hvp(theta, v, hvp_out))
    }
}

impl<E: HessianEvaluator> HessianEvaluator for StanDomainEvaluator<E> {
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        translate_stan_domain_result(self.inner.log_density_hessian(theta, grad_out, hessian_out))
    }
}

//! Isolated `numenomics-stan-worker` process-pool IPC client and handshake verification.
//!
//! Used by default for non-`STAN_THREADS` `BridgeStan` libraries so each worker has its own
//! OS address space and isolated Stan Math `AutodiffStackStorage`. Never invokes
//! `std::env::current_exe()`.

use std::fmt;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use numenomics_core::oracle::{EvalOutcome, OracleError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::abi::{BridgeStanAbiVersion, BridgeStanBuildFlags, BridgeStanError};
use crate::sha256::{sha256_file_hex, sha256_hex};

/// Current JSON-lines IPC protocol version between parent and `numenomics-stan-worker`.
pub const WORKER_PROTOCOL_VERSION: u32 = 1;

/// Environment variable overriding the `numenomics-stan-worker` binary path.
pub const WORKER_BIN_ENV_VAR: &str = "NUMENOMICS_STAN_WORKER";

/// Canonical helper binary name.
#[must_use]
pub fn worker_binary_filename() -> String {
    format!("numenomics-stan-worker{}", std::env::consts::EXE_SUFFIX)
}

/// Configuration for the isolated `numenomics-stan-worker` process pool.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StanPoolConfig {
    /// Explicit path to the `numenomics-stan-worker` binary (highest discovery priority).
    pub worker_binary: Option<PathBuf>,
    /// Optional additional search directories (e.g., wheel bin / JLL artifact / R package `exec/`).
    pub search_dirs: Vec<PathBuf>,
}

/// Errors produced by `numenomics-stan-worker` discovery, startup handshake, or IPC.
#[derive(Debug, Error)]
pub enum WorkerError {
    /// Could not locate `numenomics-stan-worker` via config, env var, search dirs, or `PATH`.
    #[error("numenomics-stan-worker binary not found (checked config, {WORKER_BIN_ENV_VAR}, search dirs, and PATH)")]
    BinaryNotFound,
    /// Failed to spawn or communicate with the worker process.
    #[error("worker process I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Failed to serialize/deserialize a JSON-lines protocol frame.
    #[error("worker protocol JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Worker exited or closed stdout unexpectedly.
    #[error("worker closed connection unexpectedly")]
    UnexpectedEof,
    /// Handshake field mismatch between parent expectation and worker response.
    #[error("worker handshake mismatch on `{field}`: expected `{expected}`, got `{actual}`")]
    HandshakeMismatch {
        /// Mismatched handshake field name.
        field: &'static str,
        /// Parent-expected value.
        expected: String,
        /// Worker-reported value.
        actual: String,
    },
    /// Worker returned a protocol or model error.
    #[error("worker error: {0}")]
    RemoteError(String),
    /// Worker returned a recoverable Stan domain error.
    #[error("worker model domain error: {0}")]
    DomainError(String),
}

impl From<WorkerError> for OracleError {
    fn from(err: WorkerError) -> Self {
        match err {
            WorkerError::DomainError(message) => Self::DomainError { message },
            other => Self::BackendFailure {
                message: other.to_string(),
            },
        }
    }
}

/// Discover the `numenomics-stan-worker` binary without ever calling `std::env::current_exe()`.
///
/// Strict discovery order:
/// 1. Explicit `config.worker_binary`
/// 2. `NUMENOMICS_STAN_WORKER` environment variable
/// 3. Configured `config.search_dirs` (co-located package binary directories)
/// 4. `PATH` lookup for `numenomics-stan-worker`
///
/// # Errors
/// Returns [`WorkerError::BinaryNotFound`] if no existing worker executable is found.
pub fn discover_worker_binary(config: &StanPoolConfig) -> Result<PathBuf, WorkerError> {
    if let Some(explicit) = &config.worker_binary {
        if explicit.is_file() {
            return Ok(explicit.clone());
        }
        return Err(WorkerError::BinaryNotFound);
    }

    if let Some(env_path) = std::env::var_os(WORKER_BIN_ENV_VAR)
        && !env_path.is_empty()
    {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
    }

    let bin_name = worker_binary_filename();
    for dir in &config.search_dirs {
        let candidate = dir.join(&bin_name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(&bin_name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    Err(WorkerError::BinaryNotFound)
}

/// Compute SHA-256 hex digest of `BridgeStan` data JSON (inline literal or `.json` file path).
///
/// # Errors
/// Returns [`BridgeStanError::Io`] if `data_json` points to an unreadable `.json` file.
pub fn compute_data_json_sha256(data_json: Option<&str>) -> Result<String, BridgeStanError> {
    match data_json {
        None | Some("") => Ok(sha256_hex(b"")),
        Some(s) => {
            let p = Path::new(s);
            if p.extension().and_then(|e| e.to_str()) == Some("json") && p.is_file() {
                Ok(sha256_file_hex(p)?)
            } else {
                Ok(sha256_hex(s.as_bytes()))
            }
        }
    }
}

/// Compute deterministic SHA-256 hex digest of the unconstrained parameter names list.
#[must_use]
pub fn compute_param_names_hash(names: &[String]) -> String {
    sha256_hex(names.join(",").as_bytes())
}

/// Startup handshake request sent from parent to `numenomics-stan-worker`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerHandshakeRequest {
    /// IPC protocol version (`WORKER_PROTOCOL_VERSION`).
    pub protocol_version: u32,
    /// Canonical path to the `BridgeStan` shared library.
    pub library_path: String,
    /// SHA-256 hex digest of the shared library file on disk.
    pub library_sha256: String,
    /// Expected `BridgeStan` ABI version.
    pub abi_version: BridgeStanAbiVersion,
    /// Optional data JSON string or `.json` path.
    pub data_json: Option<String>,
    /// SHA-256 hex digest of the data JSON payload/file.
    pub data_json_sha256: String,
    /// Seed for `transformed data` RNG (strictly distinct from `generated quantities` seed).
    pub model_construction_seed: u32,
    /// Expected unconstrained parameter dimension.
    pub unc_dim: usize,
    /// Expected constrained parameter dimension (excluding TP/GQ).
    pub constrained_dim: usize,
    /// SHA-256 hex digest of comma-separated unconstrained parameter names.
    pub param_names_hash: String,
    /// `BridgeStan` `propto` density flag.
    pub propto: bool,
    /// `BridgeStan` `jacobian` density flag.
    pub jacobian: bool,
}

/// Startup handshake acknowledgement returned by `numenomics-stan-worker`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerHandshakeResponse {
    /// Worker IPC protocol version.
    pub protocol_version: u32,
    /// Canonical path loaded by the worker.
    pub library_path: String,
    /// SHA-256 hex digest computed by the worker from the library file on disk.
    pub library_sha256: String,
    /// `BridgeStan` ABI version read from the loaded library.
    pub abi_version: BridgeStanAbiVersion,
    /// SHA-256 hex digest computed by the worker from `data_json`.
    pub data_json_sha256: String,
    /// `model_construction_seed` passed to `bs_model_construct`.
    pub model_construction_seed: u32,
    /// Unconstrained dimension reported by `bs_param_unc_num`.
    pub unc_dim: usize,
    /// Constrained dimension reported by `bs_param_num(false, false)`.
    pub constrained_dim: usize,
    /// SHA-256 hex digest of unconstrained parameter names reported by the worker.
    pub param_names_hash: String,
    /// `propto` flag active in the worker.
    pub propto: bool,
    /// `jacobian` flag active in the worker.
    pub jacobian: bool,
    /// Build flags parsed from `bs_model_info()`.
    pub build_flags: BridgeStanBuildFlags,
    /// Model name reported by the worker.
    pub model_name: String,
    /// Unconstrained parameter names reported by the worker.
    pub param_unc_names: Vec<String>,
}

/// Verify that every handshake field reported by the worker matches 100%.
///
/// # Errors
/// Returns [`WorkerError::HandshakeMismatch`] on the first differing field.
pub fn verify_handshake(
    expected: &WorkerHandshakeRequest,
    actual: &WorkerHandshakeResponse,
) -> Result<(), WorkerError> {
    macro_rules! check_field {
        ($field:ident) => {
            if expected.$field != actual.$field {
                return Err(WorkerError::HandshakeMismatch {
                    field: stringify!($field),
                    expected: format!("{:?}", expected.$field),
                    actual: format!("{:?}", actual.$field),
                });
            }
        };
    }

    check_field!(protocol_version);
    check_field!(library_path);
    check_field!(library_sha256);
    check_field!(abi_version);
    check_field!(data_json_sha256);
    check_field!(model_construction_seed);
    check_field!(unc_dim);
    check_field!(constrained_dim);
    check_field!(param_names_hash);
    check_field!(propto);
    check_field!(jacobian);

    Ok(())
}

/// Decoded `(log_density, gradient, hessian)` payload returned by [`WorkerClient::log_density_hessian`].
pub type HessianEvalPayload = (f64, Vec<f64>, Vec<f64>);

/// Encode a slice of `f64` as exact IEEE-754 `u64` bit patterns for bit-for-bit lossless IPC.
#[must_use]
pub fn encode_f64_bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().copied().map(f64::to_bits).collect()
}

/// Decode exact IEEE-754 `u64` bit patterns back into `f64`.
#[must_use]
pub fn decode_f64_bits(bits: &[u64]) -> Vec<f64> {
    bits.iter().copied().map(f64::from_bits).collect()
}

/// JSON-safe representation of [`EvalOutcome`] (avoids non-JSON `-inf`/`NaN` floats).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireEvalOutcome<T> {
    /// Finite valid evaluation.
    Finite(T),
    /// Point lies outside target support (`log_density == -inf`).
    OutsideSupport,
    /// Non-finite numerical output (`NaN` or `+inf`).
    NonFiniteOutput {
        /// Diagnostic detail.
        detail: String,
    },
}

impl<T> WireEvalOutcome<T> {
    /// Map the inner finite payload.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> WireEvalOutcome<U> {
        match self {
            Self::Finite(v) => WireEvalOutcome::Finite(f(v)),
            Self::OutsideSupport => WireEvalOutcome::OutsideSupport,
            Self::NonFiniteOutput { detail } => WireEvalOutcome::NonFiniteOutput { detail },
        }
    }

    /// Convert back to [`Result<EvalOutcome<T>, OracleError>`].
    ///
    /// # Errors
    /// Returns [`OracleError::NonFiniteOutput`] if the worker observed `NaN` or `+inf`.
    pub fn into_oracle_result(self) -> Result<EvalOutcome<T>, OracleError> {
        match self {
            Self::Finite(v) => Ok(EvalOutcome::Finite(v)),
            Self::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
            Self::NonFiniteOutput { detail } => Err(OracleError::NonFiniteOutput { detail }),
        }
    }
}

/// Request messages sent from parent to `numenomics-stan-worker`.
///
/// All floating-point coordinates are transmitted as exact IEEE-754 `u64` bit patterns
/// so IPC round-trips are 100% bit-for-bit lossless.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum WorkerRequest {
    /// Mandatory startup handshake.
    Handshake(WorkerHandshakeRequest),
    /// Scalar `log_density`.
    LogDensity {
        /// Unconstrained parameter vector (IEEE-754 `f64` bits).
        theta_bits: Vec<u64>,
    },
    /// `log_density` + gradient.
    LogDensityGrad {
        /// Unconstrained parameter vector (IEEE-754 `f64` bits).
        theta_bits: Vec<u64>,
    },
    /// `log_density` + gradient + dense Hessian.
    LogDensityHessian {
        /// Unconstrained parameter vector (IEEE-754 `f64` bits).
        theta_bits: Vec<u64>,
    },
    /// `log_density` + Hessian-vector product.
    LogDensityHvp {
        /// Unconstrained parameter vector (IEEE-754 `f64` bits).
        theta_bits: Vec<u64>,
        /// Direction vector (IEEE-754 `f64` bits).
        v_bits: Vec<u64>,
    },
    /// Batched scalar `log_density` over `n_states` packed vectors.
    LogDensityBatch {
        /// Packed `[n_states * unc_dim]` unconstrained coordinates (IEEE-754 `f64` bits).
        states_flat_bits: Vec<u64>,
        /// Number of states in batch.
        n_states: usize,
    },
    /// Unconstrained -> constrained transform.
    Constrain {
        /// Unconstrained parameter vector (IEEE-754 `f64` bits).
        theta_unc_bits: Vec<u64>,
        /// Include transformed parameters.
        include_tp: bool,
        /// Include generated quantities.
        include_gq: bool,
        /// Optional `bs_rng*` seed for generated quantities (strictly separate from `model_construction_seed`).
        gq_seed: Option<u32>,
    },
    /// Constrained -> unconstrained transform.
    Unconstrain {
        /// Constrained parameter vector (IEEE-754 `f64` bits).
        theta_bits: Vec<u64>,
    },
    /// Graceful worker shutdown.
    Shutdown,
}

/// Response messages sent from `numenomics-stan-worker` to parent.
///
/// All floating-point outputs are transmitted as exact IEEE-754 `u64` bit patterns.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum WorkerResponse {
    /// Handshake acknowledgement.
    HandshakeAck(WorkerHandshakeResponse),
    /// Result of `LogDensity` (IEEE-754 `f64` bits).
    LogDensity(WireEvalOutcome<u64>),
    /// Result of `LogDensityGrad` (`lp_bits`, `grad_bits`).
    LogDensityGrad(WireEvalOutcome<(u64, Vec<u64>)>),
    /// Result of `LogDensityHessian` (`lp_bits`, `grad_bits`, `hess_bits`).
    LogDensityHessian(WireEvalOutcome<(u64, Vec<u64>, Vec<u64>)>),
    /// Result of `LogDensityHvp` (`lp_bits`, `hvp_bits`).
    LogDensityHvp(WireEvalOutcome<(u64, Vec<u64>)>),
    /// Result of `LogDensityBatch` (IEEE-754 `f64` bits).
    LogDensityBatch(Vec<WireEvalOutcome<u64>>),
    /// Result of `Constrain` (IEEE-754 `f64` bits).
    Constrain(Vec<u64>),
    /// Result of `Unconstrain` (IEEE-754 `f64` bits).
    Unconstrain(Vec<u64>),
    /// Graceful shutdown acknowledgement.
    ShutdownAck,
    /// Recoverable model domain rejection.
    DomainError {
        /// Diagnostic message from Stan.
        message: String,
    },
    /// Fatal worker/protocol error.
    Error {
        /// Diagnostic message.
        message: String,
    },
}

/// Active IPC client connected to a single isolated `numenomics-stan-worker` child process.
pub struct WorkerClient {
    worker_binary: PathBuf,
    handshake: WorkerHandshakeRequest,
    ack: WorkerHandshakeResponse,
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
}

impl fmt::Debug for WorkerClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerClient")
            .field("worker_binary", &self.worker_binary)
            .field("pid", &self.child.id())
            .field("model_construction_seed", &self.handshake.model_construction_seed)
            .finish_non_exhaustive()
    }
}

impl WorkerClient {
    /// Spawn a `numenomics-stan-worker` child process and complete the mandatory startup handshake.
    ///
    /// # Errors
    /// Returns [`WorkerError`] if spawning fails, IPC fails, or any handshake field mismatches.
    pub fn spawn(
        worker_binary: PathBuf,
        handshake: WorkerHandshakeRequest,
    ) -> Result<Self, WorkerError> {
        let mut child = Command::new(&worker_binary)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;

        let Some(stdin_raw) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(WorkerError::RemoteError("missing child stdin pipe".to_owned()));
        };
        let Some(stdout_raw) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(WorkerError::RemoteError("missing child stdout pipe".to_owned()));
        };

        let mut stdin = BufWriter::new(stdin_raw);
        let mut stdout = BufReader::new(stdout_raw);
        let mut line_buf = String::new();

        let resp = send_recv(
            &mut stdin,
            &mut stdout,
            &mut line_buf,
            &WorkerRequest::Handshake(handshake.clone()),
        );

        let ack = match resp {
            Ok(WorkerResponse::HandshakeAck(ack)) => {
                if let Err(mismatch) = verify_handshake(&handshake, &ack) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(mismatch);
                }
                ack
            }
            Ok(WorkerResponse::Error { message }) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(WorkerError::RemoteError(message));
            }
            Ok(other) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(WorkerError::RemoteError(format!(
                    "unexpected response to Handshake: {other:?}"
                )));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        };

        Ok(Self {
            worker_binary,
            handshake,
            ack,
            child,
            stdin,
            stdout,
            line_buf,
        })
    }

    /// Return the OS process ID of the active child worker.
    #[must_use]
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Return the verified handshake acknowledgement from this worker.
    #[must_use]
    pub const fn handshake_ack(&self) -> &WorkerHandshakeResponse {
        &self.ack
    }

    /// Deterministically restart the worker process with the exact same handshake
    /// (including identical `model_construction_seed`), re-verifying all handshake fields.
    ///
    /// # Errors
    /// Returns [`WorkerError`] if respawning or handshake verification fails.
    pub fn restart(&mut self) -> Result<(), WorkerError> {
        self.terminate_child();
        let fresh = Self::spawn(self.worker_binary.clone(), self.handshake.clone())?;
        // Replace fields cleanly; `fresh` has its own child process.
        // We use `std::mem::replace` so dropping `old` runs `Drop` on an already-waited child.
        *self = fresh;
        Ok(())
    }

    fn round_trip(&mut self, req: &WorkerRequest) -> Result<WorkerResponse, WorkerError> {
        let resp = send_recv(&mut self.stdin, &mut self.stdout, &mut self.line_buf, req)?;
        match resp {
            WorkerResponse::DomainError { message } => Err(WorkerError::DomainError(message)),
            WorkerResponse::Error { message } => Err(WorkerError::RemoteError(message)),
            other => Ok(other),
        }
    }

    /// Evaluate scalar `log_density` in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density(&mut self, theta: &[f64]) -> Result<WireEvalOutcome<f64>, WorkerError> {
        match self.round_trip(&WorkerRequest::LogDensity {
            theta_bits: encode_f64_bits(theta),
        })? {
            WorkerResponse::LogDensity(out) => Ok(out.map(f64::from_bits)),
            other => Err(WorkerError::RemoteError(format!(
                "unexpected response to LogDensity: {other:?}"
            ))),
        }
    }

    /// Evaluate `log_density` and gradient in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density_grad(
        &mut self,
        theta: &[f64],
    ) -> Result<WireEvalOutcome<(f64, Vec<f64>)>, WorkerError> {
        match self.round_trip(&WorkerRequest::LogDensityGrad {
            theta_bits: encode_f64_bits(theta),
        })? {
            WorkerResponse::LogDensityGrad(out) => {
                Ok(out.map(|(lp, g)| (f64::from_bits(lp), decode_f64_bits(&g))))
            }
            other => Err(WorkerError::RemoteError(format!(
                "unexpected response to LogDensityGrad: {other:?}"
            ))),
        }
    }

    /// Evaluate `log_density`, gradient, and Hessian in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density_hessian(
        &mut self,
        theta: &[f64],
    ) -> Result<WireEvalOutcome<HessianEvalPayload>, WorkerError> {
        match self.round_trip(&WorkerRequest::LogDensityHessian {
            theta_bits: encode_f64_bits(theta),
        })? {
            WorkerResponse::LogDensityHessian(out) => Ok(out.map(|(lp, g, h)| {
                (
                    f64::from_bits(lp),
                    decode_f64_bits(&g),
                    decode_f64_bits(&h),
                )
            })),
            other => Err(WorkerError::RemoteError(format!(
                "unexpected response to LogDensityHessian: {other:?}"
            ))),
        }
    }

    /// Evaluate `log_density` and Hessian-vector product in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
    ) -> Result<WireEvalOutcome<(f64, Vec<f64>)>, WorkerError> {
        match self.round_trip(&WorkerRequest::LogDensityHvp {
            theta_bits: encode_f64_bits(theta),
            v_bits: encode_f64_bits(v),
        })? {
            WorkerResponse::LogDensityHvp(out) => {
                Ok(out.map(|(lp, hvp)| (f64::from_bits(lp), decode_f64_bits(&hvp))))
            }
            other => Err(WorkerError::RemoteError(format!(
                "unexpected response to LogDensityHvp: {other:?}"
            ))),
        }
    }

    /// Evaluate a batch of `n_states` packed unconstrained points in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
    ) -> Result<Vec<WireEvalOutcome<f64>>, WorkerError> {
        match self.round_trip(&WorkerRequest::LogDensityBatch {
            states_flat_bits: encode_f64_bits(states_flat),
            n_states,
        })? {
            WorkerResponse::LogDensityBatch(outs) => {
                Ok(outs.into_iter().map(|o| o.map(f64::from_bits)).collect())
            }
            other => Err(WorkerError::RemoteError(format!(
                "unexpected response to LogDensityBatch: {other:?}"
            ))),
        }
    }

    /// Evaluate `bs_param_constrain` in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn constrain(
        &mut self,
        theta_unc: &[f64],
        include_tp: bool,
        include_gq: bool,
        gq_seed: Option<u32>,
    ) -> Result<Vec<f64>, WorkerError> {
        match self.round_trip(&WorkerRequest::Constrain {
            theta_unc_bits: encode_f64_bits(theta_unc),
            include_tp,
            include_gq,
            gq_seed,
        })? {
            WorkerResponse::Constrain(vals) => Ok(decode_f64_bits(&vals)),
            other => Err(WorkerError::RemoteError(format!(
                "unexpected response to Constrain: {other:?}"
            ))),
        }
    }

    /// Evaluate `bs_param_unconstrain` in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn unconstrain(&mut self, theta: &[f64]) -> Result<Vec<f64>, WorkerError> {
        match self.round_trip(&WorkerRequest::Unconstrain {
            theta_bits: encode_f64_bits(theta),
        })? {
            WorkerResponse::Unconstrain(vals) => Ok(decode_f64_bits(&vals)),
            other => Err(WorkerError::RemoteError(format!(
                "unexpected response to Unconstrain: {other:?}"
            ))),
        }
    }

    fn terminate_child(&mut self) {
        let _ = send_recv(
            &mut self.stdin,
            &mut self.stdout,
            &mut self.line_buf,
            &WorkerRequest::Shutdown,
        );
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for WorkerClient {
    fn drop(&mut self) {
        self.terminate_child();
    }
}

fn send_recv(
    stdin: &mut BufWriter<ChildStdin>,
    stdout: &mut BufReader<ChildStdout>,
    line_buf: &mut String,
    req: &WorkerRequest,
) -> Result<WorkerResponse, WorkerError> {
    serde_json::to_writer(&mut *stdin, req)?;
    stdin.write_all(b"\n")?;
    stdin.flush()?;

    line_buf.clear();
    let n = stdout.read_line(line_buf)?;
    if n == 0 {
        return Err(WorkerError::UnexpectedEof);
    }
    let resp: WorkerResponse = serde_json::from_str(line_buf.trim_end())?;
    Ok(resp)
}

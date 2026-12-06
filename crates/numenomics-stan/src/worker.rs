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

/// Current IPC protocol version between parent and `numenomics-stan-worker`.
///
/// Protocol v2 uses JSON-lines for the one-time startup handshake and compact
/// little-endian binary framing (prefixed by [`BINARY_FRAME_SYNC`]) for all
/// post-handshake evaluation requests and responses.
pub const WORKER_PROTOCOL_VERSION: u32 = 2;

/// 8-byte binary frame sync marker with non-ASCII bytes (`0x00`, `0xFF`) so arbitrary
/// printable ASCII Stan `print(...)` stdout noise can never collide with a frame header.
pub const BINARY_FRAME_SYNC: [u8; 8] = [0x00, 0xFF, b'N', b'M', b'X', b'B', b'1', 0x0A];

/// Maximum binary frame payload size (256 MiB) accepted by client and worker.
const MAX_BINARY_FRAME_BYTES: usize = 256 * 1024 * 1024;

/// Binary request/response opcode constants shared between parent client and worker binary.
pub mod wire_op {
    /// Request: scalar `log_density`.
    pub const REQ_LOG_DENSITY: u8 = 1;
    /// Request: `log_density` + gradient.
    pub const REQ_LOG_DENSITY_GRAD: u8 = 2;
    /// Request: `log_density` + gradient + Hessian.
    pub const REQ_LOG_DENSITY_HESSIAN: u8 = 3;
    /// Request: `log_density` + Hessian-vector product.
    pub const REQ_LOG_DENSITY_HVP: u8 = 4;
    /// Request: batched scalar `log_density`.
    pub const REQ_LOG_DENSITY_BATCH: u8 = 5;
    /// Request: unconstrained -> constrained transform.
    pub const REQ_CONSTRAIN: u8 = 6;
    /// Request: constrained -> unconstrained transform.
    pub const REQ_UNCONSTRAIN: u8 = 7;
    /// Request: graceful shutdown.
    pub const REQ_SHUTDOWN: u8 = 8;

    /// Response: scalar `log_density`.
    pub const RESP_LOG_DENSITY: u8 = 1;
    /// Response: `log_density` + gradient.
    pub const RESP_LOG_DENSITY_GRAD: u8 = 2;
    /// Response: `log_density` + gradient + Hessian.
    pub const RESP_LOG_DENSITY_HESSIAN: u8 = 3;
    /// Response: `log_density` + Hessian-vector product.
    pub const RESP_LOG_DENSITY_HVP: u8 = 4;
    /// Response: batched scalar `log_density`.
    pub const RESP_LOG_DENSITY_BATCH: u8 = 5;
    /// Response: constrained vector.
    pub const RESP_CONSTRAIN: u8 = 6;
    /// Response: unconstrained vector.
    pub const RESP_UNCONSTRAIN: u8 = 7;
    /// Response: graceful shutdown acknowledgement.
    pub const RESP_SHUTDOWN_ACK: u8 = 8;
    /// Response: recoverable Stan model domain error.
    pub const RESP_DOMAIN_ERROR: u8 = 9;
    /// Response: fatal worker/protocol error.
    pub const RESP_ERROR: u8 = 10;

    /// Outcome tag: finite valid evaluation.
    pub const OUTCOME_FINITE: u8 = 0;
    /// Outcome tag: outside target support (`-inf`).
    pub const OUTCOME_OUTSIDE_SUPPORT: u8 = 1;
    /// Outcome tag: non-finite numerical output (`NaN` or `+inf`).
    pub const OUTCOME_NON_FINITE: u8 = 2;
}

/// Begin a new binary frame in `buf` with [`BINARY_FRAME_SYNC`], a 4-byte length placeholder,
/// and `opcode`.
pub fn begin_binary_frame(buf: &mut Vec<u8>, opcode: u8) {
    buf.clear();
    buf.extend_from_slice(&BINARY_FRAME_SYNC);
    buf.extend_from_slice(&[0_u8; 4]);
    buf.push(opcode);
}

/// Append a length-prefixed `f64` slice in raw little-endian IEEE-754 bytes.
///
/// # Errors
/// Returns [`WorkerError::RemoteError`] if `xs.len()` exceeds `u32::MAX`.
pub fn push_f64_slice(buf: &mut Vec<u8>, xs: &[f64]) -> Result<(), WorkerError> {
    let count = u32::try_from(xs.len())
        .map_err(|_| WorkerError::RemoteError("f64 slice length exceeds u32::MAX".to_owned()))?;
    buf.extend_from_slice(&count.to_le_bytes());
    buf.reserve(xs.len().saturating_mul(8));
    for &x in xs {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    Ok(())
}

/// Append a length-prefixed UTF-8 string.
///
/// # Errors
/// Returns [`WorkerError::RemoteError`] if `s.len()` exceeds `u32::MAX`.
pub fn push_str(buf: &mut Vec<u8>, s: &str) -> Result<(), WorkerError> {
    let len = u32::try_from(s.len())
        .map_err(|_| WorkerError::RemoteError("string length exceeds u32::MAX".to_owned()))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Patch the 4-byte payload length header in `buf`, write the complete frame to `writer`,
/// and flush.
///
/// # Errors
/// Returns [`WorkerError::Io`] on write/flush failure or [`WorkerError::RemoteError`] if the
/// payload exceeds [`MAX_BINARY_FRAME_BYTES`].
pub fn finish_and_write_binary_frame<W: Write>(
    writer: &mut W,
    buf: &mut [u8],
) -> Result<(), WorkerError> {
    let header_len = BINARY_FRAME_SYNC.len() + 4;
    if buf.len() < header_len {
        return Err(WorkerError::RemoteError(
            "binary frame buffer missing header".to_owned(),
        ));
    }
    let payload_len = buf.len() - header_len;
    if payload_len > MAX_BINARY_FRAME_BYTES {
        return Err(WorkerError::RemoteError(format!(
            "binary frame payload size {payload_len} exceeds max {MAX_BINARY_FRAME_BYTES}"
        )));
    }
    let len_u32 = u32::try_from(payload_len).map_err(|_| {
        WorkerError::RemoteError("binary frame payload exceeds u32::MAX".to_owned())
    })?;
    buf[BINARY_FRAME_SYNC.len()..header_len].copy_from_slice(&len_u32.to_le_bytes());
    writer.write_all(buf)?;
    writer.flush()?;
    Ok(())
}

/// Scan `reader` past any non-protocol stdout noise until [`BINARY_FRAME_SYNC`], then read
/// the length-prefixed payload into `payload_out`.
///
/// Returns `Ok(true)` when a frame was read, or `Ok(false)` on clean EOF before the next sync
/// marker.
///
/// # Errors
/// Returns [`WorkerError::Io`], [`WorkerError::UnexpectedEof`], or [`WorkerError::RemoteError`].
pub fn read_binary_frame<R: BufRead>(
    reader: &mut R,
    payload_out: &mut Vec<u8>,
) -> Result<bool, WorkerError> {
    let mut matched = 0_usize;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return if matched == 0 {
                Ok(false)
            } else {
                Err(WorkerError::UnexpectedEof)
            };
        }

        let mut consumed = 0_usize;
        if matched == 0 {
            if let Some(pos) = buf.iter().position(|&b| b == BINARY_FRAME_SYNC[0]) {
                consumed = pos + 1;
                matched = 1;
            } else {
                let len = buf.len();
                reader.consume(len);
                continue;
            }
        }

        while consumed < buf.len() && matched < BINARY_FRAME_SYNC.len() {
            let b = buf[consumed];
            consumed += 1;
            if b == BINARY_FRAME_SYNC[matched] {
                matched += 1;
            } else {
                // All 8 bytes of BINARY_FRAME_SYNC are distinct, so fallback is 1 iff b == sync[0].
                matched = usize::from(b == BINARY_FRAME_SYNC[0]);
            }
        }
        reader.consume(consumed);
        if matched == BINARY_FRAME_SYNC.len() {
            break;
        }
    }

    let mut len_bytes = [0_u8; 4];
    match reader.read_exact(&mut len_bytes) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            return Err(WorkerError::UnexpectedEof);
        }
        Err(e) => return Err(WorkerError::Io(e)),
    }
    let payload_len = usize::try_from(u32::from_le_bytes(len_bytes))
        .map_err(|_| WorkerError::RemoteError("binary frame length overflow".to_owned()))?;
    if payload_len == 0 || payload_len > MAX_BINARY_FRAME_BYTES {
        return Err(WorkerError::RemoteError(format!(
            "invalid binary frame payload length: {payload_len}"
        )));
    }
    payload_out.resize(payload_len, 0);
    match reader.read_exact(payload_out) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Err(WorkerError::UnexpectedEof),
        Err(e) => Err(WorkerError::Io(e)),
    }
}

/// Zero-copy cursor for decoding compact little-endian binary frame payloads.
#[derive(Clone, Debug)]
pub struct BinaryCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinaryCursor<'a> {
    /// Create a cursor over a binary frame payload.
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// Read a single `u8`.
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] if the payload is truncated.
    pub fn read_u8(&mut self) -> Result<u8, WorkerError> {
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| WorkerError::RemoteError("truncated binary frame (u8)".to_owned()))?;
        self.pos += 1;
        Ok(b)
    }

    /// Read a little-endian `u32`.
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] if the payload is truncated.
    pub fn read_u32(&mut self) -> Result<u32, WorkerError> {
        let end = self.pos.checked_add(4).ok_or_else(|| {
            WorkerError::RemoteError("binary frame cursor overflow (u32)".to_owned())
        })?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| WorkerError::RemoteError("truncated binary frame (u32)".to_owned()))?;
        self.pos = end;
        let arr: [u8; 4] = slice
            .try_into()
            .map_err(|_| WorkerError::RemoteError("truncated binary frame (u32)".to_owned()))?;
        Ok(u32::from_le_bytes(arr))
    }

    /// Read a little-endian IEEE-754 `f64`.
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] if the payload is truncated.
    pub fn read_f64(&mut self) -> Result<f64, WorkerError> {
        let end = self.pos.checked_add(8).ok_or_else(|| {
            WorkerError::RemoteError("binary frame cursor overflow (f64)".to_owned())
        })?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| WorkerError::RemoteError("truncated binary frame (f64)".to_owned()))?;
        self.pos = end;
        let arr: [u8; 8] = slice
            .try_into()
            .map_err(|_| WorkerError::RemoteError("truncated binary frame (f64)".to_owned()))?;
        Ok(f64::from_le_bytes(arr))
    }

    /// Read a length-prefixed `f64` vector into a reusable `out` buffer.
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] if the payload is truncated.
    pub fn read_f64_into(&mut self, out: &mut Vec<f64>) -> Result<(), WorkerError> {
        let count = usize::try_from(self.read_u32()?)
            .map_err(|_| WorkerError::RemoteError("binary frame f64 count overflow".to_owned()))?;
        let byte_len = count.checked_mul(8).ok_or_else(|| {
            WorkerError::RemoteError("binary frame f64 byte length overflow".to_owned())
        })?;
        let end = self.pos.checked_add(byte_len).ok_or_else(|| {
            WorkerError::RemoteError("binary frame cursor overflow (f64 slice)".to_owned())
        })?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            WorkerError::RemoteError("truncated binary frame (f64 slice)".to_owned())
        })?;
        self.pos = end;
        out.clear();
        out.reserve(count);
        for &chunk in slice.as_chunks::<8>().0 {
            out.push(f64::from_le_bytes(chunk));
        }
        Ok(())
    }

    /// Read a length-prefixed `f64` vector.
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] if the payload is truncated.
    pub fn read_f64_vec(&mut self) -> Result<Vec<f64>, WorkerError> {
        let mut out = Vec::new();
        self.read_f64_into(&mut out)?;
        Ok(out)
    }

    /// Read a length-prefixed UTF-8 string.
    ///
    /// # Errors
    /// Returns [`WorkerError::RemoteError`] if the payload is truncated or invalid UTF-8.
    pub fn read_string(&mut self) -> Result<String, WorkerError> {
        let len = usize::try_from(self.read_u32()?).map_err(|_| {
            WorkerError::RemoteError("binary frame string length overflow".to_owned())
        })?;
        let end = self.pos.checked_add(len).ok_or_else(|| {
            WorkerError::RemoteError("binary frame cursor overflow (string)".to_owned())
        })?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            WorkerError::RemoteError("truncated binary frame (string)".to_owned())
        })?;
        self.pos = end;
        String::from_utf8(slice.to_vec())
            .map_err(|_| WorkerError::RemoteError("invalid UTF-8 in binary frame".to_owned()))
    }
}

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
    #[error(
        "numenomics-stan-worker binary not found (checked config, {WORKER_BIN_ENV_VAR}, search dirs, and PATH)"
    )]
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
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
}

impl fmt::Debug for WorkerClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerClient")
            .field("worker_binary", &self.worker_binary)
            .field("pid", &self.child.id())
            .field(
                "model_construction_seed",
                &self.handshake.model_construction_seed,
            )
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
            return Err(WorkerError::RemoteError(
                "missing child stdin pipe".to_owned(),
            ));
        };
        let Some(stdout_raw) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(WorkerError::RemoteError(
                "missing child stdout pipe".to_owned(),
            ));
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
            tx_buf: Vec::with_capacity(256),
            rx_buf: Vec::with_capacity(256),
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

    fn send_binary_and_recv(&mut self) -> Result<u8, WorkerError> {
        finish_and_write_binary_frame(&mut self.stdin, &mut self.tx_buf)?;
        if !read_binary_frame(&mut self.stdout, &mut self.rx_buf)? {
            return Err(WorkerError::UnexpectedEof);
        }
        let mut cursor = BinaryCursor::new(&self.rx_buf);
        let op = cursor.read_u8()?;
        match op {
            wire_op::RESP_DOMAIN_ERROR => Err(WorkerError::DomainError(cursor.read_string()?)),
            wire_op::RESP_ERROR => Err(WorkerError::RemoteError(cursor.read_string()?)),
            other => Ok(other),
        }
    }

    /// Evaluate scalar `log_density` in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density(&mut self, theta: &[f64]) -> Result<WireEvalOutcome<f64>, WorkerError> {
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_LOG_DENSITY);
        push_f64_slice(&mut self.tx_buf, theta)?;
        let op = self.send_binary_and_recv()?;
        if op != wire_op::RESP_LOG_DENSITY {
            return Err(WorkerError::RemoteError(format!(
                "unexpected binary opcode {op} for LogDensity"
            )));
        }
        let mut cur = BinaryCursor::new(&self.rx_buf[1..]);
        decode_scalar_outcome(&mut cur)
    }

    /// Evaluate `log_density` and gradient in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density_grad(
        &mut self,
        theta: &[f64],
    ) -> Result<WireEvalOutcome<(f64, Vec<f64>)>, WorkerError> {
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_LOG_DENSITY_GRAD);
        push_f64_slice(&mut self.tx_buf, theta)?;
        let op = self.send_binary_and_recv()?;
        if op != wire_op::RESP_LOG_DENSITY_GRAD {
            return Err(WorkerError::RemoteError(format!(
                "unexpected binary opcode {op} for LogDensityGrad"
            )));
        }
        let mut cur = BinaryCursor::new(&self.rx_buf[1..]);
        decode_vec_outcome(&mut cur)
    }

    /// Evaluate `log_density`, gradient, and Hessian in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn log_density_hessian(
        &mut self,
        theta: &[f64],
    ) -> Result<WireEvalOutcome<HessianEvalPayload>, WorkerError> {
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_LOG_DENSITY_HESSIAN);
        push_f64_slice(&mut self.tx_buf, theta)?;
        let op = self.send_binary_and_recv()?;
        if op != wire_op::RESP_LOG_DENSITY_HESSIAN {
            return Err(WorkerError::RemoteError(format!(
                "unexpected binary opcode {op} for LogDensityHessian"
            )));
        }
        let mut cur = BinaryCursor::new(&self.rx_buf[1..]);
        match cur.read_u8()? {
            wire_op::OUTCOME_FINITE => {
                let lp = cur.read_f64()?;
                let grad = cur.read_f64_vec()?;
                let hess = cur.read_f64_vec()?;
                Ok(WireEvalOutcome::Finite((lp, grad, hess)))
            }
            wire_op::OUTCOME_OUTSIDE_SUPPORT => Ok(WireEvalOutcome::OutsideSupport),
            wire_op::OUTCOME_NON_FINITE => Ok(WireEvalOutcome::NonFiniteOutput {
                detail: cur.read_string()?,
            }),
            tag => Err(WorkerError::RemoteError(format!(
                "invalid binary outcome tag {tag}"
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
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_LOG_DENSITY_HVP);
        push_f64_slice(&mut self.tx_buf, theta)?;
        push_f64_slice(&mut self.tx_buf, v)?;
        let op = self.send_binary_and_recv()?;
        if op != wire_op::RESP_LOG_DENSITY_HVP {
            return Err(WorkerError::RemoteError(format!(
                "unexpected binary opcode {op} for LogDensityHvp"
            )));
        }
        let mut cur = BinaryCursor::new(&self.rx_buf[1..]);
        decode_vec_outcome(&mut cur)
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
        let n_u32 = u32::try_from(n_states)
            .map_err(|_| WorkerError::RemoteError("n_states exceeds u32::MAX".to_owned()))?;
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_LOG_DENSITY_BATCH);
        self.tx_buf.extend_from_slice(&n_u32.to_le_bytes());
        push_f64_slice(&mut self.tx_buf, states_flat)?;
        let op = self.send_binary_and_recv()?;
        if op != wire_op::RESP_LOG_DENSITY_BATCH {
            return Err(WorkerError::RemoteError(format!(
                "unexpected binary opcode {op} for LogDensityBatch"
            )));
        }
        let mut cur = BinaryCursor::new(&self.rx_buf[1..]);
        let count = usize::try_from(cur.read_u32()?)
            .map_err(|_| WorkerError::RemoteError("batch response count overflow".to_owned()))?;
        let mut outs = Vec::with_capacity(count);
        for _ in 0..count {
            outs.push(decode_scalar_outcome(&mut cur)?);
        }
        Ok(outs)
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
        let flags =
            u8::from(include_tp) | (u8::from(include_gq) << 1) | (u8::from(gq_seed.is_some()) << 2);
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_CONSTRAIN);
        self.tx_buf.push(flags);
        self.tx_buf
            .extend_from_slice(&gq_seed.unwrap_or(0).to_le_bytes());
        push_f64_slice(&mut self.tx_buf, theta_unc)?;
        let op = self.send_binary_and_recv()?;
        if op != wire_op::RESP_CONSTRAIN {
            return Err(WorkerError::RemoteError(format!(
                "unexpected binary opcode {op} for Constrain"
            )));
        }
        let mut cur = BinaryCursor::new(&self.rx_buf[1..]);
        cur.read_f64_vec()
    }

    /// Evaluate `bs_param_unconstrain` in the isolated worker process.
    ///
    /// # Errors
    /// Returns [`WorkerError`] on IPC or evaluation error.
    pub fn unconstrain(&mut self, theta: &[f64]) -> Result<Vec<f64>, WorkerError> {
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_UNCONSTRAIN);
        push_f64_slice(&mut self.tx_buf, theta)?;
        let op = self.send_binary_and_recv()?;
        if op != wire_op::RESP_UNCONSTRAIN {
            return Err(WorkerError::RemoteError(format!(
                "unexpected binary opcode {op} for Unconstrain"
            )));
        }
        let mut cur = BinaryCursor::new(&self.rx_buf[1..]);
        cur.read_f64_vec()
    }

    fn terminate_child(&mut self) {
        begin_binary_frame(&mut self.tx_buf, wire_op::REQ_SHUTDOWN);
        let _ = self.send_binary_and_recv();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn decode_scalar_outcome(cur: &mut BinaryCursor<'_>) -> Result<WireEvalOutcome<f64>, WorkerError> {
    match cur.read_u8()? {
        wire_op::OUTCOME_FINITE => Ok(WireEvalOutcome::Finite(cur.read_f64()?)),
        wire_op::OUTCOME_OUTSIDE_SUPPORT => Ok(WireEvalOutcome::OutsideSupport),
        wire_op::OUTCOME_NON_FINITE => Ok(WireEvalOutcome::NonFiniteOutput {
            detail: cur.read_string()?,
        }),
        tag => Err(WorkerError::RemoteError(format!(
            "invalid binary outcome tag {tag}"
        ))),
    }
}

fn decode_vec_outcome(
    cur: &mut BinaryCursor<'_>,
) -> Result<WireEvalOutcome<(f64, Vec<f64>)>, WorkerError> {
    match cur.read_u8()? {
        wire_op::OUTCOME_FINITE => {
            let lp = cur.read_f64()?;
            let vec = cur.read_f64_vec()?;
            Ok(WireEvalOutcome::Finite((lp, vec)))
        }
        wire_op::OUTCOME_OUTSIDE_SUPPORT => Ok(WireEvalOutcome::OutsideSupport),
        wire_op::OUTCOME_NON_FINITE => Ok(WireEvalOutcome::NonFiniteOutput {
            detail: cur.read_string()?,
        }),
        tag => Err(WorkerError::RemoteError(format!(
            "invalid binary outcome tag {tag}"
        ))),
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

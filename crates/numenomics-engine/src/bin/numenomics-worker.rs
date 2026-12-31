#![allow(
    unknown_lints,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::if_not_else,
    clippy::items_after_statements,
    clippy::manual_let_else,
    clippy::many_single_char_names,
    clippy::needless_continue,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::redundant_closure,
    clippy::ref_option,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::struct_excessive_bools,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::uninlined_format_args,
    clippy::unnecessary_wraps
)]

use std::env;
use std::fs;
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::fd::FromRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process;
#[cfg(unix)]
use std::sync::{Arc, Mutex};

use numenomics_engine::cascade::target::{SyncHvpOracleTarget, Target};
use numenomics_engine::cascade::{
    CascadeConfig, CascadeDiagnostics, CascadeKernel, CascadeOutput, Trace, TraceSink, run_cascade,
    run_cascade_with_model,
};
use numenomics_engine::core::oracle::{ExecutionAffinity, LocalOracle};
use numenomics_engine::ir::ModelGraph;
use numenomics_engine::native_cascade::{CascadeRegime, NativeCascadeSession, NativeRunConfig};
use numenomics_engine::stan::{BridgeStanConfig, BridgeStanOracle, NonThreadedPolicy};
use numenomics_engine::stan_lift::{StanSource, lift_stan_model};
use serde::Deserialize;

#[cfg(unix)]
const TAG_HANDSHAKE_READY: u8 = 2;
#[cfg(unix)]
const TAG_WORKER_CONFINED: u8 = 3;
#[cfg(unix)]
const TAG_CMD_APPROXIMATE: u8 = 6;
#[cfg(unix)]
const TAG_CMD_APPROXIMATE_V2: u8 = 7;
#[cfg(unix)]
const TAG_OP_DENSITY: u8 = 10;
#[cfg(unix)]
const TAG_OP_GRAD: u8 = 11;
#[cfg(unix)]
const TAG_OP_DENSITY_BATCH: u8 = 14;
#[cfg(unix)]
const TAG_OP_GRAD_BATCH: u8 = 15;
#[cfg(unix)]
const TAG_VAL_DENSITY: u8 = 20;
#[cfg(unix)]
const TAG_VAL_GRAD: u8 = 21;
#[cfg(unix)]
const TAG_VAL_DENSITY_BATCH: u8 = 24;
#[cfg(unix)]
const TAG_VAL_GRAD_BATCH: u8 = 25;
#[cfg(unix)]
const TAG_RESP_ERR: u8 = 31;
#[cfg(unix)]
const TAG_RESP_APPROX_BIN: u8 = 33;
#[cfg(unix)]
const TAG_RESP_APPROX_V2_BIN: u8 = 34;
#[cfg(unix)]
const TAG_ERR_BUDGET: u8 = 40;

#[cfg(unix)]
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
#[cfg(unix)]
const MAX_CONTROL_FRAME_BYTES: usize = 1024 * 1024;

const APPROX_V2_FLAG_HAS_LOG_WEIGHTS: u32 = 1 << 0;
const APPROX_V2_FLAG_ABSTAIN: u32 = 1 << 1;
const APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON: u32 = 1 << 2;

#[derive(Default, Deserialize)]
#[serde(default)]
struct WorkerConfig {
    arm: Option<String>,
    n_chains: Option<usize>,
    warmup_frac: Option<f64>,
    require_coupled_burnin: Option<bool>,
    parallel_chains: Option<bool>,
    enable_cgtt: Option<bool>,
    force_kernel: Option<CascadeKernel>,
    scalar_gradients: Option<bool>,
}

const COUPLED_BURNIN_ABSTAIN_REASON: &str = "coupled burn-in not certified for production: Cascade uses different initial states and transitions from the coupled diagnostic";

fn validate_worker_config(cfg: &WorkerConfig) -> Result<(), String> {
    if cfg.enable_cgtt == Some(true) {
        return Err(
            "config field 'enable_cgtt: true' was removed in v0.10.0 along with legacy Cascade v0.5; remove it or set 'enable_cgtt: false'"
                .to_string(),
        );
    }
    Ok(())
}

/// Convert broker v2's total `max_draws` budget into per-chain draws such that
/// `n_chains * draws_per_chain <= max_draws` (matching `apin-broker::protocol::decode_approx_v2_result`).
fn broker_v2_draws_per_chain(max_draws: u64, n_chains: usize) -> Result<usize, String> {
    let n_chains = n_chains.max(1);
    let max_total = usize::try_from(max_draws).unwrap_or(usize::MAX);
    let per_chain = max_total / n_chains;
    if per_chain == 0 {
        return Err(format!(
            "max_draws ({max_draws}) is smaller than n_chains ({n_chains}); cannot allocate draws across chains"
        ));
    }
    if per_chain < 2 {
        return Err(format!(
            "max_draws ({max_draws}) divided across {n_chains} chains yields {per_chain} draw per chain (need at least 2 draws per chain)"
        ));
    }
    Ok(per_chain)
}

#[allow(clippy::too_many_arguments)]
fn build_cascade_config(
    max_evals: u64,
    max_seconds: Option<f64>,
    n_chains: usize,
    draws_per_chain: usize,
    seed: u64,
    parallel_chains: bool,
    parallel_chains_when_compiled: bool,
    trace: Option<Trace>,
    cfg_file: &WorkerConfig,
) -> CascadeConfig {
    let default_cfg = CascadeConfig::default();
    let max_schur_colors = env_var_alias(
        "NUMENOMICS_CASCADE_SCHUR_MAX_COLORS",
        "NUMENOMICS_V06_SCHUR_MAX_COLORS",
    )
    .and_then(|s| s.parse::<usize>().ok())
    .unwrap_or(default_cfg.max_schur_hvp_colors);
    CascadeConfig {
        trace,
        max_evals: effective_cascade_max_evals(max_evals),
        max_seconds: max_seconds
            .and_then(|s| (s > 0.0 && s.is_finite()).then_some((s * 0.96).max(0.05))),
        n_chains,
        draws_per_chain,
        warmup_frac: cfg_file.warmup_frac.unwrap_or(0.30),
        seed,
        parallel_chains,
        parallel_chains_when_compiled,
        force_kernel: cfg_file.force_kernel,
        enable_whitebox_peel: env_bool_alias(
            "NUMENOMICS_CASCADE_PEEL",
            "NUMENOMICS_V06_PEEL",
            default_cfg.enable_whitebox_peel,
        ),
        enable_whitebox_funnel: env_bool_alias(
            "NUMENOMICS_CASCADE_FUNNEL",
            "NUMENOMICS_V06_FUNNEL",
            default_cfg.enable_whitebox_funnel,
        ),
        enable_group_whitening: env_bool_alias(
            "NUMENOMICS_CASCADE_GROUP_WHITENING",
            "NUMENOMICS_V06_GROUP_WHITENING",
            default_cfg.enable_group_whitening,
        ),
        enable_sv_transport: env_bool_alias(
            "NUMENOMICS_CASCADE_SV_TRANSPORT",
            "NUMENOMICS_V06_SV_TRANSPORT",
            default_cfg.enable_sv_transport,
        ),
        enable_bym2_transport: env_bool_alias(
            "NUMENOMICS_CASCADE_BYM2_TRANSPORT",
            "NUMENOMICS_V06_BYM2_TRANSPORT",
            default_cfg.enable_bym2_transport,
        ),
        enable_whitebox_schur: env_bool_alias(
            "NUMENOMICS_CASCADE_SCHUR",
            "NUMENOMICS_V06_SCHUR",
            default_cfg.enable_whitebox_schur,
        ),
        max_schur_hvp_colors: max_schur_colors,
        enable_compiled_density: env_bool_alias(
            "NUMENOMICS_CASCADE_COMPILED",
            "NUMENOMICS_V06_COMPILED",
            default_cfg.enable_compiled_density,
        ),
        enable_funnel: env_bool_alias(
            "NUMENOMICS_CASCADE_BB_FUNNEL",
            "NUMENOMICS_V06_BB_FUNNEL",
            default_cfg.enable_funnel,
        ),
        enable_symmetry: env_bool_alias(
            "NUMENOMICS_CASCADE_SYMMETRY",
            "NUMENOMICS_V06_SYMMETRY",
            default_cfg.enable_symmetry,
        ),
        ..default_cfg
    }
}

fn write_v2_abstention_files(
    out_path: &Path,
    dim: usize,
    max_evals: u64,
    requested_draws_per_chain: usize,
    reason: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let diag = CascadeDiagnostics {
        dim,
        max_evals: effective_cascade_max_evals(max_evals) as u64,
        requested_draws_per_chain,
        ..CascadeDiagnostics::default()
    };
    let payload = encode_v2_abstain(reason, &diag).map_err(io::Error::other)?;
    fs::write(out_path, &payload)?;
    let sidecar = PathBuf::from(format!("{}.json", out_path.display()));
    let pretty = serde_json::to_string_pretty(&diag)?;
    fs::write(sidecar, pretty)?;
    Ok(())
}

#[cfg(unix)]
#[derive(Debug)]
enum WireError {
    PeerClosed,
    Truncated(String),
    FrameTooLarge(String),
    Io(std::io::Error),
}

#[cfg(unix)]
impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WireError::PeerClosed => write!(f, "peer closed"),
            WireError::Truncated(s) => write!(f, "truncated: {s}"),
            WireError::FrameTooLarge(s) => write!(f, "frame too large: {s}"),
            WireError::Io(e) => write!(f, "io: {e}"),
        }
    }
}

#[cfg(unix)]
impl std::error::Error for WireError {}

#[cfg(unix)]
fn send_all(stream: &mut UnixStream, data: &[u8]) -> Result<(), WireError> {
    let mut off = 0;
    while off < data.len() {
        match stream.write(&data[off..]) {
            Ok(0) => return Err(WireError::PeerClosed),
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(WireError::Io(e)),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn recv_exact(stream: &mut UnixStream, buf: &mut [u8]) -> Result<(), WireError> {
    let mut got = 0;
    while got < buf.len() {
        match stream.read(&mut buf[got..]) {
            Ok(0) => {
                if got == 0 {
                    return Err(WireError::PeerClosed);
                }
                return Err(WireError::Truncated(format!(
                    "peer closed after {got} of {} bytes",
                    buf.len()
                )));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(WireError::Io(e)),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn send_frame(stream: &mut UnixStream, tag: u8, payload: &[u8]) -> Result<(), WireError> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge(format!("{}", payload.len())));
    }
    let mut hdr = [0u8; 5];
    hdr[0] = tag;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    if payload.len() <= 4091 {
        let mut stack_buf = [0u8; 4096];
        stack_buf[..5].copy_from_slice(&hdr);
        stack_buf[5..5 + payload.len()].copy_from_slice(payload);
        send_all(stream, &stack_buf[..5 + payload.len()])
    } else {
        send_all(stream, &hdr)?;
        send_all(stream, payload)
    }
}

#[cfg(unix)]
fn tag_limit(tag: u8) -> usize {
    match tag {
        TAG_RESP_APPROX_BIN
        | TAG_RESP_APPROX_V2_BIN
        | TAG_OP_DENSITY_BATCH
        | TAG_OP_GRAD_BATCH
        | TAG_VAL_DENSITY_BATCH
        | TAG_VAL_GRAD_BATCH => MAX_FRAME_BYTES,
        _ => MAX_CONTROL_FRAME_BYTES,
    }
}

#[cfg(unix)]
fn recv_frame(stream: &mut UnixStream) -> Result<(u8, Vec<u8>), WireError> {
    let mut hdr = [0u8; 5];
    recv_exact(stream, &mut hdr)?;
    let tag = hdr[0];
    let length = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    let limit = tag_limit(tag);
    if length > limit {
        return Err(WireError::FrameTooLarge(format!(
            "tag {tag} announces {length} bytes over {limit}"
        )));
    }
    let mut payload = vec![0u8; length];
    if length > 0 {
        recv_exact(stream, &mut payload).map_err(|e| match e {
            WireError::PeerClosed => WireError::Truncated("eof in frame payload".to_string()),
            other => other,
        })?;
    }
    Ok((tag, payload))
}

fn extend_bytes_from_f64_slice(dst: &mut Vec<u8>, xs: &[f64]) {
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(xs);
        // SAFETY: `f64` has no padding bytes, `xs` is valid for `xs.len()` elements,
        // and target endianness is little-endian (matching the wire format).
        let raw = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), byte_len) };
        dst.extend_from_slice(raw);
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(xs.len() * 8);
        for &x in xs {
            dst.extend_from_slice(&x.to_le_bytes());
        }
    }
}

#[cfg(unix)]
fn copy_f64_slice_from_bytes(bytes: &[u8], out: &mut [f64]) {
    debug_assert_eq!(bytes.len(), out.len() * 8);
    #[cfg(target_endian = "little")]
    {
        if !out.is_empty() {
            // SAFETY: `bytes` and `out` are non-overlapping (`bytes` is an immutable borrow and
            // `out` is a mutable borrow), `bytes.len() == out.len() * 8`, and target endianness
            // is little-endian. `copy_nonoverlapping` handles unaligned byte slices safely.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    out.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of_val(out),
                );
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
            *dst = f64::from_le_bytes(chunk.try_into().unwrap());
        }
    }
}

#[cfg(all(unix, test))]
fn bytes_from_f64_slice(xs: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 8);
    extend_bytes_from_f64_slice(&mut out, xs);
    out
}

#[cfg(all(unix, test))]
fn f64_slice_from_bytes(bytes: &[u8]) -> Vec<f64> {
    let n = bytes.len() / 8;
    let mut out = vec![0.0; n];
    copy_f64_slice_from_bytes(&bytes[..n * 8], &mut out);
    out
}

#[cfg(unix)]
const BROKER_READ_BUF_CAP: usize = 64 * 1024;

/// Reusable buffered framing connection over `UnixStream`.
///
/// Reads header + payload in a single `read()` syscall for frames up to 64 KiB and reuses
/// `send_buf`/`recv_buf` across calls so steady-state oracle roundtrips allocate zero heap bytes.
#[cfg(unix)]
struct BrokerConn {
    stream: UnixStream,
    read_buf: Vec<u8>,
    read_pos: usize,
    read_end: usize,
    send_buf: Vec<u8>,
    recv_buf: Vec<u8>,
}

#[cfg(unix)]
impl BrokerConn {
    fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            read_buf: vec![0u8; BROKER_READ_BUF_CAP],
            read_pos: 0,
            read_end: 0,
            send_buf: Vec::with_capacity(4096),
            recv_buf: Vec::with_capacity(4096),
        }
    }

    fn read_exact_buffered(&mut self, mut dst: &mut [u8]) -> Result<(), WireError> {
        let total = dst.len();
        let mut got = 0;
        while !dst.is_empty() {
            let avail = self.read_end - self.read_pos;
            if avail > 0 {
                let take = avail.min(dst.len());
                dst[..take].copy_from_slice(&self.read_buf[self.read_pos..self.read_pos + take]);
                self.read_pos += take;
                dst = &mut dst[take..];
                got += take;
                continue;
            }
            // Buffer empty: bypass copy for large reads directly into destination.
            if dst.len() >= self.read_buf.len() {
                match self.stream.read(dst) {
                    Ok(0) => {
                        return if got == 0 {
                            Err(WireError::PeerClosed)
                        } else {
                            Err(WireError::Truncated(format!(
                                "peer closed after {got} of {total} bytes"
                            )))
                        };
                    }
                    Ok(n) => {
                        dst = &mut dst[n..];
                        got += n;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(WireError::Io(e)),
                }
            } else {
                match self.stream.read(&mut self.read_buf) {
                    Ok(0) => {
                        return if got == 0 {
                            Err(WireError::PeerClosed)
                        } else {
                            Err(WireError::Truncated(format!(
                                "peer closed after {got} of {total} bytes"
                            )))
                        };
                    }
                    Ok(n) => {
                        self.read_pos = 0;
                        self.read_end = n;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(WireError::Io(e)),
                }
            }
        }
        Ok(())
    }

    fn recv_frame_into_scratch(&mut self) -> Result<u8, WireError> {
        let mut hdr = [0u8; 5];
        self.read_exact_buffered(&mut hdr)?;
        let tag = hdr[0];
        let length = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let limit = tag_limit(tag);
        if length > limit {
            return Err(WireError::FrameTooLarge(format!(
                "tag {tag} announces {length} bytes over {limit}"
            )));
        }
        self.recv_buf.resize(length, 0);
        if length > 0 {
            let mut payload = std::mem::take(&mut self.recv_buf);
            let res = self.read_exact_buffered(&mut payload).map_err(|e| match e {
                WireError::PeerClosed => WireError::Truncated("eof in frame payload".to_string()),
                other => other,
            });
            self.recv_buf = payload;
            res?;
        }
        Ok(tag)
    }

    fn send_frame_bytes(&mut self, tag: u8, payload: &[u8]) -> Result<(), WireError> {
        if payload.len() > MAX_FRAME_BYTES {
            return Err(WireError::FrameTooLarge(format!("{}", payload.len())));
        }
        let mut hdr = [0u8; 5];
        hdr[0] = tag;
        hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        if payload.len() <= 65536 {
            self.send_buf.clear();
            self.send_buf.reserve(5 + payload.len());
            self.send_buf.extend_from_slice(&hdr);
            self.send_buf.extend_from_slice(payload);
            send_all(&mut self.stream, &self.send_buf)
        } else {
            send_all(&mut self.stream, &hdr)?;
            send_all(&mut self.stream, payload)
        }
    }

    fn send_f64_frame(&mut self, tag: u8, xs: &[f64]) -> Result<(), WireError> {
        let byte_len = xs.len().checked_mul(8).ok_or_else(|| {
            WireError::FrameTooLarge("f64 slice byte length overflow".to_string())
        })?;
        if byte_len > MAX_FRAME_BYTES {
            return Err(WireError::FrameTooLarge(format!("{byte_len}")));
        }
        self.send_buf.clear();
        self.send_buf.reserve(5 + byte_len);
        self.send_buf.push(tag);
        self.send_buf
            .extend_from_slice(&(byte_len as u32).to_le_bytes());
        extend_bytes_from_f64_slice(&mut self.send_buf, xs);
        send_all(&mut self.stream, &self.send_buf)
    }

    fn exchange_f64_raw(
        &mut self,
        op: u8,
        expected: u8,
        xs: &[f64],
        expected_f64s: usize,
    ) -> Result<&[u8], (u8, &'static str)> {
        self.send_f64_frame(op, xs).expect("send query");
        let tag = self.recv_frame_into_scratch().expect("read reply");
        if tag != expected || self.recv_buf.len() != expected_f64s * 8 {
            let reason = if tag == TAG_ERR_BUDGET {
                "oracle budget exhausted"
            } else {
                "invalid oracle response"
            };
            return Err((tag, reason));
        }
        Ok(&self.recv_buf)
    }
}

#[cfg(unix)]
struct BrokerOracle {
    #[allow(dead_code)]
    scalar_gradients: bool,
    dim: usize,
    conn: Mutex<BrokerConn>,
}

#[cfg(unix)]
impl BrokerOracle {
    fn new(dim: usize, scalar_gradients: bool, socket: UnixStream) -> Self {
        Self {
            scalar_gradients,
            dim,
            conn: Mutex::new(BrokerConn::new(socket)),
        }
    }

    fn query(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if !x.iter().all(|v| v.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let (op, expected) = if grad.is_empty() {
            (TAG_OP_DENSITY, TAG_VAL_DENSITY)
        } else {
            (TAG_OP_GRAD, TAG_VAL_GRAD)
        };
        let mut conn = self.conn.lock().expect("broker socket lock");
        match conn.exchange_f64_raw(op, expected, x, 1 + grad.len()) {
            Ok(payload) => {
                let lp = f64::from_le_bytes(payload[..8].try_into().unwrap());
                if !grad.is_empty() {
                    copy_f64_slice_from_bytes(&payload[8..], grad);
                }
                lp
            }
            Err((_tag, reason)) => {
                let _ = conn.send_frame_bytes(TAG_RESP_ERR, reason.as_bytes());
                process::exit(1);
            }
        }
    }

    /// Evaluate a flat row-major `[n_rows, dim]` batch of gradients in a single `TAG_OP_GRAD_BATCH`
    /// roundtrip (falling back to scalar `query` only when `scalar_gradients` is enabled).
    #[allow(dead_code)]
    fn eval_grad_batch(
        &self,
        xs_flat: &[f64],
        n_rows: usize,
        out_lps: &mut [f64],
        out_grads: &mut [f64],
    ) {
        debug_assert_eq!(xs_flat.len(), n_rows * self.dim);
        debug_assert_eq!(out_lps.len(), n_rows);
        debug_assert_eq!(out_grads.len(), n_rows * self.dim);
        if n_rows == 0 {
            return;
        }
        if self.scalar_gradients || !xs_flat.iter().all(|v| v.is_finite()) {
            for i in 0..n_rows {
                let x = &xs_flat[i * self.dim..(i + 1) * self.dim];
                let g = &mut out_grads[i * self.dim..(i + 1) * self.dim];
                out_lps[i] = self.query(x, g);
            }
            return;
        }
        let mut conn = self.conn.lock().expect("broker socket lock");
        match conn.exchange_f64_raw(
            TAG_OP_GRAD_BATCH,
            TAG_VAL_GRAD_BATCH,
            xs_flat,
            n_rows * (1 + self.dim),
        ) {
            Ok(payload) => {
                let lp_bytes = n_rows * 8;
                copy_f64_slice_from_bytes(&payload[..lp_bytes], out_lps);
                copy_f64_slice_from_bytes(&payload[lp_bytes..], out_grads);
            }
            Err((_tag, reason)) => {
                let _ = conn.send_frame_bytes(TAG_RESP_ERR, reason.as_bytes());
                process::exit(1);
            }
        }
    }

    /// Evaluate a flat row-major `[n_rows, dim]` batch of log-densities in a single
    /// `TAG_OP_DENSITY_BATCH` roundtrip.
    #[allow(dead_code)]
    fn eval_density_batch(&self, xs_flat: &[f64], n_rows: usize, out_lps: &mut [f64]) {
        debug_assert_eq!(xs_flat.len(), n_rows * self.dim);
        debug_assert_eq!(out_lps.len(), n_rows);
        if n_rows == 0 {
            return;
        }
        if self.scalar_gradients
            || env::var_os("CASCADE_SCALAR").is_some()
            || !xs_flat.iter().all(|v| v.is_finite())
        {
            for i in 0..n_rows {
                let x = &xs_flat[i * self.dim..(i + 1) * self.dim];
                out_lps[i] = self.query(x, &mut []);
            }
            return;
        }
        let mut conn = self.conn.lock().expect("broker socket lock");
        match conn.exchange_f64_raw(TAG_OP_DENSITY_BATCH, TAG_VAL_DENSITY_BATCH, xs_flat, n_rows) {
            Ok(payload) => {
                copy_f64_slice_from_bytes(payload, out_lps);
            }
            Err((_tag, reason)) => {
                let _ = conn.send_frame_bytes(TAG_RESP_ERR, reason.as_bytes());
                process::exit(1);
            }
        }
    }

    fn send_result_frame(&self, tag: u8, payload: &[u8]) -> Result<(), WireError> {
        let mut conn = self.conn.lock().expect("broker socket lock");
        conn.send_frame_bytes(tag, payload)?;
        let _ = conn.recv_frame_into_scratch();
        Ok(())
    }
}

#[cfg(unix)]
impl Target for BrokerOracle {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        self.query(x, &mut [])
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.query(x, grad)
    }
}

#[cfg(all(test, unix))]
mod broker_framing_tests {
    use super::*;
    use std::thread;

    #[test]
    fn f64_wire_roundtrip_preserves_special_bit_patterns() {
        let vals = [
            0.0_f64,
            -0.0_f64,
            1.25,
            -42.5,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0123),
        ];
        let bytes = bytes_from_f64_slice(&vals);
        assert_eq!(bytes.len(), vals.len() * 8);
        let decoded = f64_slice_from_bytes(&bytes);
        for (a, b) in vals.iter().zip(&decoded) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // Unaligned copy_f64_slice_from_bytes
        let mut padded = vec![0x55u8];
        padded.extend_from_slice(&bytes);
        let mut out = vec![0.0; vals.len()];
        copy_f64_slice_from_bytes(&padded[1..], &mut out);
        for (a, b) in vals.iter().zip(&out) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn broker_conn_handles_truncation_oversize_short_reads_and_budget_err() {
        // 1. Clean EOF -> PeerClosed
        {
            let (a, b) = UnixStream::pair().unwrap();
            drop(b);
            let mut conn = BrokerConn::new(a);
            assert!(matches!(
                conn.recv_frame_into_scratch(),
                Err(WireError::PeerClosed)
            ));
        }

        // 2. Truncated header (3 bytes) -> Truncated
        {
            let (a, mut b) = UnixStream::pair().unwrap();
            b.write_all(&[TAG_VAL_GRAD, 0x08, 0x00]).unwrap();
            drop(b);
            let mut conn = BrokerConn::new(a);
            assert!(matches!(
                conn.recv_frame_into_scratch(),
                Err(WireError::Truncated(_))
            ));
        }

        // 3. Truncated payload -> Truncated
        {
            let (a, mut b) = UnixStream::pair().unwrap();
            let mut hdr = [0u8; 5];
            hdr[0] = TAG_VAL_GRAD;
            hdr[1..5].copy_from_slice(&(24u32).to_le_bytes());
            b.write_all(&hdr).unwrap();
            b.write_all(&[0u8; 7]).unwrap();
            drop(b);
            let mut conn = BrokerConn::new(a);
            assert!(matches!(
                conn.recv_frame_into_scratch(),
                Err(WireError::Truncated(_))
            ));
        }

        // 4. Oversized frame length -> FrameTooLarge
        {
            let (a, mut b) = UnixStream::pair().unwrap();
            let mut hdr = [0u8; 5];
            hdr[0] = TAG_VAL_GRAD;
            hdr[1..5].copy_from_slice(&((MAX_CONTROL_FRAME_BYTES as u32) + 1).to_le_bytes());
            b.write_all(&hdr).unwrap();
            drop(b);
            let mut conn = BrokerConn::new(a);
            assert!(matches!(
                conn.recv_frame_into_scratch(),
                Err(WireError::FrameTooLarge(_))
            ));
        }

        // 5. Partial 1-byte short reads + TAG_ERR_BUDGET error classification
        {
            let (a, mut b) = UnixStream::pair().unwrap();
            let peer = thread::spawn(move || {
                let (tag, payload) = recv_frame(&mut b).unwrap();
                assert_eq!(tag, TAG_OP_GRAD);
                assert_eq!(payload.len(), 16);
                let mut frame = Vec::new();
                frame.push(TAG_ERR_BUDGET);
                frame.extend_from_slice(&(6u32).to_le_bytes());
                frame.extend_from_slice(b"budget");
                for &byte in &frame {
                    b.write_all(&[byte]).unwrap();
                    thread::yield_now();
                }
            });
            let mut conn = BrokerConn::new(a);
            let err = conn
                .exchange_f64_raw(TAG_OP_GRAD, TAG_VAL_GRAD, &[1.0, 2.0], 3)
                .unwrap_err();
            assert_eq!(err.0, TAG_ERR_BUDGET);
            assert!(err.1.contains("budget"));
            peer.join().unwrap();
        }
    }

    #[test]
    fn broker_oracle_eval_grad_batch_and_empty_batch() {
        let (worker_sock, mut mock_sock) = UnixStream::pair().unwrap();
        let oracle = BrokerOracle::new(2, false, worker_sock);

        // Empty batch must return immediately without touching socket
        oracle.eval_grad_batch(&[], 0, &mut [], &mut []);
        oracle.eval_density_batch(&[], 0, &mut []);

        let peer = thread::spawn(move || {
            let (tag, payload) = recv_frame(&mut mock_sock).unwrap();
            assert_eq!(tag, TAG_OP_GRAD_BATCH);
            let xs = f64_slice_from_bytes(&payload);
            assert_eq!(xs.len(), 6); // 3 rows x dim=2
            let mut reply = Vec::with_capacity(9);
            for r in 0..3 {
                let x0 = xs[r * 2];
                let x1 = xs[r * 2 + 1];
                reply.push(-0.5 * (x0 * x0 + x1 * x1));
            }
            for &x in &xs {
                reply.push(-x);
            }
            send_frame(
                &mut mock_sock,
                TAG_VAL_GRAD_BATCH,
                &bytes_from_f64_slice(&reply),
            )
            .unwrap();
        });

        let xs = [1.0, -2.0, 0.5, 3.0, -1.5, 0.0];
        let mut lps = [0.0; 3];
        let mut grads = [0.0; 6];
        oracle.eval_grad_batch(&xs, 3, &mut lps, &mut grads);
        peer.join().unwrap();

        assert!((lps[0] - (-2.5)).abs() < 1e-12);
        assert!((lps[1] - (-4.625)).abs() < 1e-12);
        assert!((lps[2] - (-1.125)).abs() < 1e-12);
        for (x, g) in xs.iter().zip(&grads) {
            assert!((g + x).abs() < 1e-12);
        }
    }
}
#[cfg(unix)]
fn encode_approx_v1_flat(
    flat: &[f64],
    n_total: usize,
    dim: usize,
    limit: usize,
) -> Result<Vec<u8>, String> {
    if n_total < 2 {
        return Err("need at least 2 draws".to_string());
    }
    if flat.len() != n_total * dim {
        return Err("flat draw length mismatch".to_string());
    }
    if !flat.iter().all(|x| x.is_finite()) {
        return Err("non-finite draws".to_string());
    }
    let n = n_total.min(limit);
    if n < 2 {
        return Err("need at least 2 draws".to_string());
    }
    let mut payload = Vec::with_capacity(12 + n * dim * 8);
    payload.extend_from_slice(&(n as u32).to_le_bytes());
    payload.extend_from_slice(&(dim as u32).to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    for i in 0..n {
        let row = if n == 1 {
            0
        } else {
            i * (n_total - 1) / (n - 1)
        };
        let start = row * dim;
        extend_bytes_from_f64_slice(&mut payload, &flat[start..start + dim]);
    }
    Ok(payload)
}

fn encode_v2_parts(
    n_chains: usize,
    draws_per_chain: usize,
    dim: usize,
    draws: &[f64],
    log_weights: Option<&[f64]>,
    diagnostics: &impl serde::Serialize,
) -> Result<Vec<u8>, String> {
    let n_chains_u32 = n_chains as u32;
    let draws_per_chain_u32 = draws_per_chain as u32;
    if n_chains_u32 == 0 || draws_per_chain_u32 == 0 {
        return Err("non-abstain v2 requires non-empty chains".to_string());
    }
    let expected = n_chains
        .checked_mul(draws_per_chain)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| "draw count overflow".to_string())?;
    if draws.len() != expected {
        return Err(format!("flat draw length {} != {}", draws.len(), expected));
    }
    if let Some(lw) = log_weights {
        let expected_lw = n_chains * draws_per_chain;
        if lw.len() != expected_lw {
            return Err(format!(
                "log_weights length {} != {}",
                lw.len(),
                expected_lw
            ));
        }
    }
    let mut flags = APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;
    if log_weights.is_some() {
        flags |= APPROX_V2_FLAG_HAS_LOG_WEIGHTS;
    }
    let diag_json = serde_json::to_string(diagnostics).map_err(|e| e.to_string())?;
    let lw_bytes = log_weights.map_or(0, |lw| lw.len() * 8);
    let capacity = 16 + draws.len() * 8 + lw_bytes + 4 + diag_json.len();
    let mut payload = Vec::with_capacity(capacity);
    payload.extend_from_slice(&n_chains_u32.to_le_bytes());
    payload.extend_from_slice(&draws_per_chain_u32.to_le_bytes());
    payload.extend_from_slice(&(dim as u32).to_le_bytes());
    payload.extend_from_slice(&flags.to_le_bytes());
    extend_bytes_from_f64_slice(&mut payload, draws);
    if let Some(lw) = log_weights {
        extend_bytes_from_f64_slice(&mut payload, lw);
    }
    payload.extend_from_slice(&(diag_json.len() as u32).to_le_bytes());
    payload.extend_from_slice(diag_json.as_bytes());
    Ok(payload)
}

fn encode_v2_output(out: &CascadeOutput, dim: usize) -> Result<Vec<u8>, String> {
    if out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2 {
        let reason = out
            .abstain_reason
            .clone()
            .unwrap_or_else(|| "cascade abstained".to_string());
        encode_v2_abstain(&reason, &out.diagnostics)
    } else {
        let draws = out.flat_draws();
        encode_v2_parts(
            out.n_chains(),
            out.draws_per_chain(),
            dim,
            &draws,
            out.log_weights.as_deref(),
            &out.diagnostics,
        )
    }
}

fn encode_v2_abstain(reason: &str, diagnostics: &impl serde::Serialize) -> Result<Vec<u8>, String> {
    let diag_json = serde_json::to_string(diagnostics).map_err(|e| e.to_string())?;
    let flags = APPROX_V2_FLAG_ABSTAIN | APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;
    let mut payload = Vec::with_capacity(16 + 4 + reason.len() + 4 + diag_json.len());
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.extend_from_slice(&flags.to_le_bytes());
    payload.extend_from_slice(&(reason.len() as u32).to_le_bytes());
    payload.extend_from_slice(reason.as_bytes());
    payload.extend_from_slice(&(diag_json.len() as u32).to_le_bytes());
    payload.extend_from_slice(diag_json.as_bytes());
    Ok(payload)
}
fn usage() -> String {
    "usage: numenomics-worker --broker-fd <fd> --dim <dim> [--arm <arm>] [--config <path.json>] [--scalar-gradients] [--threads <k>] [--cpu-affinity <cpus>]\n\
     | numenomics-worker <fd> <dim> [--scalar-gradients] [--arm <arm>] [--config <path.json>] [--threads <k>] [--cpu-affinity <cpus>]\n\
     | numenomics-worker --bridgestan-so <path.so> [--data <data.json>] --max-draws <N> --max-evals <B> [--max-seconds <S>] [--seed <u64>] [--n-chains <C>] [--threads <k>] [--cpu-affinity <cpus>] [--config <path.json>] [--trace <dir>] --out <out_v2.bin>\n\
     | numenomics-worker (--num-model <path.num> | --stan-import <path.stan>) [--regime native|ported|blackbox] [--data <data.json>] [--rebase-1based a,b] [--with-evidence] --max-draws <N> --max-evals <B> [--max-seconds <S>] [--seed <u64>] [--n-chains <C>] [--threads <k>] [--cpu-affinity <cpus>] [--config <path.json>] --out <out_v2.bin>"
        .to_string()
}

fn parse_u64(s: &str, name: &str) -> Result<u64, String> {
    s.parse::<u64>().map_err(|_| format!("invalid {name}: {s}"))
}
fn parse_usize(s: &str, name: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|_| format!("invalid {name}: {s}"))
}
fn parse_i32(s: &str, name: &str) -> Result<i32, String> {
    s.parse::<i32>().map_err(|_| format!("invalid {name}: {s}"))
}
fn parse_f64(s: &str, name: &str) -> Result<f64, String> {
    s.parse::<f64>().map_err(|_| format!("invalid {name}: {s}"))
}

#[derive(Default)]
struct Args {
    broker_fd: Option<i32>,
    dim: Option<usize>,
    arm: Option<String>,
    config: Option<PathBuf>,
    scalar_gradients: bool,
    threads: Option<usize>,
    cpu_affinity: Option<Vec<usize>>,

    bridgestan_so: Option<PathBuf>,
    num_model: Option<PathBuf>,
    stan_import: Option<PathBuf>,
    regime: Option<String>,
    rebase_1based: Vec<String>,
    with_evidence: bool,
    data: Option<String>,
    stan_file: Option<PathBuf>,
    mir_file: Option<PathBuf>,
    info_file: Option<PathBuf>,
    trace: Option<PathBuf>,
    stanc: Option<PathBuf>,
    no_whitebox: bool,
    max_draws: Option<u64>,
    max_evals: Option<u64>,
    max_seconds: Option<f64>,
    seed: Option<u64>,
    n_chains: Option<usize>,
    out: Option<PathBuf>,
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    if argv.is_empty() {
        return Err(usage());
    }

    let mut out = Args::default();
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--broker-fd" => {
                i += 1;
                out.broker_fd = Some(parse_i32(
                    argv.get(i).ok_or("--broker-fd needs value")?,
                    "broker-fd",
                )?);
            }
            "--dim" => {
                i += 1;
                out.dim = Some(parse_usize(argv.get(i).ok_or("--dim needs value")?, "dim")?);
            }
            "--arm" => {
                i += 1;
                out.arm = Some(argv.get(i).ok_or("--arm needs value")?.clone());
            }
            "--config" => {
                i += 1;
                out.config = Some(PathBuf::from(argv.get(i).ok_or("--config needs value")?));
            }
            "--scalar-gradients" => {
                out.scalar_gradients = true;
            }
            "--threads" => {
                i += 1;
                out.threads = Some(parse_usize(
                    argv.get(i).ok_or("--threads needs value")?,
                    "threads",
                )?);
            }
            "--cpu-affinity" => {
                i += 1;
                let raw = argv.get(i).ok_or("--cpu-affinity needs value")?;
                out.cpu_affinity = Some(parse_cpu_affinity(raw)?);
            }
            "--bridgestan-so" => {
                i += 1;
                out.bridgestan_so = Some(PathBuf::from(
                    argv.get(i).ok_or("--bridgestan-so needs value")?,
                ));
            }
            "--num-model" => {
                i += 1;
                out.num_model = Some(PathBuf::from(argv.get(i).ok_or("--num-model needs value")?));
            }
            "--stan-import" => {
                i += 1;
                out.stan_import = Some(PathBuf::from(
                    argv.get(i).ok_or("--stan-import needs value")?,
                ));
            }
            "--regime" => {
                i += 1;
                out.regime = Some(argv.get(i).ok_or("--regime needs value")?.clone());
            }
            "--rebase-1based" => {
                i += 1;
                let raw = argv.get(i).ok_or("--rebase-1based needs value")?;
                out.rebase_1based.extend(
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                );
            }
            "--with-evidence" => {
                out.with_evidence = true;
            }
            "--data" => {
                i += 1;
                out.data = Some(argv.get(i).ok_or("--data needs value")?.clone());
            }
            "--stan-file" => {
                i += 1;
                out.stan_file = Some(PathBuf::from(argv.get(i).ok_or("--stan-file needs value")?));
            }
            "--mir-file" => {
                i += 1;
                out.mir_file = Some(PathBuf::from(argv.get(i).ok_or("--mir-file needs value")?));
            }
            "--trace" => {
                i += 1;
                out.trace = Some(PathBuf::from(
                    argv.get(i).ok_or("--trace needs a directory")?,
                ));
            }
            "--info-file" => {
                i += 1;
                out.info_file = Some(PathBuf::from(argv.get(i).ok_or("--info-file needs value")?));
            }
            "--stanc" => {
                i += 1;
                out.stanc = Some(PathBuf::from(argv.get(i).ok_or("--stanc needs value")?));
            }
            "--no-whitebox" => {
                out.no_whitebox = true;
            }
            "--max-draws" => {
                i += 1;
                out.max_draws = Some(parse_u64(
                    argv.get(i).ok_or("--max-draws needs value")?,
                    "max-draws",
                )?);
            }
            "--max-evals" => {
                i += 1;
                out.max_evals = Some(parse_u64(
                    argv.get(i).ok_or("--max-evals needs value")?,
                    "max-evals",
                )?);
            }
            "--max-seconds" => {
                i += 1;
                out.max_seconds = Some(parse_f64(
                    argv.get(i).ok_or("--max-seconds needs value")?,
                    "max-seconds",
                )?);
            }
            "--seed" => {
                i += 1;
                out.seed = Some(parse_u64(argv.get(i).ok_or("--seed needs value")?, "seed")?);
            }
            "--n-chains" => {
                i += 1;
                out.n_chains = Some(parse_usize(
                    argv.get(i).ok_or("--n-chains needs value")?,
                    "n-chains",
                )?);
            }
            "--out" => {
                i += 1;
                out.out = Some(PathBuf::from(argv.get(i).ok_or("--out needs value")?));
            }
            s if s.starts_with("--") => return Err(format!("unknown flag: {s}")),
            s => positional.push(s.to_string()),
        }
        i += 1;
    }

    // Positional legacy broker syntax: <fd> <dim> [--scalar-gradients] [--arm <arm>] [--config <path.json>] [--threads <k>]
    if out.bridgestan_so.is_none() && out.broker_fd.is_none() && positional.len() >= 2 {
        // If the two positionals look like fd and dim, treat as legacy.
        if let (Ok(fd), Ok(dim)) = (positional[0].parse::<i32>(), positional[1].parse::<usize>()) {
            out.broker_fd = Some(fd);
            out.dim = Some(dim);
            // any extra positionals are ignored? shouldn't happen
        }
    }

    // Also support "--dim" given with positional fd only (mixed forms)
    if out.bridgestan_so.is_none() && out.broker_fd.is_none() && positional.len() == 1 {
        if let Ok(fd) = positional[0].parse::<i32>() {
            out.broker_fd = Some(fd);
        }
    }

    Ok(out)
}

fn parse_cpu_affinity(raw: &str) -> Result<Vec<usize>, String> {
    let mut cpus = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cpu = trimmed
            .parse::<usize>()
            .map_err(|_| format!("invalid cpu id in --cpu-affinity: {trimmed}"))?;
        cpus.push(cpu);
    }
    if cpus.is_empty() {
        return Err("--cpu-affinity requires at least one CPU id".to_string());
    }
    Ok(cpus)
}

#[cfg(target_os = "linux")]
fn apply_cpu_affinity(cpus: &[usize]) -> Result<(), String> {
    if cpus.is_empty() {
        return Ok(());
    }
    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
    // SAFETY: `libc::cpu_set_t` is a POD C bitset struct immediately initialized via `CPU_ZERO`.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is a valid aligned `libc::cpu_set_t` on the stack.
    unsafe { libc::CPU_ZERO(&mut set) };
    for &cpu in cpus {
        if cpu >= max_cpus {
            return Err(format!(
                "cpu id {cpu} exceeds cpu_set_t capacity ({max_cpus})"
            ));
        }
        // SAFETY: `cpu < max_cpus` was checked above and `set` is valid.
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    // SAFETY: pid 0 targets the calling thread/process; `set` has exact size `sizeof(cpu_set_t)`.
    let rc = unsafe {
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set)
    };
    if rc != 0 {
        return Err(format!(
            "sched_setaffinity failed: {}",
            io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn apply_cpu_affinity(_cpus: &[usize]) -> Result<(), String> {
    Ok(())
}

fn load_config(path: &Option<PathBuf>) -> Result<WorkerConfig, String> {
    let Some(path) = path else {
        return Ok(WorkerConfig::default());
    };
    let bytes = fs::read(path).map_err(|e| format!("read config {}: {e}", path.display()))?;
    let cfg: WorkerConfig = serde_json::from_slice(&bytes)
        .map_err(|e| format!("parse config {}: {e}", path.display()))?;
    validate_worker_config(&cfg)?;
    Ok(cfg)
}

/// Canonical engine selected by `numenomics-worker`.
///
/// Every entry mode (`--broker-fd` v1 & v2, `--bridgestan-so`, and `--num-model`/`--stan-import`)
/// validates `--arm` / `config.arm` / `NUMENOMICS_CASCADE_ARM` through [`resolve_worker_engine`]
/// so all worker modes share a single dispatch table and can never diverge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerEngine {
    /// The single canonical two-layer Cascade engine (`run_cascade` / `run_cascade_with_model`).
    Cascade,
}

fn selected_arm(args: &Args, cfg: &WorkerConfig) -> Option<String> {
    args.arm
        .clone()
        .or_else(|| cfg.arm.clone())
        .or_else(|| env::var("NUMENOMICS_CASCADE_ARM").ok())
}

fn removed_legacy_arm_error(arm: &str) -> Option<String> {
    if matches!(
        arm,
        "v03"
            | "refresh"
            | "transport"
            | "grid"
            | "mixture"
            | "guarded"
            | "ensemble"
            | "uncoupled"
            | "ranked"
            | "local_tails"
            | "random_ray"
            | "guided"
            | "coordinate"
            | "radii"
            | "balanced"
            | "robust"
            | "pooled"
            | "separate"
            | "four"
            | "affine"
            | "shell"
            | "cloud"
            | "identity"
            | "linear"
            | "quadratic"
            | "oblique"
            | "warp"
    ) {
        Some(format!(
            "legacy arm '{arm}' was removed in v0.8.0; use 'cascade' (default)"
        ))
    } else {
        None
    }
}

fn resolve_worker_engine(arm: Option<&str>) -> Result<WorkerEngine, String> {
    match arm {
        None | Some("cascade" | "v08" | "v0.8" | "sota" | "adaptive_walnuts") => {
            Ok(WorkerEngine::Cascade)
        }
        Some(
            arm @ ("v05" | "cascade_v05" | "v0.5" | "v02" | "cascade_v02" | "v0.2" | "v06"
            | "cascade_v06" | "v0.6" | "v07" | "v0.7"),
        ) => Err(format!(
            "legacy arm '{arm}' was removed in v0.10.0; only the single canonical 'cascade' engine is supported"
        )),
        Some(arm) => Err(removed_legacy_arm_error(arm)
            .unwrap_or_else(|| format!("unknown arm '{arm}'; use 'cascade' (default)"))),
    }
}

fn effective_cascade_max_evals(raw: u64) -> usize {
    if raw == 0 {
        0
    } else {
        usize::try_from(raw)
            .unwrap_or(usize::MAX)
            .saturating_sub(8)
            .max(1)
    }
}

#[cfg(unix)]
fn run_broker_mode(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let fd = args.broker_fd.ok_or("missing broker fd")?;
    let dim = args.dim.ok_or("missing dim")?;
    if fd < 3 || dim == 0 {
        return Err("invalid broker arguments".into());
    }
    let cfg = load_config(&args.config)?;
    let scalar_gradients = args.scalar_gradients
        || cfg.scalar_gradients.unwrap_or(false)
        || env::var_os("CASCADE_SCALAR").is_some();
    let arm = selected_arm(&args, &cfg);

    // SAFETY: broker passes a dedicated inherited Unix socket to this process.
    let mut socket = unsafe { UnixStream::from_raw_fd(fd) };

    if env::var("APIN_PRECONFINED").as_deref() != Ok("1") {
        send_frame(
            &mut socket,
            TAG_WORKER_CONFINED,
            br#"{"active":false,"native":true}"#,
        )?;
    }
    let ready_payload = if scalar_gradients || env::var_os("CASCADE_SCALAR").is_some() {
        br#"{"requires":["grad"]}"#.as_slice()
    } else {
        br#"{"requires":["grad","grad_batch"]}"#.as_slice()
    };
    send_frame(&mut socket, TAG_HANDSHAKE_READY, ready_payload)?;

    let (tag, cmd) = recv_frame(&mut socket)?;
    let oracle = Arc::new(BrokerOracle::new(dim, scalar_gradients, socket));

    match tag {
        TAG_CMD_APPROXIMATE => {
            if cmd.len() != 32 {
                let _ =
                    oracle.send_result_frame(TAG_RESP_ERR, b"expected 32-byte approximate command");
                return Ok(());
            }
            let WorkerEngine::Cascade = match resolve_worker_engine(arm.as_deref()) {
                Ok(engine) => engine,
                Err(err_msg) => {
                    oracle.send_result_frame(TAG_RESP_ERR, err_msg.as_bytes())?;
                    return Ok(());
                }
            };
            if cfg.require_coupled_burnin.unwrap_or(false) {
                oracle.send_result_frame(TAG_RESP_ERR, COUPLED_BURNIN_ABSTAIN_REASON.as_bytes())?;
                return Ok(());
            }
            let max_draws = u64::from_le_bytes(cmd[0..8].try_into().unwrap());
            let max_evaluations = u64::from_le_bytes(cmd[8..16].try_into().unwrap());
            let max_seconds = f64::from_le_bytes(cmd[16..24].try_into().unwrap());
            let seed = u64::from_le_bytes(cmd[24..32].try_into().unwrap());

            let n_chains = cfg.n_chains.unwrap_or(4).max(1);
            let draws_per_chain = (max_draws as usize).div_ceil(n_chains).max(2);
            let cascade_cfg = build_cascade_config(
                max_evaluations,
                Some(max_seconds),
                n_chains,
                draws_per_chain,
                seed,
                false,
                false,
                None,
                &cfg,
            );
            let out = numenomics_engine::cascade_core::par::with_serial_execution(|| {
                run_cascade(oracle.as_ref(), &cascade_cfg)
            });
            let total = out.n_chains() * out.draws_per_chain();
            if out.abstained || total < 2 {
                let reason = out
                    .abstain_reason
                    .clone()
                    .unwrap_or_else(|| "cascade abstained".to_string());
                oracle.send_result_frame(TAG_RESP_ERR, reason.as_bytes())?;
                return Ok(());
            }
            let flat = out.flat_draws();
            let payload = encode_approx_v1_flat(&flat, total, dim, max_draws as usize)
                .map_err(io::Error::other)?;
            oracle.send_result_frame(TAG_RESP_APPROX_BIN, &payload)?;
            Ok(())
        }
        TAG_CMD_APPROXIMATE_V2 => {
            if cmd.len() != 40 {
                let _ = oracle
                    .send_result_frame(TAG_RESP_ERR, b"expected 40-byte approximate v2 command");
                return Ok(());
            }
            let WorkerEngine::Cascade = match resolve_worker_engine(arm.as_deref()) {
                Ok(engine) => engine,
                Err(err_msg) => {
                    oracle.send_result_frame(TAG_RESP_ERR, err_msg.as_bytes())?;
                    return Ok(());
                }
            };
            let max_draws = u64::from_le_bytes(cmd[0..8].try_into().unwrap());
            let max_evaluations = u64::from_le_bytes(cmd[8..16].try_into().unwrap());
            let max_seconds = f64::from_le_bytes(cmd[16..24].try_into().unwrap());
            let seed = u64::from_le_bytes(cmd[24..32].try_into().unwrap());
            let cmd_n_chains = u32::from_le_bytes(cmd[32..36].try_into().unwrap());
            let _flags = u32::from_le_bytes(cmd[36..40].try_into().unwrap());

            let n_chains = cfg
                .n_chains
                .unwrap_or((cmd_n_chains as usize).max(1))
                .max(1);
            let draws_per_chain = match broker_v2_draws_per_chain(max_draws, n_chains) {
                Ok(per_chain) => per_chain,
                Err(reason) => {
                    let diag = CascadeDiagnostics {
                        dim,
                        max_evals: effective_cascade_max_evals(max_evaluations) as u64,
                        requested_draws_per_chain: (usize::try_from(max_draws)
                            .unwrap_or(usize::MAX))
                            / n_chains,
                        ..CascadeDiagnostics::default()
                    };
                    let payload = encode_v2_abstain(&reason, &diag).map_err(io::Error::other)?;
                    oracle.send_result_frame(TAG_RESP_APPROX_V2_BIN, &payload)?;
                    return Ok(());
                }
            };
            if cfg.require_coupled_burnin.unwrap_or(false) {
                let diag = CascadeDiagnostics {
                    dim,
                    max_evals: effective_cascade_max_evals(max_evaluations) as u64,
                    requested_draws_per_chain: draws_per_chain,
                    ..CascadeDiagnostics::default()
                };
                let payload = encode_v2_abstain(COUPLED_BURNIN_ABSTAIN_REASON, &diag)
                    .map_err(io::Error::other)?;
                oracle.send_result_frame(TAG_RESP_APPROX_V2_BIN, &payload)?;
                return Ok(());
            }
            let cascade_cfg = build_cascade_config(
                max_evaluations,
                Some(max_seconds),
                n_chains,
                draws_per_chain,
                seed,
                false,
                false,
                None,
                &cfg,
            );
            let out = numenomics_engine::cascade_core::par::with_serial_execution(|| {
                run_cascade(oracle.as_ref(), &cascade_cfg)
            });
            let payload = encode_v2_output(&out, dim).map_err(io::Error::other)?;
            oracle.send_result_frame(TAG_RESP_APPROX_V2_BIN, &payload)?;
            Ok(())
        }
        _ => {
            let _ = oracle.send_result_frame(TAG_RESP_ERR, b"expected approximate command");
            Ok(())
        }
    }
}

#[cfg(not(unix))]
fn run_broker_mode(_: Args) -> Result<(), Box<dyn std::error::Error>> {
    Err("--broker-fd requires Unix domain sockets".into())
}

/// `--trace DIR` (or `NUMENOMICS_CASCADE_TRACE=DIR` / legacy `NUMENOMICS_V06_TRACE=DIR`):
/// `DIR/trace.jsonl` holds one JSON object per event; `DIR/<stage>_c<chain>.f64` holds each
/// warmup history as little-endian `f64`: `[n, d]`, then `n x d` positions, then `n x d`
/// gradients. If a fallback run (e.g. Layer-1 after Layer-2 Schur) writes the same
/// `(stage, chain)` again, it is stored as `DIR/<stage>_c<chain>_r<k>.f64` so earlier stage
/// histories are never overwritten.
struct TraceDir {
    dir: PathBuf,
    seen: std::sync::Mutex<std::collections::HashMap<(String, usize), usize>>,
}

impl TraceDir {
    fn create(dir: PathBuf) -> io::Result<Self> {
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("trace.jsonl"), b"")?;
        Ok(Self {
            dir,
            seen: std::sync::Mutex::new(std::collections::HashMap::new()),
        })
    }
}

/// Write errors are ignored: a full disk must not fail an inference run.
impl TraceSink for TraceDir {
    fn event(&self, name: &str, data: serde_json::Value) {
        let line = serde_json::json!({ "event": name, "data": data });
        let file = fs::OpenOptions::new()
            .append(true)
            .open(self.dir.join("trace.jsonl"));
        if let Ok(mut f) = file {
            let _ = writeln!(f, "{line}");
        }
    }

    fn history(&self, stage: &str, chain: usize, positions: &[Vec<f64>], grads: &[Vec<f64>]) {
        let dim = positions.first().map_or(0, Vec::len);
        let bytes: Vec<u8> = [positions.len() as f64, dim as f64]
            .iter()
            .chain(positions.iter().chain(grads).flatten())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let seq = {
            let mut map = self
                .seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = map.entry((stage.to_owned(), chain)).or_insert(0);
            let cur = *entry;
            *entry += 1;
            cur
        };
        let mut path = if seq == 0 {
            self.dir.join(format!("{stage}_c{chain}.f64"))
        } else {
            self.dir.join(format!("{stage}_c{chain}_r{seq}.f64"))
        };
        if path.exists() {
            for k in (seq + 1)..(seq + 1024) {
                let candidate = self.dir.join(format!("{stage}_c{chain}_r{k}.f64"));
                if !candidate.exists() {
                    path = candidate;
                    break;
                }
            }
        }
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(path, bytes);
    }
}

fn try_extract_model_graph(args: &Args) -> Option<ModelGraph> {
    if args.no_whitebox
        || !env_bool_alias(
            "NUMENOMICS_CASCADE_WHITEBOX",
            "NUMENOMICS_V06_WHITEBOX",
            true,
        )
    {
        return None;
    }
    let source = match (&args.mir_file, &args.stan_file) {
        (Some(mir), _) => StanSource::Mir {
            file: mir,
            info: args.info_file.as_deref(),
        },
        (None, Some(file)) => StanSource::Stan {
            file,
            stanc: args.stanc.as_deref(),
            cache_dir: None,
        },
        (None, None) => return None,
    };
    lift_stan_model(source, args.data.as_deref())
        .ok()
        .map(|lift| lift.model)
}

fn parse_bool_flag(raw: Option<&str>) -> Option<bool> {
    match raw {
        Some("1" | "true" | "TRUE") => Some(true),
        Some("0" | "false" | "FALSE") => Some(false),
        _ => None,
    }
}

fn resolve_bool_alias(primary: Option<&str>, legacy: Option<&str>, default: bool) -> bool {
    parse_bool_flag(primary)
        .or_else(|| parse_bool_flag(legacy))
        .unwrap_or(default)
}

fn env_var_alias(primary: &str, legacy: &str) -> Option<String> {
    env::var(primary).ok().or_else(|| env::var(legacy).ok())
}

fn env_os_alias(primary: &str, legacy: &str) -> Option<std::ffi::OsString> {
    env::var_os(primary).or_else(|| env::var_os(legacy))
}

fn env_bool_alias(primary: &str, legacy: &str, default: bool) -> bool {
    let p = env::var(primary).ok();
    let l = env::var(legacy).ok();
    resolve_bool_alias(p.as_deref(), l.as_deref(), default)
}

/// Execution-affinity parallel-chain policy for `numenomics-worker --bridgestan-so`.
///
/// Mirrors `Cascade.Bridges.CompiledParallelAffinity` in `pudding`:
/// - Serializes black-box calls whenever the oracle is not thread-safe (`!thread_safe`),
/// - Unlocks parallel chains once pure-Rust `CompiledDensity` certifies unless the user
///   forbade parallelism (`--threads 0|1`, `parallel_chains: false`) or disabled the
///   `NUMENOMICS_CASCADE_PARALLEL_COMPILED` (legacy `NUMENOMICS_V06_PARALLEL_COMPILED`)
///   kill switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParallelChainPolicy {
    parallel_chains: bool,
    parallel_chains_when_compiled: bool,
}

impl ParallelChainPolicy {
    const fn resolve(
        threads: Option<usize>,
        cfg_parallel_chains: Option<bool>,
        thread_safe: bool,
        allow_compiled_parallel: bool,
    ) -> Self {
        let threads_allow = !matches!(threads, Some(0 | 1));
        let cfg_allows = !matches!(cfg_parallel_chains, Some(false));
        let user_allows_parallel = threads_allow && cfg_allows;
        Self {
            parallel_chains: user_allows_parallel && thread_safe,
            parallel_chains_when_compiled: user_allows_parallel
                && !thread_safe
                && allow_compiled_parallel,
        }
    }

    const fn needs_cascade_pool(
        self,
        enable_compiled_density: bool,
        has_model_graph: bool,
    ) -> bool {
        self.parallel_chains
            || (self.parallel_chains_when_compiled && enable_compiled_density && has_model_graph)
    }
}

fn run_bridgestan_mode(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let so = args
        .bridgestan_so
        .clone()
        .ok_or("missing --bridgestan-so")?;
    let max_draws = args.max_draws.ok_or("missing --max-draws")? as usize;
    let max_evals = args.max_evals.ok_or("missing --max-evals")?;
    let out_path = args.out.clone().ok_or("missing --out")?;
    let cfg_file = load_config(&args.config)?;
    let arm_name = selected_arm(&args, &cfg_file);
    let WorkerEngine::Cascade = resolve_worker_engine(arm_name.as_deref())?;
    if cfg_file.require_coupled_burnin.unwrap_or(false) {
        return write_v2_abstention_files(
            &out_path,
            0,
            max_evals,
            max_draws.max(2),
            COUPLED_BURNIN_ABSTAIN_REASON,
        );
    }
    let seed = args.seed.unwrap_or(0);
    let n_chains = args.n_chains.or(cfg_file.n_chains).unwrap_or(4).max(1);

    let mut bs_cfg = BridgeStanConfig::new(so);
    if let Some(data) = args.data.clone() {
        bs_cfg = bs_cfg.with_data_json(data);
    }
    // Use seed for both construction and gq base deterministically.
    bs_cfg = bs_cfg.with_model_construction_seed(seed as u32);
    bs_cfg = bs_cfg.with_gq_seed(seed as u32);
    bs_cfg = bs_cfg.with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock);

    let oracle = BridgeStanOracle::open(bs_cfg).map_err(|e| io::Error::other(e.to_string()))?;
    let desc = oracle.descriptor();
    let thread_safe = desc.affinity == ExecutionAffinity::ConcurrentWorkers;
    let allow_compiled_parallel = env_bool_alias(
        "NUMENOMICS_CASCADE_PARALLEL_COMPILED",
        "NUMENOMICS_V06_PARALLEL_COMPILED",
        true,
    );
    let par_policy = ParallelChainPolicy::resolve(
        args.threads,
        cfg_file.parallel_chains,
        thread_safe,
        allow_compiled_parallel,
    );
    let parallel_chains = par_policy.parallel_chains;
    let target = SyncHvpOracleTarget::new(oracle);

    if cfg_file.require_coupled_burnin.unwrap_or(false) {
        return write_v2_abstention_files(
            &out_path,
            target.dim(),
            max_evals,
            max_draws.max(2),
            COUPLED_BURNIN_ABSTAIN_REASON,
        );
    }

    let model_graph = try_extract_model_graph(&args);
    let trace = args
        .trace
        .clone()
        .or_else(|| {
            env_os_alias("NUMENOMICS_CASCADE_TRACE", "NUMENOMICS_V06_TRACE").map(PathBuf::from)
        })
        .map(|dir| TraceDir::create(dir).map(Trace::new))
        .transpose()?;
    let run_cfg = build_cascade_config(
        max_evals,
        args.max_seconds,
        n_chains,
        max_draws.max(2),
        seed,
        parallel_chains,
        par_policy.parallel_chains_when_compiled,
        trace,
        &cfg_file,
    );
    let needs_pool =
        par_policy.needs_cascade_pool(run_cfg.enable_compiled_density, model_graph.is_some());
    let out = if needs_pool && matches!(args.threads, Some(k) if k > 1) {
        let k = args.threads.unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(k).build()?;
        pool.install(|| run_cascade_with_model(&target, model_graph.as_ref(), &run_cfg))
    } else if !needs_pool {
        numenomics_engine::cascade_core::par::with_serial_execution(|| {
            run_cascade_with_model(&target, model_graph.as_ref(), &run_cfg)
        })
    } else {
        run_cascade_with_model(&target, model_graph.as_ref(), &run_cfg)
    };
    let payload = encode_v2_output(&out, target.dim()).map_err(io::Error::other)?;
    fs::write(&out_path, &payload)?;
    let sidecar = PathBuf::from(format!("{}.json", out_path.display()));
    let pretty = serde_json::to_string_pretty(&out.diagnostics)?;
    fs::write(sidecar, pretty)?;
    Ok(())
}

fn run_native_mode(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let max_draws = args.max_draws.ok_or("missing --max-draws")? as usize;
    let max_evals = args.max_evals.unwrap_or(0);
    let out_path = args.out.clone().ok_or("missing --out")?;
    let cfg_file = load_config(&args.config)?;
    let arm_name = selected_arm(&args, &cfg_file);
    let WorkerEngine::Cascade = resolve_worker_engine(arm_name.as_deref())?;
    if cfg_file.require_coupled_burnin.unwrap_or(false) {
        return write_v2_abstention_files(
            &out_path,
            0,
            max_evals,
            max_draws.max(2),
            COUPLED_BURNIN_ABSTAIN_REASON,
        );
    }
    let seed = args.seed.unwrap_or(0);
    let n_chains = args.n_chains.or(cfg_file.n_chains).unwrap_or(4).max(1);
    let data_path = args.data.as_deref().map(PathBuf::from);

    let session = if let Some(num_path) = &args.num_model {
        let regime = match args.regime.as_deref() {
            Some(r) => CascadeRegime::parse(r).map_err(io::Error::other)?,
            None => {
                if args.no_whitebox {
                    CascadeRegime::BlackBox
                } else {
                    CascadeRegime::FullNative
                }
            }
        };
        NativeCascadeSession::open_num_file_with_rebase(
            num_path,
            data_path.as_deref(),
            regime,
            None,
            &args.rebase_1based,
        )
        .map_err(io::Error::other)?
    } else if let Some(stan_path) = &args.stan_import {
        NativeCascadeSession::open_stan_import_file(
            stan_path,
            data_path.as_deref(),
            None,
            &args.rebase_1based,
        )
        .map_err(io::Error::other)?
    } else {
        return Err("missing --num-model or --stan-import".into());
    };

    let run_cfg = NativeRunConfig {
        seed,
        max_evals: effective_cascade_max_evals(max_evals),
        max_seconds: args.max_seconds,
        n_chains,
        draws_per_chain: max_draws.max(2),
        warmup_frac: cfg_file.warmup_frac.unwrap_or(0.30),
        threads: args.threads,
        parallel_chains: cfg_file.parallel_chains,
        with_evidence: args.with_evidence,
        force_kernel: cfg_file.force_kernel,
    };

    let res = session.run_flat(&run_cfg).map_err(io::Error::other)?;
    let payload = if res.abstained || res.n_chains == 0 || res.draws_per_chain < 2 {
        let reason = res
            .abstain_reason
            .clone()
            .unwrap_or_else(|| "cascade abstained".to_string());
        encode_v2_abstain(&reason, &res.worker_diagnostics).map_err(io::Error::other)?
    } else {
        encode_v2_parts(
            res.n_chains,
            res.draws_per_chain,
            res.constrained_dim,
            &res.flat_draws,
            res.log_weights.as_deref(),
            &res.worker_diagnostics,
        )
        .map_err(io::Error::other)?
    };
    fs::write(&out_path, &payload)?;
    let sidecar = PathBuf::from(format!("{}.json", out_path.display()));
    let pretty = serde_json::to_string_pretty(&res.worker_diagnostics)?;
    fs::write(sidecar, pretty)?;
    Ok(())
}

fn main() {
    let argv: Vec<String> = env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            process::exit(2);
        }
    };

    if let Some(cpus) = &args.cpu_affinity
        && let Err(e) = apply_cpu_affinity(cpus)
    {
        eprintln!("numenomics-worker: {e}");
        process::exit(1);
    }

    let res: Result<(), Box<dyn std::error::Error>> =
        if args.num_model.is_some() || args.stan_import.is_some() {
            run_native_mode(args)
        } else if args.bridgestan_so.is_some() {
            run_bridgestan_mode(args)
        } else if args.broker_fd.is_some() {
            run_broker_mode(args)
        } else {
            Err(usage().into())
        };

    if let Err(e) = res {
        eprintln!("numenomics-worker: {e}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON, APPROX_V2_FLAG_HAS_LOG_WEIGHTS, Args,
        ParallelChainPolicy, WorkerConfig, WorkerEngine, apply_cpu_affinity,
        broker_v2_draws_per_chain, build_cascade_config, encode_v2_parts, parse_args,
        parse_cpu_affinity, resolve_bool_alias, resolve_worker_engine, selected_arm,
        validate_worker_config,
    };

    fn reference_encode_v2_parts(
        n_chains: usize,
        draws_per_chain: usize,
        dim: usize,
        draws: &[f64],
        log_weights: Option<&[f64]>,
        diagnostics: &impl serde::Serialize,
    ) -> Vec<u8> {
        let mut flags = APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;
        if log_weights.is_some() {
            flags |= APPROX_V2_FLAG_HAS_LOG_WEIGHTS;
        }
        let diag_json = serde_json::to_string(diagnostics).unwrap();
        let mut payload = Vec::new();
        payload.extend_from_slice(&(n_chains as u32).to_le_bytes());
        payload.extend_from_slice(&(draws_per_chain as u32).to_le_bytes());
        payload.extend_from_slice(&(dim as u32).to_le_bytes());
        payload.extend_from_slice(&flags.to_le_bytes());
        for v in draws {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(lw) = log_weights {
            for v in lw {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        payload.extend_from_slice(&(diag_json.len() as u32).to_le_bytes());
        payload.extend_from_slice(diag_json.as_bytes());
        payload
    }

    #[test]
    fn encode_v2_parts_is_byte_identical_and_preallocated() {
        let n_chains = 4;
        let draws_per_chain = 7;
        let dim = 5;
        let draws: Vec<f64> = (0..n_chains * draws_per_chain * dim)
            .map(|i| (i as f64) * 0.375 - 12.25)
            .collect();
        let log_weights: Vec<f64> = (0..n_chains * draws_per_chain)
            .map(|i| -(i as f64) * 0.125)
            .collect();
        let diag = serde_json::json!({ "ok": true, "n_chains": n_chains });

        for lw in [None, Some(log_weights.as_slice())] {
            let actual =
                encode_v2_parts(n_chains, draws_per_chain, dim, &draws, lw, &diag).unwrap();
            let expected =
                reference_encode_v2_parts(n_chains, draws_per_chain, dim, &draws, lw, &diag);
            assert_eq!(actual, expected);
            assert_eq!(actual.capacity(), actual.len());
        }
    }

    #[test]
    fn cpu_affinity_flag_parses_and_validates() {
        assert_eq!(parse_cpu_affinity("0").unwrap(), vec![0]);
        assert_eq!(parse_cpu_affinity("0, 2,4, 7").unwrap(), vec![0, 2, 4, 7]);
        assert!(parse_cpu_affinity("").is_err());
        assert!(parse_cpu_affinity(" , ").is_err());
        assert!(parse_cpu_affinity("0,abc").is_err());

        let argv: Vec<String> = vec![
            "--cpu-affinity".to_string(),
            "0,1".to_string(),
            "--threads".to_string(),
            "2".to_string(),
        ];
        let parsed = parse_args(&argv).unwrap();
        assert_eq!(parsed.cpu_affinity, Some(vec![0, 1]));
        assert_eq!(parsed.threads, Some(2));

        // Pinning to CPU 0 (or no-op off Linux) should succeed on standard test hosts;
        // on Linux containers where CPU 0 might be masked out, query the current affinity mask.
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `cpu_set_t` is a POD bitset initialized by `CPU_ZERO`.
            let mut cur: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            // SAFETY: pid 0 queries the calling thread's current affinity mask.
            let rc = unsafe {
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw mut cur)
            };
            assert_eq!(rc, 0);
            let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
            let allowed: Vec<usize> = (0..max_cpus)
                .filter(|&c| {
                    // SAFETY: `c < max_cpus` and `cur` is initialized.
                    unsafe { libc::CPU_ISSET(c, &cur) }
                })
                .collect();
            assert_ne!(allowed.len(), 0);
            apply_cpu_affinity(&allowed).expect("re-applying current affinity must succeed");
        }
        #[cfg(not(target_os = "linux"))]
        {
            apply_cpu_affinity(&[0, 1]).expect("no-op off Linux");
        }
    }

    #[test]
    fn parallel_policy_matches_affinity_and_gates() {
        // Non-threaded oracle, default threads (None), kill switch enabled -> parallel when compiled.
        let p = ParallelChainPolicy::resolve(None, None, false, true);
        assert!(!p.parallel_chains);
        assert!(p.parallel_chains_when_compiled);
        assert!(p.needs_cascade_pool(true, true));
        assert!(!p.needs_cascade_pool(true, false));
        assert!(!p.needs_cascade_pool(false, true));

        // Explicit --threads 4 on non-threaded oracle -> parallel when compiled.
        let p4 = ParallelChainPolicy::resolve(Some(4), None, false, true);
        assert!(!p4.parallel_chains);
        assert!(p4.parallel_chains_when_compiled);
        assert!(p4.needs_cascade_pool(true, true));

        // --threads 1 or --threads 0 forbids parallelism unconditionally.
        for t in [Some(0), Some(1)] {
            for ts in [false, true] {
                let pt = ParallelChainPolicy::resolve(t, None, ts, true);
                assert!(!pt.parallel_chains);
                assert!(!pt.parallel_chains_when_compiled);
                assert!(!pt.needs_cascade_pool(true, true));
            }
        }

        // Config `parallel_chains: Some(false)` forbids parallelism unconditionally.
        for ts in [false, true] {
            let pc = ParallelChainPolicy::resolve(Some(4), Some(false), ts, true);
            assert!(!pc.parallel_chains);
            assert!(!pc.parallel_chains_when_compiled);
            assert!(!pc.needs_cascade_pool(true, true));
        }

        // Kill switch (`NUMENOMICS_CASCADE_PARALLEL_COMPILED=0` / `NUMENOMICS_V06_PARALLEL_COMPILED=0`)
        // disables compiled parallelism only.
        let pk_nonthread = ParallelChainPolicy::resolve(Some(4), None, false, false);
        assert!(!pk_nonthread.parallel_chains);
        assert!(!pk_nonthread.parallel_chains_when_compiled);
        assert!(!pk_nonthread.needs_cascade_pool(true, true));

        let pk_thread = ParallelChainPolicy::resolve(Some(4), None, true, false);
        assert!(pk_thread.parallel_chains);
        assert!(!pk_thread.parallel_chains_when_compiled);
        assert!(pk_thread.needs_cascade_pool(false, false));
    }

    #[test]
    fn env_bool_alias_prefers_primary_and_keeps_legacy_fallback() {
        assert!(!resolve_bool_alias(Some("0"), Some("1"), true));
        assert!(resolve_bool_alias(Some("1"), Some("0"), false));
        assert!(!resolve_bool_alias(None, Some("0"), true));
        assert!(resolve_bool_alias(None, Some("1"), false));
        assert!(resolve_bool_alias(Some("invalid"), Some("true"), false));
        assert!(!resolve_bool_alias(None, None, false));
        assert!(resolve_bool_alias(None, None, true));
    }

    #[test]
    fn arm_dispatch_table_accepts_canonical_and_compat_arms_and_rejects_removed_versions() {
        for accepted in [
            None,
            Some("cascade"),
            Some("v08"),
            Some("v0.8"),
            Some("sota"),
            Some("adaptive_walnuts"),
        ] {
            assert_eq!(
                resolve_worker_engine(accepted),
                Ok(WorkerEngine::Cascade),
                "expected arm {accepted:?} to dispatch to canonical Cascade"
            );
        }

        for removed_v010 in [
            "v05",
            "cascade_v05",
            "v0.5",
            "v02",
            "cascade_v02",
            "v0.2",
            "v06",
            "cascade_v06",
            "v0.6",
            "v07",
            "v0.7",
        ] {
            let err = resolve_worker_engine(Some(removed_v010))
                .expect_err(&format!("legacy arm '{removed_v010}' must be rejected"));
            assert!(
                err.contains("removed in v0.10.0") && err.contains("cascade"),
                "unexpected error for '{removed_v010}': {err}"
            );
        }

        for removed_v08 in ["v03", "pooled", "refresh", "warp"] {
            let err = resolve_worker_engine(Some(removed_v08))
                .expect_err(&format!("legacy arm '{removed_v08}' must be rejected"));
            assert!(
                err.contains("removed in v0.8.0") && !err.contains("v05"),
                "unexpected error for '{removed_v08}': {err}"
            );
        }

        let unknown = resolve_worker_engine(Some("mystery_engine"))
            .expect_err("unknown arm must be rejected");
        assert!(
            unknown.contains("unknown arm"),
            "unexpected unknown-arm error: {unknown}"
        );
    }

    #[test]
    fn selected_arm_prefers_cli_flag_over_config() {
        let args = Args {
            arm: Some("v08".to_string()),
            ..Args::default()
        };
        let cfg = WorkerConfig {
            arm: Some("v05".to_string()),
            ..WorkerConfig::default()
        };
        assert_eq!(selected_arm(&args, &cfg).as_deref(), Some("v08"));

        let args_none = Args::default();
        assert_eq!(selected_arm(&args_none, &cfg).as_deref(), Some("v05"));
    }

    #[test]
    fn broker_v2_draws_per_chain_enforces_total_budget() {
        assert_eq!(broker_v2_draws_per_chain(320, 4).unwrap(), 80);
        assert_eq!(broker_v2_draws_per_chain(20, 2).unwrap(), 10);
        assert_eq!(broker_v2_draws_per_chain(21, 2).unwrap(), 10);
        assert_eq!(broker_v2_draws_per_chain(8, 4).unwrap(), 2);
        // `max_draws < n_chains` -> 0 draws per chain -> clean abstention error.
        assert!(
            broker_v2_draws_per_chain(3, 4)
                .unwrap_err()
                .contains("smaller than n_chains")
        );
        assert!(
            broker_v2_draws_per_chain(0, 4)
                .unwrap_err()
                .contains("smaller than n_chains")
        );
        // `max_draws = 4, n_chains = 4` -> 1 draw per chain (< 2) -> abstention instead of overflowing.
        assert!(
            broker_v2_draws_per_chain(4, 4)
                .unwrap_err()
                .contains("at least 2 draws per chain")
        );
        assert!(
            broker_v2_draws_per_chain(7, 4)
                .unwrap_err()
                .contains("at least 2 draws per chain")
        );
    }

    #[test]
    fn validate_worker_config_rejects_enable_cgtt_true_and_accepts_false_or_none() {
        assert!(validate_worker_config(&WorkerConfig::default()).is_ok());
        assert!(
            validate_worker_config(&WorkerConfig {
                enable_cgtt: Some(false),
                ..WorkerConfig::default()
            })
            .is_ok()
        );
        let err = validate_worker_config(&WorkerConfig {
            enable_cgtt: Some(true),
            ..WorkerConfig::default()
        })
        .unwrap_err();
        assert!(
            err.contains("enable_cgtt") && err.contains("v0.10.0"),
            "{err}"
        );
    }

    #[test]
    fn build_cascade_config_matches_between_broker_and_bridgestan() {
        let wf = WorkerConfig {
            warmup_frac: Some(0.25),
            ..WorkerConfig::default()
        };
        let broker_cfg = build_cascade_config(5000, Some(10.0), 4, 80, 7, false, false, None, &wf);
        let bs_cfg = build_cascade_config(5000, Some(10.0), 4, 80, 7, false, false, None, &wf);
        assert_eq!(broker_cfg.max_evals, bs_cfg.max_evals);
        assert_eq!(broker_cfg.max_seconds, bs_cfg.max_seconds);
        assert_eq!(broker_cfg.enable_funnel, bs_cfg.enable_funnel);
        assert_eq!(broker_cfg.enable_symmetry, bs_cfg.enable_symmetry);
        assert_eq!(broker_cfg.warmup_frac, 0.25);
    }
}

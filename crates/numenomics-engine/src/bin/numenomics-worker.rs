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
use std::path::PathBuf;
use std::process;
#[cfg(unix)]
use std::sync::{Arc, Mutex};

use numenomics_engine::cascade::v05::{
    CascadeKernel, CascadeRunConfig, CascadeRunOutput, run_cascade,
};
use numenomics_engine::cascade::{Trace, TraceSink, V06RunConfig, run_cascade_v06_with_model};
use numenomics_engine::core::oracle::{ExecutionAffinity, LocalOracle};
use numenomics_engine::ir::ModelGraph;
use numenomics_engine::stan::{BridgeStanConfig, BridgeStanOracle, NonThreadedPolicy};
use numenomics_engine::vnext::target::{SyncHvpOracleTarget, Target};
#[cfg(unix)]
use numenomics_vnext::{HardwareProfile, ModelInput, UserContract, infer as infer_vnext};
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

#[cfg(unix)]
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

#[cfg(unix)]
fn bytes_from_f64_slice(xs: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 8);
    extend_bytes_from_f64_slice(&mut out, xs);
    out
}

#[cfg(unix)]
#[allow(dead_code)]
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

    #[allow(dead_code)]
    fn fail(&self, reason: &str) -> ! {
        if let Ok(mut conn) = self.conn.lock() {
            let _ = conn.send_frame_bytes(TAG_RESP_ERR, reason.as_bytes());
        }
        process::exit(1);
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

#[cfg(unix)]
impl cascade_next::Density for BrokerOracle {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        match gradient {
            Some(g) => self.query(x, g),
            None => self.query(x, &mut []),
        }
    }

    fn gradients(&self, rows: &[Vec<f64>]) -> Vec<(f64, Vec<f64>)> {
        if rows.is_empty() {
            return Vec::new();
        }
        if self.scalar_gradients {
            return rows
                .iter()
                .map(|x| {
                    let mut grad = vec![0.0; self.dim];
                    let lp = self.query(x, &mut grad);
                    (lp, grad)
                })
                .collect();
        }
        let n = rows.len();
        let mut flat = Vec::with_capacity(n * self.dim);
        for r in rows {
            flat.extend_from_slice(r);
        }
        let mut lps = vec![0.0; n];
        let mut grads = vec![0.0; n * self.dim];
        self.eval_grad_batch(&flat, n, &mut lps, &mut grads);
        lps.into_iter()
            .zip(grads.chunks_exact(self.dim).map(<[f64]>::to_vec))
            .collect()
    }

    fn log_densities(&self, rows: &[Vec<f64>]) -> Vec<f64> {
        if rows.is_empty() {
            return Vec::new();
        }
        if self.scalar_gradients || env::var_os("CASCADE_SCALAR").is_some() {
            return rows.iter().map(|x| self.query(x, &mut [])).collect();
        }
        let n = rows.len();
        let mut flat = Vec::with_capacity(n * self.dim);
        for r in rows {
            flat.extend_from_slice(r);
        }
        let mut lps = vec![0.0; n];
        self.eval_density_batch(&flat, n, &mut lps);
        lps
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
fn encode_approx_v1(draws: &[Vec<f64>], dim: usize, limit: usize) -> Result<Vec<u8>, String> {
    let n = draws.len().min(limit);
    if n < 2 {
        return Err("need at least 2 draws".to_string());
    }
    if draws
        .iter()
        .any(|r| r.len() != dim || !r.iter().all(|x| x.is_finite()))
    {
        return Err("invalid draws".to_string());
    }
    let mut payload = Vec::with_capacity(12 + n * dim * 8);
    payload.extend_from_slice(&(n as u32).to_le_bytes());
    payload.extend_from_slice(&(dim as u32).to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes()); // has_lw = 0
    for i in 0..n {
        let row = if n == 1 {
            0
        } else {
            i * (draws.len() - 1) / (n - 1)
        };
        payload.extend_from_slice(&bytes_from_f64_slice(&draws[row]));
    }
    Ok(payload)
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
        payload.extend_from_slice(&bytes_from_f64_slice(&flat[start..start + dim]));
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
    let mut flags = APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;
    if log_weights.is_some() {
        flags |= APPROX_V2_FLAG_HAS_LOG_WEIGHTS;
    }
    let diag_json = serde_json::to_string(diagnostics).map_err(|e| e.to_string())?;
    let mut payload = Vec::new();
    payload.extend_from_slice(&n_chains_u32.to_le_bytes());
    payload.extend_from_slice(&draws_per_chain_u32.to_le_bytes());
    payload.extend_from_slice(&(dim as u32).to_le_bytes());
    payload.extend_from_slice(&flags.to_le_bytes());
    for v in draws {
        payload.extend_from_slice(&v.to_le_bytes());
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
        for v in lw {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }
    payload.extend_from_slice(&(diag_json.len() as u32).to_le_bytes());
    payload.extend_from_slice(diag_json.as_bytes());
    Ok(payload)
}

fn encode_v2_non_abstain(out: &CascadeRunOutput, dim: usize) -> Result<Vec<u8>, String> {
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

fn encode_v2_abstain(reason: &str, diagnostics: &impl serde::Serialize) -> Result<Vec<u8>, String> {
    let diag_json = serde_json::to_string(diagnostics).map_err(|e| e.to_string())?;
    let flags = APPROX_V2_FLAG_ABSTAIN | APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON;
    let mut payload = Vec::new();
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
    "usage: numenomics-worker shell-audit <affine|shell|cloud> <seed> <dim>\n\
     | numenomics-worker --broker-fd <fd> --dim <dim> [--arm <arm>] [--config <path.json>] [--scalar-gradients] [--threads <k>]\n\
     | numenomics-worker <fd> <dim> [--scalar-gradients] [--arm <arm>] [--config <path.json>] [--threads <k>]\n\
     | numenomics-worker --bridgestan-so <path.so> [--data <data.json>] --max-draws <N> --max-evals <B> [--max-seconds <S>] [--seed <u64>] [--n-chains <C>] [--threads <k>] [--config <path.json>] [--trace <dir>] --out <out_v2.bin>"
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
    shell_audit: bool,
    shell_arm: Option<String>,
    shell_seed: Option<u64>,
    shell_dim: Option<usize>,

    broker_fd: Option<i32>,
    dim: Option<usize>,
    arm: Option<String>,
    config: Option<PathBuf>,
    scalar_gradients: bool,
    threads: Option<usize>,

    bridgestan_so: Option<PathBuf>,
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
    if argv[0] == "shell-audit" {
        // Mode C: shell-audit <affine|shell|cloud> <seed> <dim>
        if argv.len() != 4 {
            return Err(
                "usage: numenomics-worker shell-audit <affine|shell|cloud> <seed> <dim>"
                    .to_string(),
            );
        }
        return Ok(Args {
            shell_audit: true,
            shell_arm: Some(argv[1].clone()),
            shell_seed: Some(parse_u64(&argv[2], "seed")?),
            shell_dim: Some(parse_usize(&argv[3], "dim")?),
            ..Args::default()
        });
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
            "--bridgestan-so" => {
                i += 1;
                out.bridgestan_so = Some(PathBuf::from(
                    argv.get(i).ok_or("--bridgestan-so needs value")?,
                ));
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

fn load_config(path: &Option<PathBuf>) -> Result<WorkerConfig, String> {
    let Some(path) = path else {
        return Ok(WorkerConfig::default());
    };
    let bytes = fs::read(path).map_err(|e| format!("read config {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("parse config {}: {e}", path.display()))
}
fn run_shell_audit(arm: &str, seed: u64, dim: usize) -> Result<(), Box<dyn std::error::Error>> {
    let arm = match arm {
        "affine" => cascade_next::ShellFit::Affine,
        "shell" => cascade_next::ShellFit::Conditional,
        "cloud" => cascade_next::ShellFit::Cloud,
        _ => return Err("unknown fit".into()),
    };
    if !(1..=128).contains(&dim) {
        return Err("invalid dimension".into());
    }
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    if !input.len().is_multiple_of(8 * dim) {
        return Err("partial row".into());
    }
    let pilot: Vec<Vec<f64>> = input
        .chunks_exact(8 * dim)
        .map(|row| {
            row.chunks_exact(8)
                .map(|v| f64::from_le_bytes(v.try_into().expect("chunk")))
                .collect()
        })
        .collect();
    let plan = cascade_next::shell_plan(&pilot, seed, arm).map_err(|_| "invalid pilot")?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for x in [plan.slope, plan.curvature]
        .iter()
        .chain(&plan.mean)
        .chain(&plan.covariance)
    {
        out.write_all(&x.to_le_bytes())?;
    }
    for (i, row) in plan.proposals.iter().enumerate() {
        for x in row.iter().chain([&plan.scores[i], &plan.log_uniforms[i]]) {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
#[cfg(unix)]
fn selected_arm(args: &Args, cfg: &WorkerConfig) -> String {
    args.arm
        .clone()
        .or_else(|| cfg.arm.clone())
        .unwrap_or_else(|| "cascade".to_string())
}

#[cfg(unix)]
fn is_legacy_cascade_arm(arm: &str) -> bool {
    matches!(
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
    )
}

#[cfg(unix)]
fn run_legacy_arm(
    oracle: &Arc<BrokerOracle>,
    dim: usize,
    limit: usize,
    max_evals: usize,
    seed: u64,
    arm: &str,
) -> Result<Vec<u8>, String> {
    let encode = |draws: &[Vec<f64>]| encode_approx_v1(draws, dim, limit);

    match arm {
        "shell" => cascade_next::sample_shell(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::ShellFit::Conditional,
        )
        .map_err(|_| "shell trajectory failed".to_string())
        .and_then(|draws| encode(&draws)),
        "affine" => cascade_next::sample_shell(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::ShellFit::Affine,
        )
        .map_err(|_| "shell trajectory failed".to_string())
        .and_then(|draws| encode(&draws)),
        "cloud" => cascade_next::sample_shell(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::ShellFit::Cloud,
        )
        .map_err(|_| "shell trajectory failed".to_string())
        .and_then(|draws| encode(&draws)),

        "coordinate" => cascade_next::sample_slices(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::SliceSearch::Coordinate,
        )
        .map_err(|_| "slice trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "oblique" => cascade_next::sample_slices(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::SliceSearch::Oblique,
        )
        .map_err(|_| "slice trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),

        "four" => cascade_next::sample_hmc(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Adaptation::Four,
        )
        .map_err(|_| "HMC trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "linear" => cascade_next::sample_hmc(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Adaptation::Linear,
        )
        .map_err(|_| "HMC trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "pooled" => cascade_next::sample_hmc(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Adaptation::Pooled,
        )
        .map_err(|_| "HMC trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "separate" => cascade_next::sample_hmc(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Adaptation::Separate,
        )
        .map_err(|_| "HMC trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "warp" => cascade_next::sample_hmc(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Adaptation::Warp,
        )
        .map_err(|_| "HMC trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),

        "balanced" => cascade_next::sample_scatter(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Scatter::Balanced,
        )
        .map_err(|_| "transport trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "radii" => cascade_next::sample_scatter(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Scatter::Radii,
        )
        .map_err(|_| "transport trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "robust" => cascade_next::sample_scatter(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Scatter::Robust,
        )
        .map_err(|_| "transport trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),

        "guided" => cascade_next::sample_search(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Search::Guided,
        )
        .map_err(|_| "transport trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "random_ray" => cascade_next::sample_search(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Search::Random,
        )
        .map_err(|_| "transport trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),

        "local_tails" => {
            cascade_next::sample_local_tails(oracle.as_ref(), dim, limit, max_evals, seed)
                .map_err(|_| "transport trajectory failed".to_string())
                .and_then(|chain| encode(&chain.draws))
        }
        "ranked" => cascade_next::sample_ranked(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "transport trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),
        "uncoupled" => cascade_next::sample_uncoupled(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "transport trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),
        "ensemble" => cascade_next::sample_ensemble(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "transport trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),
        "guarded" => cascade_next::sample_guarded(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "transport trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),
        "mixture" => cascade_next::sample_mixture(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "transport trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),
        "grid" => cascade_next::sample_grid(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "transport trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),
        "transport" => cascade_next::sample_transport(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "transport trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),

        "refresh" => cascade_next::sample_refresh(oracle.as_ref(), dim, limit, max_evals, seed)
            .map_err(|_| "refresh trajectory failed".to_string())
            .and_then(|chain| encode(&chain.draws)),

        "identity" => cascade_next::sample(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Coordinates::Identity,
        )
        .map_err(|_| "vNext trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),
        "quadratic" => cascade_next::sample(
            oracle.as_ref(),
            dim,
            limit,
            max_evals,
            seed,
            cascade_next::Coordinates::LocalQuadratic,
        )
        .map_err(|_| "vNext trajectory failed".to_string())
        .and_then(|chain| encode(&chain.draws)),

        "v03" => {
            let target: Arc<dyn Target> = oracle.clone();
            let model = ModelInput::Opaque(target);
            let hw = HardwareProfile::multicore(1e-5, 1, 16, 1 << 16);
            let contract = UserContract {
                budget_evals: max_evals,
                seed,
                ..UserContract::default()
            };
            let outcome = infer_vnext(&model, &hw, &contract);
            match outcome {
                Ok(out) if out.is_completed() => encode(&out.result().draws),
                Ok(_) => Err("incomplete Cascade inference".to_string()),
                Err(_) => Err("Cascade inference error".to_string()),
            }
        }
        _ => Err(format!("unknown legacy arm: {arm}")),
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
            let max_draws = u64::from_le_bytes(cmd[0..8].try_into().unwrap());
            let max_evaluations = u64::from_le_bytes(cmd[8..16].try_into().unwrap());
            let max_seconds = f64::from_le_bytes(cmd[16..24].try_into().unwrap());
            let seed = u64::from_le_bytes(cmd[24..32].try_into().unwrap());

            if matches!(arm.as_str(), "cascade" | "cascade_v05" | "sota") {
                let n_chains = cfg.n_chains.unwrap_or(4).max(1);
                let draws_per_chain = (max_draws as usize).div_ceil(n_chains).max(2);
                let cascade_cfg = CascadeRunConfig {
                    max_evals: effective_cascade_max_evals(max_evaluations),
                    max_seconds: (max_seconds > 0.0 && max_seconds.is_finite())
                        .then_some((max_seconds * 0.96).max(0.05)),
                    n_chains,
                    draws_per_chain,
                    warmup_frac: cfg.warmup_frac.unwrap_or(0.25),
                    seed,
                    require_coupled_burnin: cfg.require_coupled_burnin.unwrap_or(false),
                    parallel_chains: false,
                    enable_cgtt: cfg.enable_cgtt.unwrap_or(true),
                    force_kernel: cfg.force_kernel,
                };
                let out = run_cascade(oracle.as_ref(), &cascade_cfg);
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
                    .map_err(|e| io::Error::other(e))?;
                oracle.send_result_frame(TAG_RESP_APPROX_BIN, &payload)?;
                return Ok(());
            }

            if !is_legacy_cascade_arm(&arm) {
                oracle.send_result_frame(TAG_RESP_ERR, format!("unknown arm: {arm}").as_bytes())?;
                return Ok(());
            }

            let limit = usize::try_from(max_draws).unwrap_or(usize::MAX);
            let budget = if max_evaluations == 0 {
                usize::MAX
            } else {
                usize::try_from(max_evaluations).unwrap_or(usize::MAX)
            };
            match run_legacy_arm(&oracle, dim, limit, budget, seed, &arm) {
                Ok(payload) => {
                    oracle.send_result_frame(TAG_RESP_APPROX_BIN, &payload)?;
                }
                Err(msg) => {
                    oracle.send_result_frame(TAG_RESP_ERR, msg.as_bytes())?;
                }
            }
            Ok(())
        }
        TAG_CMD_APPROXIMATE_V2 => {
            if cmd.len() != 40 {
                let _ = oracle
                    .send_result_frame(TAG_RESP_ERR, b"expected 40-byte approximate v2 command");
                return Ok(());
            }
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
            let draws_per_chain = (max_draws as usize).max(2);
            let cascade_cfg = CascadeRunConfig {
                max_evals: effective_cascade_max_evals(max_evaluations),
                max_seconds: (max_seconds > 0.0 && max_seconds.is_finite())
                    .then_some((max_seconds * 0.96).max(0.05)),
                n_chains,
                draws_per_chain,
                warmup_frac: cfg.warmup_frac.unwrap_or(0.25),
                seed,
                require_coupled_burnin: cfg.require_coupled_burnin.unwrap_or(false),
                parallel_chains: false,
                enable_cgtt: cfg.enable_cgtt.unwrap_or(true),
                force_kernel: cfg.force_kernel,
            };
            let out = run_cascade(oracle.as_ref(), &cascade_cfg);
            let payload = if out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2 {
                let reason = out
                    .abstain_reason
                    .clone()
                    .unwrap_or_else(|| "cascade abstained".to_string());
                encode_v2_abstain(&reason, &out.diagnostics).map_err(|e| io::Error::other(e))?
            } else {
                encode_v2_non_abstain(&out, dim).map_err(|e| io::Error::other(e))?
            };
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

fn discover_stanc_binary(explicit: Option<&PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit
        && p.is_file()
    {
        return Some(p.clone());
    }
    if let Ok(env_p) = env::var("NUMENOMICS_STANC") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            for bin in ["stanc3", "stanc"] {
                let cand = dir.join(bin);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        let home_p = PathBuf::from(home);
        for base in [".bridgestan", ".cmdstan"] {
            let dir = home_p.join(base);
            if let Ok(entries) = fs::read_dir(&dir) {
                let mut versions: Vec<PathBuf> = entries
                    .filter_map(Result::ok)
                    .map(|e| e.path().join("bin").join("stanc"))
                    .filter(|p| p.is_file())
                    .collect();
                versions.sort();
                if let Some(latest) = versions.pop() {
                    return Some(latest);
                }
            }
        }
    }
    None
}

fn load_data_json_text(data_arg: Option<&str>) -> Option<String> {
    let raw = data_arg?;
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        return Some(trimmed.to_owned());
    }
    fs::read_to_string(trimmed).ok()
}

/// `--trace DIR` (or `NUMENOMICS_V06_TRACE=DIR`): `DIR/trace.jsonl` holds one JSON object per
/// event; `DIR/<stage>_c<chain>.f64` holds each warmup history as little-endian `f64`:
/// `[n, d]`, then `n x d` positions, then `n x d` gradients. If a fallback run (e.g. Layer-1
/// after Layer-2 Schur) writes the same `(stage, chain)` again, it is stored as
/// `DIR/<stage>_c<chain>_r<k>.f64` so earlier stage histories are never overwritten.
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

/// Minimal FIPS 180-4 SHA-256 hex digest (zero extra crate dependencies).
#[allow(clippy::unreadable_literal)]
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

fn stanc_cache_key(stan_path: &std::path::Path, stanc_path: &std::path::Path) -> Option<String> {
    let src = fs::read(stan_path).ok()?;
    // Bypass cache whenever source contains `#include` since included files are not hashed.
    if src.windows(b"#include".len()).any(|w| w == b"#include") {
        return None;
    }
    let src_hash = sha256_hex(&src);
    let meta = fs::metadata(stanc_path).ok();
    let mtime_ns = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let size = meta.as_ref().map_or(0, std::fs::Metadata::len);
    let stanc_id = format!("{}:{mtime_ns}:{size}", stanc_path.display());
    Some(format!(
        "{src_hash}-{}",
        &sha256_hex(stanc_id.as_bytes())[..16]
    ))
}

#[cfg(unix)]
fn current_unix_uid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata("/proc/self")
        .ok()
        .map(|m| m.uid())
        .or_else(|| env::var("UID").ok().and_then(|s| s.parse::<u32>().ok()))
}

fn ensure_secure_mir_cache_dir() -> Option<PathBuf> {
    let base = env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join("numenomics").join("mir"))
        .or_else(|| {
            env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .filter(|p| p.is_absolute())
                .map(|p| p.join(".cache").join("numenomics").join("mir"))
        });

    #[cfg(unix)]
    let dir = {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        let uid = current_unix_uid();
        let dir = base
            .or_else(|| uid.map(|u| env::temp_dir().join(format!("numenomics-mir-cache-{u}"))))?;
        match fs::symlink_metadata(&dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return None;
                }
                if let Some(u) = uid
                    && meta.uid() != u
                {
                    return None;
                }
                if (meta.mode() & 0o077) != 0
                    && fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).is_err()
                {
                    return None;
                }
            }
            Err(_) => {
                let mut builder = fs::DirBuilder::new();
                builder.recursive(true).mode(0o700);
                builder.create(&dir).ok()?;
                let meta = fs::symlink_metadata(&dir).ok()?;
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return None;
                }
                if let Some(u) = uid
                    && meta.uid() != u
                {
                    return None;
                }
                if (meta.mode() & 0o077) != 0
                    && fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).is_err()
                {
                    return None;
                }
            }
        }
        dir
    };

    #[cfg(not(unix))]
    let dir = {
        let dir = base?;
        fs::create_dir_all(&dir).ok()?;
        dir
    };

    Some(dir)
}

fn try_extract_model_graph(args: &Args) -> Option<ModelGraph> {
    if args.no_whitebox || env::var("NUMENOMICS_V06_WHITEBOX").ok().as_deref() == Some("0") {
        return None;
    }
    let data_json = load_data_json_text(args.data.as_deref())?;
    let (mir_text, info_text) = if let Some(mir_path) = &args.mir_file {
        let mir = fs::read_to_string(mir_path).ok()?;
        let info = args
            .info_file
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok());
        (mir, info)
    } else if let Some(stan_path) = &args.stan_file {
        if !stan_path.is_file() {
            return None;
        }
        let stanc = discover_stanc_binary(args.stanc.as_ref())?;
        let cache_file = stanc_cache_key(stan_path, &stanc).and_then(|key| {
            ensure_secure_mir_cache_dir().map(|dir| dir.join(format!("{key}.mir")))
        });
        let cached_opt = cache_file.as_ref().and_then(|cf| {
            let meta = fs::symlink_metadata(cf).ok()?;
            if !meta.file_type().is_file() {
                return None;
            }
            let cached = fs::read_to_string(cf).ok()?;
            (!cached.is_empty()).then_some(cached)
        });
        if let Some(cached) = cached_opt {
            (cached, None)
        } else {
            // `stanc --info` only annotates the lift report, never the `ModelGraph`, so the
            // worker does not pay for a second compiler process.
            let mir_out = process::Command::new(&stanc)
                .arg("--debug-mir")
                .arg(stan_path)
                .output()
                .ok()?;
            if !mir_out.status.success() {
                return None;
            }
            let text = String::from_utf8(mir_out.stdout).ok()?;
            if let Some(cf) = &cache_file {
                static TMP_COUNTER: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                let seq = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let tmp = cf.with_extension(format!("mir.{}.{seq}.tmp", process::id()));
                if fs::write(&tmp, text.as_bytes()).is_ok() {
                    if fs::rename(&tmp, cf).is_err() {
                        let _ = fs::remove_file(&tmp);
                    }
                } else {
                    let _ = fs::remove_file(&tmp);
                }
            }
            (text, None)
        }
    } else {
        return None;
    };
    ModelGraph::from_stan_mir(&mir_text, info_text.as_deref(), &data_json).ok()
}

fn env_bool_override(name: &str, default: bool) -> bool {
    match env::var(name).ok().as_deref() {
        Some("1" | "true" | "TRUE") => true,
        Some("0" | "false" | "FALSE") => false,
        _ => default,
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
    let parallel_chains = match args.threads {
        Some(1) => false,
        Some(k) if k > 1 => thread_safe,
        Some(_) => false,
        None => thread_safe,
    };

    let cascade_cfg = CascadeRunConfig {
        max_evals: effective_cascade_max_evals(max_evals),
        max_seconds: args
            .max_seconds
            .and_then(|s| (s > 0.0 && s.is_finite()).then_some((s * 0.96).max(0.05))),
        n_chains,
        draws_per_chain: max_draws.max(2),
        warmup_frac: cfg_file.warmup_frac.unwrap_or(0.25),
        seed,
        require_coupled_burnin: cfg_file.require_coupled_burnin.unwrap_or(false),
        parallel_chains,
        enable_cgtt: cfg_file.enable_cgtt.unwrap_or(true),
        force_kernel: cfg_file.force_kernel,
    };

    let target = SyncHvpOracleTarget::new(oracle);
    let arm_name = args
        .arm
        .clone()
        .or_else(|| cfg_file.arm.clone())
        .or_else(|| env::var("NUMENOMICS_CASCADE_ARM").ok());
    let use_v05 = matches!(arm_name.as_deref(), Some("v05" | "cascade_v05" | "v0.5"));
    let use_v06 = !use_v05
        && matches!(
            arm_name.as_deref(),
            None | Some("cascade" | "v06" | "cascade_v06" | "v0.6" | "adaptive_walnuts")
        );

    if use_v06 {
        let model_graph = try_extract_model_graph(&args);
        let default_v06 = V06RunConfig::default();
        let max_schur_colors = env::var("NUMENOMICS_V06_SCHUR_MAX_COLORS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_v06.max_schur_hvp_colors);
        let trace = args
            .trace
            .clone()
            .or_else(|| env::var_os("NUMENOMICS_V06_TRACE").map(PathBuf::from))
            .map(|dir| TraceDir::create(dir).map(Trace::new))
            .transpose()?;
        let v06_cfg = V06RunConfig {
            trace,
            max_evals: effective_cascade_max_evals(max_evals),
            max_seconds: args
                .max_seconds
                .and_then(|s| (s > 0.0 && s.is_finite()).then_some((s * 0.96).max(0.05))),
            n_chains,
            draws_per_chain: max_draws.max(2),
            warmup_frac: cfg_file.warmup_frac.unwrap_or(0.30),
            seed,
            parallel_chains,
            enable_whitebox_peel: env_bool_override(
                "NUMENOMICS_V06_PEEL",
                default_v06.enable_whitebox_peel,
            ),
            enable_whitebox_funnel: env_bool_override(
                "NUMENOMICS_V06_FUNNEL",
                default_v06.enable_whitebox_funnel,
            ),
            enable_whitebox_schur: env_bool_override(
                "NUMENOMICS_V06_SCHUR",
                default_v06.enable_whitebox_schur,
            ),
            max_schur_hvp_colors: max_schur_colors,
            enable_compiled_density: env_bool_override(
                "NUMENOMICS_V06_COMPILED",
                default_v06.enable_compiled_density,
            ),
            enable_funnel: env_bool_override("NUMENOMICS_V06_BB_FUNNEL", default_v06.enable_funnel),
            enable_symmetry: env_bool_override(
                "NUMENOMICS_V06_SYMMETRY",
                default_v06.enable_symmetry,
            ),
            ..default_v06
        };
        let out = if parallel_chains && matches!(args.threads, Some(k) if k > 1) {
            let k = args.threads.unwrap();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(k).build()?;
            pool.install(|| run_cascade_v06_with_model(&target, model_graph.as_ref(), &v06_cfg))
        } else {
            run_cascade_v06_with_model(&target, model_graph.as_ref(), &v06_cfg)
        };
        let payload = if out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2 {
            let reason = out
                .abstain_reason
                .clone()
                .unwrap_or_else(|| "cascade v0.6 abstained".to_string());
            encode_v2_abstain(&reason, &out.diagnostics).map_err(io::Error::other)?
        } else {
            let dim = target.dim();
            let draws = out.flat_draws();
            encode_v2_parts(
                out.n_chains(),
                out.draws_per_chain(),
                dim,
                &draws,
                out.log_weights.as_deref(),
                &out.diagnostics,
            )
            .map_err(io::Error::other)?
        };
        fs::write(&out_path, &payload)?;
        let sidecar = PathBuf::from(format!("{}.json", out_path.display()));
        let pretty = serde_json::to_string_pretty(&out.diagnostics)?;
        fs::write(sidecar, pretty)?;
        return Ok(());
    }

    let out = if parallel_chains && matches!(args.threads, Some(k) if k > 1) {
        let k = args.threads.unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(k).build()?;
        pool.install(|| run_cascade(&target, &cascade_cfg))
    } else {
        run_cascade(&target, &cascade_cfg)
    };

    let payload = if out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2 {
        let reason = out
            .abstain_reason
            .clone()
            .unwrap_or_else(|| "cascade abstained".to_string());
        encode_v2_abstain(&reason, &out.diagnostics).map_err(|e| io::Error::other(e))?
    } else {
        let dim = target.dim();
        encode_v2_non_abstain(&out, dim).map_err(|e| io::Error::other(e))?
    };

    fs::write(&out_path, &payload)?;
    let sidecar = PathBuf::from(format!("{}.json", out_path.display()));
    let pretty = serde_json::to_string_pretty(&out.diagnostics)?;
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

    let res: Result<(), Box<dyn std::error::Error>> = if args.shell_audit {
        let arm = args.shell_arm.as_deref().unwrap_or("");
        let seed = args.shell_seed.unwrap_or(0);
        let dim = args.shell_dim.unwrap_or(0);
        run_shell_audit(arm, seed, dim)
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

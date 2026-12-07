//! Dedicated `numenomics-stan-worker` helper binary for process-isolated evaluation
//! of non-`STAN_THREADS` `BridgeStan` shared libraries.

use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use numenomics_stan::abi::{BridgeStanError, BridgeStanLibrary, BridgeStanModel};
use numenomics_stan::sha256::sha256_file_hex;
use numenomics_stan::worker::{
    BinaryCursor, WORKER_PROTOCOL_VERSION, WorkerError, WorkerHandshakeRequest,
    WorkerHandshakeResponse, WorkerRequest, WorkerResponse, begin_binary_frame,
    compute_data_json_sha256, compute_param_names_hash, finish_and_write_binary_frame,
    push_f64_slice, push_str, read_binary_frame, wire_op,
};

struct ActiveModel {
    model: BridgeStanModel,
    propto: bool,
    jacobian: bool,
}

struct WorkerScratch {
    theta: Vec<f64>,
    v: Vec<f64>,
    grad: Vec<f64>,
    hess: Vec<f64>,
    out: Vec<f64>,
}

impl WorkerScratch {
    fn new(dim: usize) -> Self {
        Self {
            theta: Vec::with_capacity(dim),
            v: Vec::with_capacity(dim),
            grad: vec![0.0_f64; dim],
            hess: Vec::new(),
            out: Vec::with_capacity(dim),
        }
    }
}

fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

fn encode_eval_error(tx_buf: &mut Vec<u8>, err: BridgeStanError) -> Result<(), WorkerError> {
    match err {
        BridgeStanError::EvaluationFailed(message) => {
            begin_binary_frame(tx_buf, wire_op::RESP_DOMAIN_ERROR);
            push_str(tx_buf, &message)
        }
        other => {
            begin_binary_frame(tx_buf, wire_op::RESP_ERROR);
            push_str(tx_buf, &other.to_string())
        }
    }
}

fn encode_protocol_error(tx_buf: &mut Vec<u8>, message: &str) -> Result<(), WorkerError> {
    begin_binary_frame(tx_buf, wire_op::RESP_ERROR);
    push_str(tx_buf, message)
}

fn encode_scalar_lp_outcome(tx_buf: &mut Vec<u8>, lp: f64) -> Result<(), WorkerError> {
    if lp.is_finite() {
        tx_buf.push(wire_op::OUTCOME_FINITE);
        tx_buf.extend_from_slice(&lp.to_le_bytes());
        Ok(())
    } else if lp == f64::NEG_INFINITY {
        tx_buf.push(wire_op::OUTCOME_OUTSIDE_SUPPORT);
        Ok(())
    } else {
        tx_buf.push(wire_op::OUTCOME_NON_FINITE);
        push_str(
            tx_buf,
            &format!("log_density returned non-finite value {lp}"),
        )
    }
}

fn handle_handshake(
    req: &WorkerHandshakeRequest,
) -> Result<(ActiveModel, WorkerHandshakeResponse), String> {
    let path = Path::new(&req.library_path);
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let library_sha256 = sha256_file_hex(&canonical)
        .map_err(|e| format!("failed to hash library {}: {e}", canonical.display()))?;
    let data_json_sha256 = compute_data_json_sha256(req.data_json.as_deref())
        .map_err(|e| format!("failed to hash data_json: {e}"))?;

    let lib = BridgeStanLibrary::open(&canonical)
        .map_err(|e| format!("failed to open BridgeStan library: {e}"))?;
    let abi_version = lib.abi_version();
    let model = BridgeStanModel::new(&lib, req.data_json.as_deref(), req.model_construction_seed)
        .map_err(|e| format!("failed to construct BridgeStan model: {e}"))?;

    let param_unc_names = model.param_unc_names().to_vec();
    let param_names_hash = compute_param_names_hash(&param_unc_names);
    let ack = WorkerHandshakeResponse {
        protocol_version: WORKER_PROTOCOL_VERSION,
        library_path: canonical.to_string_lossy().into_owned(),
        library_sha256,
        abi_version,
        data_json_sha256,
        model_construction_seed: req.model_construction_seed,
        unc_dim: model.unc_dim(),
        constrained_dim: model.constrained_dim(),
        param_names_hash,
        propto: req.propto,
        jacobian: req.jacobian,
        build_flags: model.build_flags().clone(),
        model_name: model.model_name().to_owned(),
        param_unc_names,
    };

    Ok((
        ActiveModel {
            model,
            propto: req.propto,
            jacobian: req.jacobian,
        },
        ack,
    ))
}

fn write_json_response<W: Write>(out: &mut BufWriter<W>, resp: &WorkerResponse) -> io::Result<()> {
    serde_json::to_writer(&mut *out, resp).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

/// Duplicate fd 1 (`stdout`) as the dedicated protocol stream and redirect
/// fd 1 to fd 2 (`stderr`) BEFORE loading or evaluating any Stan model.
///
/// This ensures any Stan `print(...)` writing to C `stdout` goes safely to `stderr`
/// and can never corrupt protocol framing.
#[cfg(unix)]
fn claim_protocol_stdout() -> io::Result<std::fs::File> {
    use std::os::unix::io::FromRawFd;

    unsafe extern "C" {
        fn dup(oldfd: std::ffi::c_int) -> std::ffi::c_int;
        fn dup2(oldfd: std::ffi::c_int, newfd: std::ffi::c_int) -> std::ffi::c_int;
        fn close(fd: std::ffi::c_int) -> std::ffi::c_int;
    }

    // SAFETY: fd 1 (`stdout`) and fd 2 (`stderr`) are standard POSIX descriptors.
    let proto_fd = unsafe { dup(1) };
    if proto_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `proto_fd` holds the original protocol pipe; redirecting fd 1 -> fd 2
    // routes any Stan `print(...)` output to `stderr`.
    if unsafe { dup2(2, 1) } < 0 {
        let err = io::Error::last_os_error();
        // SAFETY: `proto_fd` was returned by `dup(1)` above.
        unsafe {
            close(proto_fd);
        }
        return Err(err);
    }
    // SAFETY: `proto_fd` is a valid, uniquely owned file descriptor.
    Ok(unsafe { std::fs::File::from_raw_fd(proto_fd) })
}

#[allow(clippy::too_many_lines)]
fn dispatch_binary_request(
    active: &ActiveModel,
    scratch: &mut WorkerScratch,
    payload: &[u8],
    tx_buf: &mut Vec<u8>,
) -> Result<bool, WorkerError> {
    let dim = active.model.unc_dim();
    let mut cur = BinaryCursor::new(payload);
    let op = cur.read_u8()?;

    match op {
        wire_op::REQ_SHUTDOWN => {
            begin_binary_frame(tx_buf, wire_op::RESP_SHUTDOWN_ACK);
            return Ok(true);
        }
        wire_op::REQ_LOG_DENSITY => {
            cur.read_f64_into(&mut scratch.theta)?;
            match active
                .model
                .log_density(&scratch.theta, active.propto, active.jacobian)
            {
                Ok(lp) => {
                    begin_binary_frame(tx_buf, wire_op::RESP_LOG_DENSITY);
                    encode_scalar_lp_outcome(tx_buf, lp)?;
                }
                Err(e) => encode_eval_error(tx_buf, e)?,
            }
        }
        wire_op::REQ_LOG_DENSITY_GRAD => {
            cur.read_f64_into(&mut scratch.theta)?;
            scratch.grad.resize(dim, 0.0);
            match active.model.log_density_gradient(
                &scratch.theta,
                active.propto,
                active.jacobian,
                &mut scratch.grad,
            ) {
                Ok(lp) => {
                    begin_binary_frame(tx_buf, wire_op::RESP_LOG_DENSITY_GRAD);
                    if lp.is_finite() {
                        if all_finite(&scratch.grad) {
                            tx_buf.push(wire_op::OUTCOME_FINITE);
                            tx_buf.extend_from_slice(&lp.to_le_bytes());
                            push_f64_slice(tx_buf, &scratch.grad)?;
                        } else {
                            tx_buf.push(wire_op::OUTCOME_NON_FINITE);
                            push_str(tx_buf, "gradient contains non-finite values")?;
                        }
                    } else if lp == f64::NEG_INFINITY {
                        tx_buf.push(wire_op::OUTCOME_OUTSIDE_SUPPORT);
                    } else {
                        tx_buf.push(wire_op::OUTCOME_NON_FINITE);
                        push_str(
                            tx_buf,
                            &format!("log_density returned non-finite value {lp}"),
                        )?;
                    }
                }
                Err(e) => encode_eval_error(tx_buf, e)?,
            }
        }
        wire_op::REQ_LOG_DENSITY_HESSIAN => {
            cur.read_f64_into(&mut scratch.theta)?;
            scratch.grad.resize(dim, 0.0);
            scratch.hess.resize(dim.saturating_mul(dim), 0.0);
            match active.model.log_density_hessian(
                &scratch.theta,
                active.propto,
                active.jacobian,
                &mut scratch.grad,
                &mut scratch.hess,
            ) {
                Ok(lp) => {
                    begin_binary_frame(tx_buf, wire_op::RESP_LOG_DENSITY_HESSIAN);
                    if lp.is_finite() {
                        if all_finite(&scratch.grad) && all_finite(&scratch.hess) {
                            tx_buf.push(wire_op::OUTCOME_FINITE);
                            tx_buf.extend_from_slice(&lp.to_le_bytes());
                            push_f64_slice(tx_buf, &scratch.grad)?;
                            push_f64_slice(tx_buf, &scratch.hess)?;
                        } else {
                            tx_buf.push(wire_op::OUTCOME_NON_FINITE);
                            push_str(tx_buf, "gradient or hessian contains non-finite values")?;
                        }
                    } else if lp == f64::NEG_INFINITY {
                        tx_buf.push(wire_op::OUTCOME_OUTSIDE_SUPPORT);
                    } else {
                        tx_buf.push(wire_op::OUTCOME_NON_FINITE);
                        push_str(
                            tx_buf,
                            &format!("log_density returned non-finite value {lp}"),
                        )?;
                    }
                }
                Err(e) => encode_eval_error(tx_buf, e)?,
            }
        }
        wire_op::REQ_LOG_DENSITY_HVP => {
            cur.read_f64_into(&mut scratch.theta)?;
            cur.read_f64_into(&mut scratch.v)?;
            scratch.grad.resize(dim, 0.0);
            match active.model.log_density_hvp(
                &scratch.theta,
                &scratch.v,
                active.propto,
                active.jacobian,
                &mut scratch.grad,
            ) {
                Ok(lp) => {
                    begin_binary_frame(tx_buf, wire_op::RESP_LOG_DENSITY_HVP);
                    if lp.is_finite() {
                        if all_finite(&scratch.grad) {
                            tx_buf.push(wire_op::OUTCOME_FINITE);
                            tx_buf.extend_from_slice(&lp.to_le_bytes());
                            push_f64_slice(tx_buf, &scratch.grad)?;
                        } else {
                            tx_buf.push(wire_op::OUTCOME_NON_FINITE);
                            push_str(tx_buf, "hvp contains non-finite values")?;
                        }
                    } else if lp == f64::NEG_INFINITY {
                        tx_buf.push(wire_op::OUTCOME_OUTSIDE_SUPPORT);
                    } else {
                        tx_buf.push(wire_op::OUTCOME_NON_FINITE);
                        push_str(
                            tx_buf,
                            &format!("log_density returned non-finite value {lp}"),
                        )?;
                    }
                }
                Err(e) => encode_eval_error(tx_buf, e)?,
            }
        }
        wire_op::REQ_LOG_DENSITY_BATCH => {
            let n_states_u32 = cur.read_u32()?;
            let n_states = usize::try_from(n_states_u32)
                .map_err(|_| WorkerError::RemoteError("batch n_states overflow".to_owned()))?;
            cur.read_f64_into(&mut scratch.theta)?;
            if scratch.theta.len() != n_states.saturating_mul(dim) {
                let msg = format!(
                    "batch states_flat len {} != n_states ({n_states}) * dim ({dim})",
                    scratch.theta.len()
                );
                encode_protocol_error(tx_buf, &msg)?;
                return Ok(false);
            }
            begin_binary_frame(tx_buf, wire_op::RESP_LOG_DENSITY_BATCH);
            tx_buf.extend_from_slice(&n_states_u32.to_le_bytes());
            for i in 0..n_states {
                let start = i * dim;
                let theta = &scratch.theta[start..start + dim];
                match active
                    .model
                    .log_density(theta, active.propto, active.jacobian)
                {
                    Ok(lp) => encode_scalar_lp_outcome(tx_buf, lp)?,
                    Err(e) => {
                        encode_eval_error(tx_buf, e)?;
                        return Ok(false);
                    }
                }
            }
        }
        wire_op::REQ_CONSTRAIN => {
            let flags = cur.read_u8()?;
            let gq_seed_raw = cur.read_u32()?;
            let include_tp = (flags & 1) != 0;
            let include_gq = (flags & 2) != 0;
            let gq_seed = ((flags & 4) != 0).then_some(gq_seed_raw);
            cur.read_f64_into(&mut scratch.theta)?;

            let out_len = match active.model.param_num(include_tp, include_gq) {
                Ok(n) => n,
                Err(e) => {
                    encode_eval_error(tx_buf, e)?;
                    return Ok(false);
                }
            };
            scratch.out.resize(out_len, 0.0);
            let mut rng = if include_gq {
                let Some(seed) = gq_seed else {
                    encode_protocol_error(tx_buf, "include_gq == true requires gq_seed")?;
                    return Ok(false);
                };
                match active.model.new_rng(seed) {
                    Ok(r) => Some(r),
                    Err(e) => {
                        encode_eval_error(tx_buf, e)?;
                        return Ok(false);
                    }
                }
            } else {
                None
            };
            match active.model.param_constrain(
                &scratch.theta,
                include_tp,
                include_gq,
                rng.as_mut(),
                &mut scratch.out,
            ) {
                Ok(()) => {
                    begin_binary_frame(tx_buf, wire_op::RESP_CONSTRAIN);
                    push_f64_slice(tx_buf, &scratch.out)?;
                }
                Err(e) => encode_eval_error(tx_buf, e)?,
            }
        }
        wire_op::REQ_UNCONSTRAIN => {
            cur.read_f64_into(&mut scratch.theta)?;
            scratch.out.resize(dim, 0.0);
            match active
                .model
                .param_unconstrain(&scratch.theta, &mut scratch.out)
            {
                Ok(()) => {
                    begin_binary_frame(tx_buf, wire_op::RESP_UNCONSTRAIN);
                    push_f64_slice(tx_buf, &scratch.out)?;
                }
                Err(e) => encode_eval_error(tx_buf, e)?,
            }
        }
        other => {
            encode_protocol_error(tx_buf, &format!("unknown binary request opcode {other}"))?;
        }
    }

    Ok(false)
}

fn main() -> io::Result<()> {
    #[cfg(unix)]
    let proto_out = claim_protocol_stdout()?;
    #[cfg(unix)]
    let mut writer = BufWriter::new(proto_out);

    #[cfg(not(unix))]
    let stdout = io::stdout();
    #[cfg(not(unix))]
    let mut writer = BufWriter::new(stdout.lock());

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());

    // 1. One-time JSON-lines startup handshake.
    let mut line = String::new();
    let active = loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<WorkerRequest>(trimmed) {
            Ok(WorkerRequest::Handshake(hs)) => match handle_handshake(&hs) {
                Ok((active, ack)) => {
                    write_json_response(&mut writer, &WorkerResponse::HandshakeAck(ack))?;
                    break active;
                }
                Err(message) => {
                    write_json_response(&mut writer, &WorkerResponse::Error { message })?;
                    return Ok(());
                }
            },
            Ok(WorkerRequest::Shutdown) => {
                write_json_response(&mut writer, &WorkerResponse::ShutdownAck)?;
                return Ok(());
            }
            Ok(_) => {
                write_json_response(
                    &mut writer,
                    &WorkerResponse::Error {
                        message: "worker received evaluation request before handshake".to_owned(),
                    },
                )?;
                return Ok(());
            }
            Err(e) => {
                write_json_response(
                    &mut writer,
                    &WorkerResponse::Error {
                        message: format!("invalid JSON handshake request: {e}"),
                    },
                )?;
                return Ok(());
            }
        }
    };

    // 2. Compact binary framed hot-path evaluation loop.
    let mut scratch = WorkerScratch::new(active.model.unc_dim());
    let mut rx_buf = Vec::with_capacity(256);
    let mut tx_buf = Vec::with_capacity(256);

    loop {
        match read_binary_frame(&mut reader, &mut rx_buf) {
            Ok(true) => {}
            Ok(false) | Err(WorkerError::UnexpectedEof) => break,
            Err(WorkerError::Io(e)) => return Err(e),
            Err(e) => {
                let _ = encode_protocol_error(&mut tx_buf, &e.to_string());
                let _ = finish_and_write_binary_frame(&mut writer, &mut tx_buf);
                break;
            }
        }

        let should_exit = match dispatch_binary_request(&active, &mut scratch, &rx_buf, &mut tx_buf)
        {
            Ok(exit) => exit,
            Err(e) => {
                let _ = encode_protocol_error(&mut tx_buf, &e.to_string());
                false
            }
        };

        match finish_and_write_binary_frame(&mut writer, &mut tx_buf) {
            Ok(()) => {}
            Err(WorkerError::Io(e)) => return Err(e),
            Err(e) => {
                // Non-I/O framing failure (e.g. response payload exceeded
                // MAX_BINARY_FRAME_BYTES). Send a bounded protocol error frame so
                // the parent does not hang waiting for a reply, or close the pipe
                // if emitting the error frame itself fails.
                let msg: String = e.to_string().chars().take(1024).collect();
                if encode_protocol_error(&mut tx_buf, &msg).is_err()
                    || finish_and_write_binary_frame(&mut writer, &mut tx_buf).is_err()
                {
                    break;
                }
            }
        }
        if should_exit {
            break;
        }
    }

    Ok(())
}

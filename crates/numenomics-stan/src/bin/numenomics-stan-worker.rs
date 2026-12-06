//! Dedicated `numenomics-stan-worker` helper binary for process-isolated evaluation
//! of non-`STAN_THREADS` `BridgeStan` shared libraries.

use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use numenomics_stan::abi::{BridgeStanError, BridgeStanLibrary, BridgeStanModel};
use numenomics_stan::sha256::sha256_file_hex;
use numenomics_stan::worker::{
    WORKER_PROTOCOL_VERSION, WireEvalOutcome, WorkerHandshakeRequest, WorkerHandshakeResponse,
    WorkerRequest, WorkerResponse, compute_data_json_sha256, compute_param_names_hash,
    decode_f64_bits, encode_f64_bits,
};

struct ActiveModel {
    model: BridgeStanModel,
    propto: bool,
    jacobian: bool,
}

fn classify_lp(lp: f64) -> WireEvalOutcome<u64> {
    if lp.is_finite() {
        WireEvalOutcome::Finite(lp.to_bits())
    } else if lp == f64::NEG_INFINITY {
        WireEvalOutcome::OutsideSupport
    } else {
        WireEvalOutcome::NonFiniteOutput {
            detail: format!("log_density returned non-finite value {lp}"),
        }
    }
}

fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

fn map_eval_error(err: BridgeStanError) -> WorkerResponse {
    match err {
        BridgeStanError::EvaluationFailed(message) => WorkerResponse::DomainError { message },
        other => WorkerResponse::Error {
            message: other.to_string(),
        },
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

fn write_response<W: Write>(out: &mut BufWriter<W>, resp: &WorkerResponse) -> io::Result<()> {
    serde_json::to_writer(&mut *out, resp).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

/// Duplicate fd 1 (`stdout`) as the dedicated JSON-lines protocol stream and redirect
/// fd 1 to fd 2 (`stderr`) BEFORE loading or evaluating any Stan model.
///
/// This ensures any Stan `print(...)` writing to C `stdout` goes safely to `stderr`
/// and can never corrupt JSON-lines protocol framing.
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

fn handle_request(state: &mut Option<ActiveModel>, req: WorkerRequest) -> (WorkerResponse, bool) {
    match req {
        WorkerRequest::Handshake(hs) => match handle_handshake(&hs) {
            Ok((active, ack)) => {
                *state = Some(active);
                (WorkerResponse::HandshakeAck(ack), false)
            }
            Err(message) => (WorkerResponse::Error { message }, false),
        },
        WorkerRequest::Shutdown => (WorkerResponse::ShutdownAck, true),
        other => {
            let Some(active) = state.as_ref() else {
                return (
                    WorkerResponse::Error {
                        message: "worker received evaluation request before handshake".to_owned(),
                    },
                    false,
                );
            };
            let resp = dispatch_eval(active, other);
            (resp, false)
        }
    }
}

#[allow(clippy::too_many_lines)]
fn dispatch_eval(active: &ActiveModel, req: WorkerRequest) -> WorkerResponse {
    let dim = active.model.unc_dim();
    match req {
        WorkerRequest::LogDensity { theta_bits } => {
            let theta = decode_f64_bits(&theta_bits);
            match active.model.log_density(&theta, active.propto, active.jacobian) {
                Ok(lp) => WorkerResponse::LogDensity(classify_lp(lp)),
                Err(e) => map_eval_error(e),
            }
        }
        WorkerRequest::LogDensityGrad { theta_bits } => {
            let theta = decode_f64_bits(&theta_bits);
            let mut grad = vec![0.0_f64; dim];
            match active
                .model
                .log_density_gradient(&theta, active.propto, active.jacobian, &mut grad)
            {
                Ok(lp) => match classify_lp(lp) {
                    WireEvalOutcome::Finite(v) => {
                        if all_finite(&grad) {
                            WorkerResponse::LogDensityGrad(WireEvalOutcome::Finite((
                                v,
                                encode_f64_bits(&grad),
                            )))
                        } else {
                            WorkerResponse::LogDensityGrad(WireEvalOutcome::NonFiniteOutput {
                                detail: "gradient contains non-finite values".to_owned(),
                            })
                        }
                    }
                    WireEvalOutcome::OutsideSupport => {
                        WorkerResponse::LogDensityGrad(WireEvalOutcome::OutsideSupport)
                    }
                    WireEvalOutcome::NonFiniteOutput { detail } => {
                        WorkerResponse::LogDensityGrad(WireEvalOutcome::NonFiniteOutput { detail })
                    }
                },
                Err(e) => map_eval_error(e),
            }
        }
        WorkerRequest::LogDensityHessian { theta_bits } => {
            let theta = decode_f64_bits(&theta_bits);
            let mut grad = vec![0.0_f64; dim];
            let mut hess = vec![0.0_f64; dim.saturating_mul(dim)];
            match active.model.log_density_hessian(
                &theta,
                active.propto,
                active.jacobian,
                &mut grad,
                &mut hess,
            ) {
                Ok(lp) => match classify_lp(lp) {
                    WireEvalOutcome::Finite(v) => {
                        if all_finite(&grad) && all_finite(&hess) {
                            WorkerResponse::LogDensityHessian(WireEvalOutcome::Finite((
                                v,
                                encode_f64_bits(&grad),
                                encode_f64_bits(&hess),
                            )))
                        } else {
                            WorkerResponse::LogDensityHessian(WireEvalOutcome::NonFiniteOutput {
                                detail: "gradient or hessian contains non-finite values".to_owned(),
                            })
                        }
                    }
                    WireEvalOutcome::OutsideSupport => {
                        WorkerResponse::LogDensityHessian(WireEvalOutcome::OutsideSupport)
                    }
                    WireEvalOutcome::NonFiniteOutput { detail } => {
                        WorkerResponse::LogDensityHessian(WireEvalOutcome::NonFiniteOutput {
                            detail,
                        })
                    }
                },
                Err(e) => map_eval_error(e),
            }
        }
        WorkerRequest::LogDensityHvp { theta_bits, v_bits } => {
            let theta = decode_f64_bits(&theta_bits);
            let v = decode_f64_bits(&v_bits);
            let mut hvp = vec![0.0_f64; dim];
            match active
                .model
                .log_density_hvp(&theta, &v, active.propto, active.jacobian, &mut hvp)
            {
                Ok(lp) => match classify_lp(lp) {
                    WireEvalOutcome::Finite(val) => {
                        if all_finite(&hvp) {
                            WorkerResponse::LogDensityHvp(WireEvalOutcome::Finite((
                                val,
                                encode_f64_bits(&hvp),
                            )))
                        } else {
                            WorkerResponse::LogDensityHvp(WireEvalOutcome::NonFiniteOutput {
                                detail: "hvp contains non-finite values".to_owned(),
                            })
                        }
                    }
                    WireEvalOutcome::OutsideSupport => {
                        WorkerResponse::LogDensityHvp(WireEvalOutcome::OutsideSupport)
                    }
                    WireEvalOutcome::NonFiniteOutput { detail } => {
                        WorkerResponse::LogDensityHvp(WireEvalOutcome::NonFiniteOutput { detail })
                    }
                },
                Err(e) => map_eval_error(e),
            }
        }
        WorkerRequest::LogDensityBatch {
            states_flat_bits,
            n_states,
        } => {
            let states_flat = decode_f64_bits(&states_flat_bits);
            if states_flat.len() != n_states.saturating_mul(dim) {
                return WorkerResponse::Error {
                    message: format!(
                        "batch states_flat len {} != n_states ({n_states}) * dim ({dim})",
                        states_flat.len()
                    ),
                };
            }
            let mut outcomes = Vec::with_capacity(n_states);
            for i in 0..n_states {
                let start = i * dim;
                let theta = &states_flat[start..start + dim];
                match active
                    .model
                    .log_density(theta, active.propto, active.jacobian)
                {
                    Ok(lp) => outcomes.push(classify_lp(lp)),
                    Err(e) => return map_eval_error(e),
                }
            }
            WorkerResponse::LogDensityBatch(outcomes)
        }
        WorkerRequest::Constrain {
            theta_unc_bits,
            include_tp,
            include_gq,
            gq_seed,
        } => {
            let theta_unc = decode_f64_bits(&theta_unc_bits);
            let out_len = match active.model.param_num(include_tp, include_gq) {
                Ok(n) => n,
                Err(e) => return map_eval_error(e),
            };
            let mut out = vec![0.0_f64; out_len];
            let mut rng = if include_gq {
                let Some(seed) = gq_seed else {
                    return WorkerResponse::Error {
                        message: "include_gq == true requires gq_seed".to_owned(),
                    };
                };
                match active.model.new_rng(seed) {
                    Ok(r) => Some(r),
                    Err(e) => return map_eval_error(e),
                }
            } else {
                None
            };
            match active.model.param_constrain(
                &theta_unc,
                include_tp,
                include_gq,
                rng.as_mut(),
                &mut out,
            ) {
                Ok(()) => WorkerResponse::Constrain(encode_f64_bits(&out)),
                Err(e) => map_eval_error(e),
            }
        }
        WorkerRequest::Unconstrain { theta_bits } => {
            let theta = decode_f64_bits(&theta_bits);
            let mut out = vec![0.0_f64; dim];
            match active.model.param_unconstrain(&theta, &mut out) {
                Ok(()) => WorkerResponse::Unconstrain(encode_f64_bits(&out)),
                Err(e) => map_eval_error(e),
            }
        }
        WorkerRequest::Handshake(_) | WorkerRequest::Shutdown => WorkerResponse::Error {
            message: "unreachable control request in dispatch_eval".to_owned(),
        },
    }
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

    let mut state: Option<ActiveModel> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (resp, should_exit) = match serde_json::from_str::<WorkerRequest>(trimmed) {
            Ok(req) => handle_request(&mut state, req),
            Err(e) => (
                WorkerResponse::Error {
                    message: format!("invalid JSON request: {e}"),
                },
                false,
            ),
        };
        write_response(&mut writer, &resp)?;
        if should_exit {
            break;
        }
    }

    Ok(())
}

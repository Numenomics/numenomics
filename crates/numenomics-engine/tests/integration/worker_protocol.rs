#![allow(
    unknown_lints,
    clippy::assert_is_empty,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::uninlined_format_args
)]

use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};

const TAG_HANDSHAKE_READY: u8 = 2;
const TAG_WORKER_CONFINED: u8 = 3;
const TAG_CMD_APPROXIMATE: u8 = 6;
const TAG_CMD_APPROXIMATE_V2: u8 = 7;
const TAG_OP_DENSITY: u8 = 10;
const TAG_OP_GRAD: u8 = 11;
const TAG_OP_DENSITY_BATCH: u8 = 14;
const TAG_OP_GRAD_BATCH: u8 = 15;
const TAG_VAL_DENSITY: u8 = 20;
const TAG_VAL_GRAD: u8 = 21;
const TAG_VAL_DENSITY_BATCH: u8 = 24;
const TAG_VAL_GRAD_BATCH: u8 = 25;
const TAG_RESP_ERR: u8 = 31;
const TAG_RESP_APPROX_BIN: u8 = 33;
const TAG_RESP_APPROX_V2_BIN: u8 = 34;

const APPROX_V2_FLAG_HAS_LOG_WEIGHTS: u32 = 1 << 0;
const APPROX_V2_FLAG_ABSTAIN: u32 = 1 << 1;
const APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON: u32 = 1 << 2;

unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
}
const F_GETFD: i32 = 1;
const F_SETFD: i32 = 2;
const FD_CLOEXEC: i32 = 1;

fn clear_cloexec(fd: i32) {
    // SAFETY: `fd` is a live Unix socket descriptor created in this test process,
    // and `fcntl` with `F_GETFD`/`F_SETFD` only reads/updates its descriptor flags.
    unsafe {
        let flags = fcntl(fd, F_GETFD, 0);
        if flags >= 0 {
            let _ = fcntl(fd, F_SETFD, flags & !FD_CLOEXEC);
        }
    }
}

fn send_frame(stream: &mut UnixStream, tag: u8, payload: &[u8]) {
    let mut hdr = [0u8; 5];
    hdr[0] = tag;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&hdr).unwrap();
    stream.write_all(payload).unwrap();
    stream.flush().unwrap();
}

fn recv_frame(stream: &mut UnixStream) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr).unwrap();
    let tag = hdr[0];
    let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut payload).unwrap();
    }
    (tag, payload)
}

fn bytes_to_f64s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn f64s_to_bytes(xs: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 8);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[derive(Clone)]
struct AnisoGaussian3 {
    mean: [f64; 3],
    inv_cov: [[f64; 3]; 3], // diagonal for simplicity but anisotropic
}

impl AnisoGaussian3 {
    fn new() -> Self {
        // diag variances: 0.5, 2.0, 0.1 => inv 2.0, 0.5, 10.0
        Self {
            mean: [1.0, -2.0, 0.5],
            inv_cov: [[2.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 10.0]],
        }
    }

    fn logp_and_grad(&self, x: &[f64]) -> (f64, [f64; 3]) {
        let mut d = [0.0; 3];
        for i in 0..3 {
            d[i] = x[i] - self.mean[i];
        }
        let mut q = 0.0;
        let mut g = [0.0; 3];
        for i in 0..3 {
            let mut v = 0.0;
            for j in 0..3 {
                v += self.inv_cov[i][j] * d[j];
            }
            q += d[i] * v;
            g[i] = -v;
        }
        (-0.5 * q, g)
    }
}

struct MockBroker {
    stream: UnixStream,
    target: AnisoGaussian3,
    pub scalar_grad_seen: bool,
    pub batch_grad_seen: bool,
    pub batch_density_seen: bool,
}

impl MockBroker {
    fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            target: AnisoGaussian3::new(),
            scalar_grad_seen: false,
            batch_grad_seen: false,
            batch_density_seen: false,
        }
    }

    fn read_handshake(&mut self) -> (u8, Vec<u8>) {
        // optional confined then ready
        let (tag, payload) = recv_frame(&mut self.stream);
        if tag == TAG_WORKER_CONFINED {
            let (tag2, payload2) = recv_frame(&mut self.stream);
            assert_eq!(tag2, TAG_HANDSHAKE_READY);
            return (tag2, payload2);
        }
        assert_eq!(tag, TAG_HANDSHAKE_READY);
        (tag, payload)
    }

    fn serve_oracle_until_response(&mut self) -> (u8, Vec<u8>) {
        loop {
            let (tag, payload) = recv_frame(&mut self.stream);
            match tag {
                TAG_OP_DENSITY => {
                    let x = bytes_to_f64s(&payload);
                    let (lp, _) = self.target.logp_and_grad(&x);
                    send_frame(&mut self.stream, TAG_VAL_DENSITY, &f64s_to_bytes(&[lp]));
                }
                TAG_OP_GRAD => {
                    let x = bytes_to_f64s(&payload);
                    let (lp, g) = self.target.logp_and_grad(&x);
                    self.scalar_grad_seen = true;
                    let mut out = vec![lp];
                    out.extend_from_slice(&g);
                    send_frame(&mut self.stream, TAG_VAL_GRAD, &f64s_to_bytes(&out));
                }
                TAG_OP_DENSITY_BATCH => {
                    let x = bytes_to_f64s(&payload);
                    let dim = 3;
                    let n = x.len() / dim;
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        let (lp, _) = self.target.logp_and_grad(&x[i * dim..(i + 1) * dim]);
                        out.push(lp);
                    }
                    self.batch_density_seen = true;
                    send_frame(
                        &mut self.stream,
                        TAG_VAL_DENSITY_BATCH,
                        &f64s_to_bytes(&out),
                    );
                }
                TAG_OP_GRAD_BATCH => {
                    let x = bytes_to_f64s(&payload);
                    let dim = 3;
                    let n = x.len() / dim;
                    let mut vals = Vec::with_capacity(n);
                    let mut grads = Vec::with_capacity(n * dim);
                    for i in 0..n {
                        let (lp, g) = self.target.logp_and_grad(&x[i * dim..(i + 1) * dim]);
                        vals.push(lp);
                        grads.extend_from_slice(&g);
                    }
                    self.batch_grad_seen = true;
                    let mut out = vals;
                    out.extend_from_slice(&grads);
                    send_frame(&mut self.stream, TAG_VAL_GRAD_BATCH, &f64s_to_bytes(&out));
                }
                TAG_RESP_APPROX_BIN | TAG_RESP_APPROX_V2_BIN | TAG_RESP_ERR => {
                    return (tag, payload);
                }
                other => panic!("unexpected tag from worker: {other}"),
            }
        }
    }
}

fn spawn_worker_with_fd(args: &[&str], broker_fd: i32) -> Child {
    let exe = env!("CARGO_BIN_EXE_numenomics-worker");
    let mut cmd = Command::new(exe);
    cmd.args(args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    let fd = broker_fd;
    // SAFETY: The `pre_exec` closure calls only async-signal-safe `fcntl` on `fd`.
    unsafe {
        cmd.pre_exec(move || {
            // ensure fd is inheritable
            let flags = fcntl(fd, F_GETFD, 0);
            if flags >= 0 {
                fcntl(fd, F_SETFD, flags & !FD_CLOEXEC);
            }
            Ok(())
        });
    }
    cmd.spawn().expect("spawn worker")
}

#[test]
fn broker_v1_sota_default_arm_3d_gaussian() {
    let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
    clear_cloexec(worker_sock.as_raw_fd());
    let fd = worker_sock.as_raw_fd();
    let mut child = spawn_worker_with_fd(&["--broker-fd", &fd.to_string(), "--dim", "3"], fd);
    drop(worker_sock);

    let mut broker = MockBroker::new(broker_sock);
    let (_tag, ready) = broker.read_handshake();
    let ready_s = String::from_utf8_lossy(&ready);
    assert!(
        ready_s.contains("\"grad_batch\""),
        "handshake should offer grad_batch: {ready_s}"
    );
    assert!(ready_s.contains("\"grad\""));

    // TAG_CMD_APPROXIMATE: <QQdQ> max_draws, max_evaluations, max_seconds, seed
    let mut cmd = [0u8; 32];
    cmd[0..8].copy_from_slice(&(200u64).to_le_bytes()); // max_draws
    cmd[8..16].copy_from_slice(&(6000u64).to_le_bytes()); // max_evaluations
    cmd[16..24].copy_from_slice(&(20.0f64).to_le_bytes()); // max_seconds
    cmd[24..32].copy_from_slice(&(42u64).to_le_bytes()); // seed
    send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE, &cmd);

    let (tag, payload) = broker.serve_oracle_until_response();
    assert_eq!(
        tag,
        TAG_RESP_APPROX_BIN,
        "expected approx bin response, got tag {tag} payload len {}",
        payload.len()
    );

    // decode <III n,dim,has_lw> + draws
    assert!(payload.len() >= 12);
    let n = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let got_dim = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    let has_lw = u32::from_le_bytes(payload[8..12].try_into().unwrap());
    assert!(n >= 2, "need at least 2 draws, got {n}");
    assert!(n <= 200);
    assert_eq!(got_dim, 3);
    assert_eq!(has_lw, 0);
    assert_eq!(payload.len(), 12 + n * 3 * 8);
    let draws = bytes_to_f64s(&payload[12..]);
    assert_eq!(draws.len(), n * 3);
    assert!(draws.iter().all(|v| v.is_finite()));

    // mean should be near [1.0, -2.0, 0.5]
    let mut mean = [0.0; 3];
    for i in 0..n {
        for j in 0..3 {
            mean[j] += draws[i * 3 + j];
        }
    }
    for j in 0..3 {
        mean[j] /= n as f64;
    }
    assert!((mean[0] - 1.0).abs() < 1.5, "mean[0] too far: {:?}", mean);
    assert!((mean[1] + 2.0).abs() < 2.0, "mean[1] too far: {:?}", mean);
    assert!((mean[2] - 0.5).abs() < 1.0, "mean[2] too far: {:?}", mean);

    assert!(
        broker.scalar_grad_seen || broker.batch_grad_seen,
        "expected some grad queries"
    );
    // batch may be seen depending on SOTA/oracle; handshake offered it.

    drop(broker);
    let status = child.wait().unwrap();
    assert!(status.success(), "worker failed: {status}");
}
#[test]
fn broker_v2_non_abstain_4chains_80draws() {
    let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
    clear_cloexec(worker_sock.as_raw_fd());
    let fd = worker_sock.as_raw_fd();
    let mut child = spawn_worker_with_fd(&["--broker-fd", &fd.to_string(), "--dim", "3"], fd);
    drop(worker_sock);

    let mut broker = MockBroker::new(broker_sock);
    let (_tag, _ready) = broker.read_handshake();

    // TAG_CMD_APPROXIMATE_V2: <QQdQII> max_draws (total across chains), max_evaluations, max_seconds, seed, n_chains, flags
    let mut cmd = [0u8; 40];
    cmd[0..8].copy_from_slice(&(320u64).to_le_bytes()); // max_draws = 4 * 80 total draws across 4 chains
    cmd[8..16].copy_from_slice(&(8000u64).to_le_bytes()); // max_evaluations
    cmd[16..24].copy_from_slice(&(30.0f64).to_le_bytes()); // max_seconds
    cmd[24..32].copy_from_slice(&(7u64).to_le_bytes()); // seed
    cmd[32..36].copy_from_slice(&(4u32).to_le_bytes()); // n_chains
    cmd[36..40].copy_from_slice(&(0u32).to_le_bytes()); // flags
    send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE_V2, &cmd);

    let (tag, payload) = broker.serve_oracle_until_response();
    assert_eq!(
        tag, TAG_RESP_APPROX_V2_BIN,
        "expected v2 bin response, got {tag}"
    );

    assert!(payload.len() >= 16);
    let n_chains = u32::from_le_bytes(payload[0..4].try_into().unwrap());
    let draws_per_chain = u32::from_le_bytes(payload[4..8].try_into().unwrap());
    let dim = u32::from_le_bytes(payload[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(payload[12..16].try_into().unwrap());
    assert_eq!(n_chains, 4);
    assert_eq!(draws_per_chain, 80);
    assert!((n_chains as u64) * (draws_per_chain as u64) <= 320);
    assert_eq!(dim, 3);
    assert_ne!(
        flags & APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON,
        0,
        "missing diagnostics flag"
    );
    assert_eq!(flags & APPROX_V2_FLAG_ABSTAIN, 0, "unexpected abstain");
    assert_eq!(
        flags & APPROX_V2_FLAG_HAS_LOG_WEIGHTS,
        0,
        "sota should not set log weights"
    );

    let draws_bytes = (n_chains as usize) * (draws_per_chain as usize) * (dim as usize) * 8;
    let min_len = 16 + draws_bytes + 4;
    assert!(
        payload.len() >= min_len,
        "payload too small: {} < {}",
        payload.len(),
        min_len
    );
    let draws = bytes_to_f64s(&payload[16..16 + draws_bytes]);
    assert_eq!(draws.len(), 4 * 80 * 3);
    assert!(draws.iter().all(|v| v.is_finite()));

    let diag_len_off = 16 + draws_bytes;
    let diag_len =
        u32::from_le_bytes(payload[diag_len_off..diag_len_off + 4].try_into().unwrap()) as usize;
    assert_eq!(payload.len(), diag_len_off + 4 + diag_len);
    let diag_json = std::str::from_utf8(&payload[diag_len_off + 4..]).expect("diagnostics utf8");
    let diag: serde_json::Value = serde_json::from_str(diag_json).expect("diagnostics json");
    assert_eq!(
        diag["cascade_version"],
        serde_json::json!("0.8.0"),
        "broker v2 must dispatch to canonical Cascade; diag: {diag_json}"
    );
    assert_eq!(
        diag["constant_hessian"],
        serde_json::json!(true),
        "diag: {diag_json}"
    );
    assert_eq!(diag["n_chains"], serde_json::json!(4));
    assert_eq!(diag["draws_per_chain"], serde_json::json!(80));

    drop(broker);
    let status = child.wait().unwrap();
    assert!(status.success(), "worker failed: {status}");
}

fn broker_abstention(version: u8, max_evaluations: u64, options: &[&str]) -> Vec<u8> {
    let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
    clear_cloexec(worker_sock.as_raw_fd());
    let fd = worker_sock.as_raw_fd();
    let fd_arg = fd.to_string();
    let mut args = vec!["--broker-fd", &fd_arg, "--dim", "3"];
    args.extend_from_slice(options);
    let mut child = spawn_worker_with_fd(&args, fd);
    drop(worker_sock);

    let mut broker = MockBroker::new(broker_sock);
    let (_tag, _ready) = broker.read_handshake();

    let mut cmd = [0u8; 40];
    cmd[0..8].copy_from_slice(&(80u64).to_le_bytes()); // max_draws
    cmd[8..16].copy_from_slice(&max_evaluations.to_le_bytes());
    cmd[16..24].copy_from_slice(&(1.0f64).to_le_bytes()); // max_seconds
    cmd[24..32].copy_from_slice(&(99u64).to_le_bytes()); // seed
    cmd[32..36].copy_from_slice(&(4u32).to_le_bytes()); // n_chains
    cmd[36..40].copy_from_slice(&(0u32).to_le_bytes());
    let (len, expected_tag) = match version {
        TAG_CMD_APPROXIMATE => (32, TAG_RESP_ERR),
        TAG_CMD_APPROXIMATE_V2 => (40, TAG_RESP_APPROX_V2_BIN),
        _ => unreachable!(),
    };
    send_frame(&mut broker.stream, version, &cmd[..len]);
    let (tag, payload) = broker.serve_oracle_until_response();
    assert_eq!(tag, expected_tag);
    drop(broker);
    let status = child.wait().unwrap();
    assert!(status.success(), "worker failed: {status}");
    payload
}

fn broker_v2_abstention(max_evaluations: u64, options: &[&str]) -> (String, serde_json::Value) {
    let payload = broker_abstention(TAG_CMD_APPROXIMATE_V2, max_evaluations, options);
    assert!(payload.len() >= 16);
    let n_chains = u32::from_le_bytes(payload[0..4].try_into().unwrap());
    let draws_per_chain = u32::from_le_bytes(payload[4..8].try_into().unwrap());
    let dim = u32::from_le_bytes(payload[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(payload[12..16].try_into().unwrap());
    assert_eq!(n_chains, 0);
    assert_eq!(draws_per_chain, 0);
    assert_eq!(dim, 0);
    assert_ne!(flags & APPROX_V2_FLAG_ABSTAIN, 0, "missing abstain flag");
    assert_ne!(
        flags & APPROX_V2_FLAG_HAS_DIAGNOSTICS_JSON,
        0,
        "missing diagnostics flag"
    );
    assert_eq!(flags & APPROX_V2_FLAG_HAS_LOG_WEIGHTS, 0);

    let reason_len = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
    assert!(reason_len > 0, "empty abstain reason");
    let reason = std::str::from_utf8(&payload[20..20 + reason_len]).expect("reason utf8");
    assert!(!reason.is_empty());

    let diag_off = 20 + reason_len;
    let diag_len = u32::from_le_bytes(payload[diag_off..diag_off + 4].try_into().unwrap()) as usize;
    let diag_json =
        std::str::from_utf8(&payload[diag_off + 4..diag_off + 4 + diag_len]).expect("diag utf8");
    let diag = serde_json::from_str(diag_json).expect("diagnostics json");
    assert_eq!(payload.len(), diag_off + 4 + diag_len);

    (reason.to_owned(), diag)
}

#[test]
fn broker_v2_honest_abstention_small_budget() {
    let (reason, _) = broker_v2_abstention(10, &[]);
    assert!(reason.contains("budget"), "{reason}");
}

#[test]
fn broker_requires_a_bound_for_the_returned_chains() {
    let config = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/require_coupled_burnin.json"
    );
    let options = ["--config", config];
    let error = broker_abstention(TAG_CMD_APPROXIMATE, 8_000, &options);
    assert!(std::str::from_utf8(&error).unwrap().contains("burn-in"));
    let (reason, diag) = broker_v2_abstention(8_000, &options);
    assert!(reason.contains("burn-in"), "{reason}");
    assert_eq!(diag["total_evals"], 0);
    assert!(diag["coupled"].is_null());
}

#[test]
fn positional_syntax_runs_cascade_and_rejects_removed_legacy_arms() {
    // Part A: removed legacy arms (`pooled`, `v03`) fail cleanly with a descriptive error
    for removed_arm in ["pooled", "v03"] {
        let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
        clear_cloexec(worker_sock.as_raw_fd());
        let fd = worker_sock.as_raw_fd();
        let mut child = spawn_worker_with_fd(&[&fd.to_string(), "3", "--arm", removed_arm], fd);
        drop(worker_sock);

        let mut broker = MockBroker::new(broker_sock);
        let (_tag, ready) = broker.read_handshake();
        let ready_s = String::from_utf8_lossy(&ready);
        assert!(ready_s.contains("\"grad\""));

        let mut cmd = [0u8; 32];
        cmd[0..8].copy_from_slice(&(64u64).to_le_bytes());
        cmd[8..16].copy_from_slice(&(2000u64).to_le_bytes());
        cmd[16..24].copy_from_slice(&(10.0f64).to_le_bytes());
        cmd[24..32].copy_from_slice(&(123u64).to_le_bytes());
        send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE, &cmd);

        let (tag, payload) = broker.serve_oracle_until_response();
        assert_eq!(
            tag, TAG_RESP_ERR,
            "removed legacy arm '{removed_arm}' should return TAG_RESP_ERR, got {tag}"
        );
        let msg = String::from_utf8_lossy(&payload);
        assert!(
            msg.contains("removed in v0.8.0"),
            "expected removal message for '{removed_arm}', got: {msg}"
        );
        drop(broker);
        let status = child.wait().unwrap();
        assert!(status.success(), "worker exited abnormally: {status}");
    }

    // Part B: positional syntax with production `--arm cascade` succeeds
    let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
    clear_cloexec(worker_sock.as_raw_fd());
    let fd = worker_sock.as_raw_fd();
    let mut child = spawn_worker_with_fd(&[&fd.to_string(), "3", "--arm", "cascade"], fd);
    drop(worker_sock);

    let mut broker = MockBroker::new(broker_sock);
    let (_tag, _ready) = broker.read_handshake();

    let mut cmd = [0u8; 32];
    cmd[0..8].copy_from_slice(&(64u64).to_le_bytes());
    cmd[8..16].copy_from_slice(&(6000u64).to_le_bytes());
    cmd[16..24].copy_from_slice(&(20.0f64).to_le_bytes());
    cmd[24..32].copy_from_slice(&(123u64).to_le_bytes());
    send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE, &cmd);

    let (tag, payload) = broker.serve_oracle_until_response();
    assert_eq!(
        tag, TAG_RESP_APPROX_BIN,
        "cascade arm should return approx bin, got {tag}"
    );
    assert!(payload.len() >= 12);
    let n = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let got_dim = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    let has_lw = u32::from_le_bytes(payload[8..12].try_into().unwrap());
    assert!(n >= 2);
    assert_eq!(got_dim, 3);
    assert_eq!(has_lw, 0);
    let draws = bytes_to_f64s(&payload[12..]);
    assert_eq!(draws.len(), n * 3);
    assert!(draws.iter().all(|v| v.is_finite()));
    drop(broker);
    let status = child.wait().unwrap();
    assert!(status.success(), "worker failed: {status}");
}

#[test]
fn broker_budget_exhausted_triggers_clean_error_frame() {
    const TAG_ERR_BUDGET: u8 = 40;

    let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
    clear_cloexec(worker_sock.as_raw_fd());
    let fd = worker_sock.as_raw_fd();
    let mut child = spawn_worker_with_fd(&["--broker-fd", &fd.to_string(), "--dim", "3"], fd);
    drop(worker_sock);

    let mut broker = MockBroker::new(broker_sock);
    let (_tag, _ready) = broker.read_handshake();

    let mut cmd = [0u8; 32];
    cmd[0..8].copy_from_slice(&(100u64).to_le_bytes());
    cmd[8..16].copy_from_slice(&(500u64).to_le_bytes());
    cmd[16..24].copy_from_slice(&(10.0f64).to_le_bytes());
    cmd[24..32].copy_from_slice(&(1u64).to_le_bytes());
    send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE, &cmd);

    // Reply with TAG_ERR_BUDGET on the very first oracle op; worker should emit TAG_RESP_ERR and exit non-zero.
    let (op_tag, _payload) = recv_frame(&mut broker.stream);
    assert!(matches!(
        op_tag,
        TAG_OP_DENSITY | TAG_OP_GRAD | TAG_OP_DENSITY_BATCH | TAG_OP_GRAD_BATCH
    ));
    send_frame(
        &mut broker.stream,
        TAG_ERR_BUDGET,
        b"evaluation budget exceeded",
    );

    let (resp_tag, resp_payload) = recv_frame(&mut broker.stream);
    assert_eq!(resp_tag, TAG_RESP_ERR);
    let reason = String::from_utf8_lossy(&resp_payload);
    assert!(
        reason.contains("budget"),
        "expected budget error reason, got: {reason}"
    );

    drop(broker);
    let status = child.wait().unwrap();
    assert!(!status.success());
}

#[test]
fn broker_and_cli_modes_enforce_unified_arm_dispatch_table() {
    // 1. Removed v0.10.0 legacy arms MUST be rejected identically on BOTH broker v1 and broker v2.
    for version in [TAG_CMD_APPROXIMATE, TAG_CMD_APPROXIMATE_V2] {
        for removed_arm in ["v05", "cascade_v05", "v0.5", "v02", "v06"] {
            let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
            clear_cloexec(worker_sock.as_raw_fd());
            let fd = worker_sock.as_raw_fd();
            let fd_str = fd.to_string();
            let mut child = spawn_worker_with_fd(
                &["--broker-fd", &fd_str, "--dim", "3", "--arm", removed_arm],
                fd,
            );
            drop(worker_sock);

            let mut broker = MockBroker::new(broker_sock);
            let (_tag, _ready) = broker.read_handshake();

            let mut cmd = [0u8; 40];
            cmd[0..8].copy_from_slice(&(64u64).to_le_bytes());
            cmd[8..16].copy_from_slice(&(2000u64).to_le_bytes());
            cmd[16..24].copy_from_slice(&(10.0f64).to_le_bytes());
            cmd[24..32].copy_from_slice(&(123u64).to_le_bytes());
            cmd[32..36].copy_from_slice(&(2u32).to_le_bytes());
            let len = if version == TAG_CMD_APPROXIMATE {
                32
            } else {
                40
            };
            send_frame(&mut broker.stream, version, &cmd[..len]);

            let (tag, payload) = broker.serve_oracle_until_response();
            assert_eq!(
                tag, TAG_RESP_ERR,
                "broker version={version} arm='{removed_arm}' must return TAG_RESP_ERR"
            );
            let msg = String::from_utf8_lossy(&payload);
            assert!(
                msg.contains("removed in v0.10.0") && msg.contains("cascade"),
                "unexpected rejection message for broker version={version} arm='{removed_arm}': {msg}"
            );
            drop(broker);
            let status = child.wait().unwrap();
            assert!(status.success(), "worker exited abnormally: {status}");
        }
    }

    // 2. Compatible arms (`cascade`, `v08`, `sota`) on broker v2 all route to the single canonical
    //    Cascade engine (`cascade_version == "0.8.0"`).
    for compat_arm in ["cascade", "v08", "sota"] {
        let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
        clear_cloexec(worker_sock.as_raw_fd());
        let fd = worker_sock.as_raw_fd();
        let fd_str = fd.to_string();
        let mut child = spawn_worker_with_fd(
            &["--broker-fd", &fd_str, "--dim", "3", "--arm", compat_arm],
            fd,
        );
        drop(worker_sock);

        let mut broker = MockBroker::new(broker_sock);
        let (_tag, _ready) = broker.read_handshake();

        let mut cmd = [0u8; 40];
        cmd[0..8].copy_from_slice(&(20u64).to_le_bytes());
        cmd[8..16].copy_from_slice(&(6000u64).to_le_bytes());
        cmd[16..24].copy_from_slice(&(20.0f64).to_le_bytes());
        cmd[24..32].copy_from_slice(&(17u64).to_le_bytes());
        cmd[32..36].copy_from_slice(&(2u32).to_le_bytes());
        send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE_V2, &cmd);

        let (tag, payload) = broker.serve_oracle_until_response();
        assert_eq!(
            tag, TAG_RESP_APPROX_V2_BIN,
            "compat arm '{compat_arm}' should succeed on broker v2"
        );
        let got_chains = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        let got_dpc = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
        let got_dim = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as usize;
        assert_eq!(got_chains, 2);
        assert_eq!(got_dpc, 10);
        assert_eq!(got_dim, 3);
        assert!(
            got_chains * got_dpc <= 20,
            "broker v2 total draws {} exceeded max_draws=20",
            got_chains * got_dpc
        );
        let draws_bytes = got_chains * got_dpc * got_dim * 8;
        let diag_off = 16 + draws_bytes;
        let diag_len =
            u32::from_le_bytes(payload[diag_off..diag_off + 4].try_into().unwrap()) as usize;
        let diag_json =
            std::str::from_utf8(&payload[diag_off + 4..diag_off + 4 + diag_len]).unwrap();
        let diag: serde_json::Value = serde_json::from_str(diag_json).unwrap();
        assert_eq!(diag["cascade_version"], serde_json::json!("0.8.0"));
        assert!(diag.get("cgtt_declined_at_stage0").is_none());

        drop(broker);
        let status = child.wait().unwrap();
        assert!(
            status.success(),
            "worker failed for arm '{compat_arm}': {status}"
        );
    }

    // 3. `--bridgestan-so`, `--num-model`, and `--stan-import` CLI modes MUST reject removed arms
    //    with the exact same v0.10.0 error before touching model loading.
    let exe = env!("CARGO_BIN_EXE_numenomics-worker");
    let cli_modes: &[&[&str]] = &[
        &[
            "--bridgestan-so",
            "/nonexistent/model.so",
            "--max-draws",
            "10",
            "--max-evals",
            "1000",
            "--out",
            "/tmp/unused_arm_check.bin",
        ],
        &[
            "--num-model",
            "/nonexistent/model.num",
            "--max-draws",
            "10",
            "--out",
            "/tmp/unused_arm_check.bin",
        ],
        &[
            "--stan-import",
            "/nonexistent/model.stan",
            "--max-draws",
            "10",
            "--out",
            "/tmp/unused_arm_check.bin",
        ],
    ];
    for base_args in cli_modes {
        for removed_arm in ["v05", "cascade_v05", "v0.5", "v02", "v06"] {
            let output = Command::new(exe)
                .args(*base_args)
                .args(["--arm", removed_arm])
                .output()
                .expect("spawn numenomics-worker");
            assert!(
                !output.status.success(),
                "CLI mode {:?} must reject removed arm '{removed_arm}'",
                base_args[0]
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("removed in v0.10.0") && stderr.contains("cascade"),
                "CLI mode {:?} arm '{removed_arm}' unexpected stderr: {stderr}",
                base_args[0]
            );
        }
    }
}

#[test]
fn broker_v2_abstains_when_max_draws_below_chain_requirement() {
    for max_draws in [0u64, 3, 4, 7] {
        let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
        clear_cloexec(worker_sock.as_raw_fd());
        let fd = worker_sock.as_raw_fd();
        let fd_str = fd.to_string();
        let mut child = spawn_worker_with_fd(&["--broker-fd", &fd_str, "--dim", "3"], fd);
        drop(worker_sock);

        let mut broker = MockBroker::new(broker_sock);
        let (_tag, _ready) = broker.read_handshake();

        let mut cmd = [0u8; 40];
        cmd[0..8].copy_from_slice(&max_draws.to_le_bytes());
        cmd[8..16].copy_from_slice(&(8000u64).to_le_bytes());
        cmd[16..24].copy_from_slice(&(10.0f64).to_le_bytes());
        cmd[24..32].copy_from_slice(&(42u64).to_le_bytes());
        cmd[32..36].copy_from_slice(&(4u32).to_le_bytes()); // n_chains = 4
        send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE_V2, &cmd);

        let (tag, payload) = broker.serve_oracle_until_response();
        assert_eq!(tag, TAG_RESP_APPROX_V2_BIN);
        assert_eq!(u32::from_le_bytes(payload[0..4].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(payload[4..8].try_into().unwrap()), 0);
        let flags = u32::from_le_bytes(payload[12..16].try_into().unwrap());
        assert_ne!(flags & APPROX_V2_FLAG_ABSTAIN, 0, "max_draws={max_draws}");
        let reason_len = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
        let reason = std::str::from_utf8(&payload[20..20 + reason_len]).unwrap();
        assert!(reason.contains("max_draws"), "{reason}");
        assert!(
            !broker.scalar_grad_seen && !broker.batch_grad_seen,
            "abstention on insufficient max_draws must spend 0 oracle calls"
        );
        drop(broker);
        let status = child.wait().unwrap();
        assert!(status.success(), "worker failed: {status}");
    }
}

#[test]
fn native_modes_enforce_require_coupled_burnin_abstention() {
    let exe = env!("CARGO_BIN_EXE_numenomics-worker");
    let config = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/require_coupled_burnin.json"
    );
    let tmp = std::env::temp_dir().join(format!(
        "worker_native_coupled_burnin_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let num_path = tmp.join("m.num");
    let stan_path = tmp.join("m.stan");
    std::fs::write(&num_path, "model m { x ~ normal(0, 1); }\n").unwrap();
    std::fs::write(
        &stan_path,
        "parameters { real x; } model { x ~ std_normal(); }\n",
    )
    .unwrap();

    for (flag, model_path, tag) in [
        ("--num-model", &num_path, "num"),
        ("--stan-import", &stan_path, "stan"),
    ] {
        let out_bin = tmp.join(format!("out_{tag}.bin"));
        let output = Command::new(exe)
            .args([
                flag,
                model_path.to_str().unwrap(),
                "--max-draws",
                "40",
                "--max-evals",
                "8000",
                "--config",
                config,
                "--out",
                out_bin.to_str().unwrap(),
            ])
            .output()
            .expect("spawn numenomics-worker");
        assert!(
            output.status.success(),
            "{flag} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let payload = std::fs::read(&out_bin).expect("read abstention payload");
        assert!(payload.len() >= 20);
        let flags = u32::from_le_bytes(payload[12..16].try_into().unwrap());
        assert_ne!(flags & APPROX_V2_FLAG_ABSTAIN, 0, "{flag} must abstain");
        let reason_len = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
        let reason = std::str::from_utf8(&payload[20..20 + reason_len]).unwrap();
        assert!(reason.contains("burn-in"), "{flag}: {reason}");

        let sidecar = std::fs::read_to_string(format!("{}.json", out_bin.display()))
            .expect("read sidecar json");
        let diag: serde_json::Value = serde_json::from_str(&sidecar).unwrap();
        assert_eq!(diag["total_evals"], 0);
        assert!(diag["coupled"].is_null());
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn worker_rejects_removed_enable_cgtt_true_and_accepts_false() {
    let exe = env!("CARGO_BIN_EXE_numenomics-worker");
    let tmp = std::env::temp_dir().join(format!("worker_enable_cgtt_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let cfg_true = tmp.join("cgtt_true.json");
    let cfg_false = tmp.join("cgtt_false.json");
    std::fs::write(&cfg_true, r#"{"enable_cgtt": true}"#).unwrap();
    std::fs::write(&cfg_false, r#"{"enable_cgtt": false}"#).unwrap();

    // `enable_cgtt: true` must fail cleanly on CLI modes.
    let output = Command::new(exe)
        .args([
            "--num-model",
            "/nonexistent/m.num",
            "--max-draws",
            "10",
            "--config",
            cfg_true.to_str().unwrap(),
            "--out",
            tmp.join("unused.bin").to_str().unwrap(),
        ])
        .output()
        .expect("spawn numenomics-worker");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("enable_cgtt") && stderr.contains("v0.10.0"),
        "unexpected stderr: {stderr}"
    );

    // `enable_cgtt: false` must be accepted on broker v2.
    let (broker_sock, worker_sock) = UnixStream::pair().unwrap();
    clear_cloexec(worker_sock.as_raw_fd());
    let fd = worker_sock.as_raw_fd();
    let fd_str = fd.to_string();
    let mut child = spawn_worker_with_fd(
        &[
            "--broker-fd",
            &fd_str,
            "--dim",
            "3",
            "--config",
            cfg_false.to_str().unwrap(),
        ],
        fd,
    );
    drop(worker_sock);

    let mut broker = MockBroker::new(broker_sock);
    let (_tag, _ready) = broker.read_handshake();
    let mut cmd = [0u8; 40];
    cmd[0..8].copy_from_slice(&(20u64).to_le_bytes());
    cmd[8..16].copy_from_slice(&(6000u64).to_le_bytes());
    cmd[16..24].copy_from_slice(&(20.0f64).to_le_bytes());
    cmd[24..32].copy_from_slice(&(11u64).to_le_bytes());
    cmd[32..36].copy_from_slice(&(2u32).to_le_bytes());
    send_frame(&mut broker.stream, TAG_CMD_APPROXIMATE_V2, &cmd);
    let (tag, _payload) = broker.serve_oracle_until_response();
    assert_eq!(tag, TAG_RESP_APPROX_V2_BIN);
    drop(broker);
    let status = child.wait().unwrap();
    assert!(status.success(), "worker failed: {status}");
    let _ = std::fs::remove_dir_all(&tmp);
}

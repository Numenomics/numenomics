//! End-to-end tests for Win #42 in `numenomics-worker --bridgestan-so`:
//! compiles a self-contained non-`STAN_THREADS` C mock `BridgeStan` 2.9 shared library with an
//! atomic concurrent-entry detector, pairs it with a matching Stan MIR file, and verifies:
//! - `compiled_density_active == true` on non-`STAN_THREADS` `.so`,
//! - zero concurrent FFI calls inside the `.so`,
//! - bit-identical draws across `--threads 1`, `--threads 4`, `NUMENOMICS_V06_PARALLEL_COMPILED=0`,
//!   and `{"parallel_chains": false}`,
//! - clean serial fallback when MIR is omitted or mismatches.

#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const WORKER_BIN: &str = env!("CARGO_BIN_EXE_numenomics-worker");

/// 4D hierarchical funnel in Stan MIR matching `MOCK_NONTHREADED_BS_C`:
/// `z[1] ~ normal(3.0, 1.0)`
/// `z[2..4] ~ normal(0.0, exp(0.25 * z[1]))`
const FUNNEL4_MIR: &str = r"
((input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Unassigned))
   (TargetPE (FunApp (StanLib normal_lpdf) ((Indexed (Var z) ((Single (Lit Int 1)))) (Lit Real 3.0) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib normal_lpdf)
     ((Indexed (Var z) ((Single (Lit Int 2))))
      (Lit Real 0.0)
      (FunApp (StanLib exp) ((FunApp (StanLib Times__) ((Lit Real 0.25) (Indexed (Var z) ((Single (Lit Int 1)))))))))))
   (TargetPE (FunApp (StanLib normal_lpdf)
     ((Indexed (Var z) ((Single (Lit Int 3))))
      (Lit Real 0.0)
      (FunApp (StanLib exp) ((FunApp (StanLib Times__) ((Lit Real 0.25) (Indexed (Var z) ((Single (Lit Int 1)))))))))))
   (TargetPE (FunApp (StanLib normal_lpdf)
     ((Indexed (Var z) ((Single (Lit Int 4))))
      (Lit Real 0.0)
      (FunApp (StanLib exp) ((FunApp (StanLib Times__) ((Lit Real 0.25) (Indexed (Var z) ((Single (Lit Int 1)))))))))))))
 (output_vars
  ((z <opaque> ((out_unconstrained_st (SVector AoS (Lit Int 4)))
       (out_constrained_st (SVector AoS (Lit Int 4)))
       (out_block Parameters)
       (out_trans Identity))))))
";

/// Mismatching MIR (mean -3.0 instead of +3.0) to force certification failure and black-box fallback.
const WRONG_MIR: &str = r"
((input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Unassigned))
   (TargetPE (FunApp (StanLib normal_lpdf) ((Indexed (Var z) ((Single (Lit Int 1)))) (Lit Real -3.0) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib normal_lpdf) ((Indexed (Var z) ((Single (Lit Int 2)))) (Lit Real 0.0) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib normal_lpdf) ((Indexed (Var z) ((Single (Lit Int 3)))) (Lit Real 0.0) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib normal_lpdf) ((Indexed (Var z) ((Single (Lit Int 4)))) (Lit Real 0.0) (Lit Real 1.0))))))
 (output_vars
  ((z <opaque> ((out_unconstrained_st (SVector AoS (Lit Int 4)))
       (out_constrained_st (SVector AoS (Lit Int 4)))
       (out_block Parameters)
       (out_trans Identity))))))
";

/// Self-contained `BridgeStan` 2.9 C mock library compiled with `STAN_THREADS=false` and an
/// atomic concurrent-entry detector (`g_active_ad`).
const MOCK_NONTHREADED_BS_C: &str = r#"
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>

const int bs_major_version = 2;
const int bs_minor_version = 9;
const int bs_patch_version = 0;

typedef struct bs_model { int dummy; } bs_model;
typedef struct bs_rng { uint64_t state; } bs_rng;

static _Atomic int g_active_ad = 0;

static int enter_ad(char** error_msg) {
    int prev = atomic_fetch_add(&g_active_ad, 1);
    if (prev != 0) {
        atomic_fetch_sub(&g_active_ad, 1);
        if (error_msg) {
            const char* msg = "DATA RACE: concurrent call into non-STAN_THREADS library";
            char* copy = (char*)malloc(strlen(msg) + 1);
            if (copy) strcpy(copy, msg);
            *error_msg = copy;
        }
        return -1;
    }
    for (volatile int k = 0; k < 500; ++k) {}
    return 0;
}

static void leave_ad(void) {
    atomic_fetch_sub(&g_active_ad, 1);
}

bs_model* bs_model_construct(const char* data, unsigned int seed, char** error_msg) {
    (void)data; (void)seed;
    if (enter_ad(error_msg) != 0) return NULL;
    bs_model* m = (bs_model*)malloc(sizeof(bs_model));
    if (m) m->dummy = 1;
    leave_ad();
    return m;
}

void bs_model_destruct(bs_model* m) { free(m); }
void bs_free_error_msg(char* error_msg) { free(error_msg); }
const char* bs_name(const bs_model* m) { (void)m; return "win42_nonthreaded_funnel4"; }

const char* bs_model_info(const bs_model* m) {
    (void)m;
    return
        "stan_version_major=2\n"
        "stan_version_minor=35\n"
        "STAN_THREADS=false\n"
        "BRIDGESTAN_AD_HESSIAN=false\n"
        "STAN_OPENCL=false\n";
}

int bs_param_unc_num(const bs_model* m) { (void)m; return 4; }
int bs_param_num(const bs_model* m, bool include_tp, bool include_gq) {
    (void)m; (void)include_tp; (void)include_gq;
    return 4;
}
const char* bs_param_unc_names(const bs_model* m) { (void)m; return "z.1,z.2,z.3,z.4"; }
const char* bs_param_names(const bs_model* m, bool include_tp, bool include_gq) {
    (void)m; (void)include_tp; (void)include_gq;
    return "z.1,z.2,z.3,z.4";
}

static double eval_funnel4(const double* x, double* grad) {
    /* z0 ~ normal(3, 1); z1..3 ~ normal(0, exp(0.25 * z0)) */
    const double half_log_2pi = 0.91893853320467274178;
    double d0 = x[0] - 3.0;
    double log_s = 0.25 * x[0];
    double s = exp(log_s);
    double inv_s2 = 1.0 / (s * s);
    double sum_sq = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    double lp = -0.5 * d0 * d0 - half_log_2pi
                - 3.0 * (log_s + half_log_2pi)
                - 0.5 * sum_sq * inv_s2;
    if (grad) {
        grad[0] = -d0 - 3.0 * 0.25 + 0.25 * sum_sq * inv_s2;
        grad[1] = -x[1] * inv_s2;
        grad[2] = -x[2] * inv_s2;
        grad[3] = -x[3] * inv_s2;
    }
    return lp;
}

int bs_log_density(const bs_model* m, bool propto, bool jacobian,
                   const double* theta_unc, double* lp, char** error_msg) {
    (void)m; (void)propto; (void)jacobian;
    if (enter_ad(error_msg) != 0) return -1;
    *lp = eval_funnel4(theta_unc, NULL);
    leave_ad();
    return 0;
}

int bs_log_density_gradient(const bs_model* m, bool propto, bool jacobian,
                            const double* theta_unc, double* val, double* grad,
                            char** error_msg) {
    (void)m; (void)propto; (void)jacobian;
    if (enter_ad(error_msg) != 0) return -1;
    *val = eval_funnel4(theta_unc, grad);
    leave_ad();
    return 0;
}

int bs_log_density_hessian(const bs_model* m, bool propto, bool jacobian,
                           const double* theta_unc, double* val, double* grad,
                           double* hessian, char** error_msg) {
    (void)m; (void)propto; (void)jacobian; (void)theta_unc; (void)val; (void)grad; (void)hessian;
    if (error_msg) {
        const char* msg = "hessian disabled";
        char* copy = (char*)malloc(strlen(msg) + 1);
        if (copy) strcpy(copy, msg);
        *error_msg = copy;
    }
    return -1;
}

int bs_log_density_hessian_vector_product(const bs_model* m, bool propto, bool jacobian,
                                          const double* theta_unc, const double* v,
                                          double* val, double* hvp, char** error_msg) {
    (void)m; (void)propto; (void)jacobian; (void)theta_unc; (void)v; (void)val; (void)hvp;
    if (error_msg) {
        const char* msg = "hvp disabled";
        char* copy = (char*)malloc(strlen(msg) + 1);
        if (copy) strcpy(copy, msg);
        *error_msg = copy;
    }
    return -1;
}

bs_rng* bs_rng_construct(unsigned int seed, char** error_msg) {
    (void)error_msg;
    bs_rng* r = (bs_rng*)malloc(sizeof(bs_rng));
    if (r) r->state = (uint64_t)seed + 1ULL;
    return r;
}

void bs_rng_destruct(bs_rng* rng) { free(rng); }

int bs_param_constrain(const bs_model* m, bool include_tp, bool include_gq,
                       const double* theta_unc, double* theta, bs_rng* rng,
                       char** error_msg) {
    (void)m; (void)include_tp; (void)include_gq; (void)rng;
    if (enter_ad(error_msg) != 0) return -1;
    for (int i = 0; i < 4; ++i) theta[i] = theta_unc[i];
    leave_ad();
    return 0;
}

int bs_param_unconstrain(const bs_model* m, const double* theta,
                         double* theta_unc, char** error_msg) {
    (void)m;
    if (enter_ad(error_msg) != 0) return -1;
    for (int i = 0; i < 4; ++i) theta_unc[i] = theta[i];
    leave_ad();
    return 0;
}
"#;

struct Fixture {
    dir: PathBuf,
    so_path: PathBuf,
    mir_path: PathBuf,
    wrong_mir_path: PathBuf,
    data_path: PathBuf,
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("win42_worker_test_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let src_path = dir.join("mock_nonthreaded_bs.c");
        let so_path = dir.join("libmock_nonthreaded_bs.so");
        let mir_path = dir.join("funnel4.mir");
        let wrong_mir_path = dir.join("wrong4.mir");
        let data_path = dir.join("data.json");

        fs::write(&src_path, MOCK_NONTHREADED_BS_C).expect("write mock C source");
        fs::write(&mir_path, FUNNEL4_MIR).expect("write funnel4 MIR");
        fs::write(&wrong_mir_path, WRONG_MIR).expect("write wrong MIR");
        fs::write(&data_path, "{}").expect("write data.json");

        let status = Command::new("cc")
            .args(["-O2", "-shared", "-fPIC"])
            .arg(&src_path)
            .arg("-lm")
            .arg("-o")
            .arg(&so_path)
            .status()
            .expect("invoke cc");
        assert!(status.success(), "failed to compile mock BridgeStan .so");

        Fixture {
            dir,
            so_path,
            mir_path,
            wrong_mir_path,
            data_path,
        }
    })
}

/// Extract the exact raw draw bytes (`C * N * D * 8` bytes) from a v2 binary output file.
/// Header layout: `[n_chains: u32][draws_per_chain: u32][dim: u32][flags: u32][draws...]`
fn parse_v2_draws(path: &Path) -> (u32, u32, u32, Vec<u8>) {
    let bytes = fs::read(path).expect("read v2 output");
    assert!(bytes.len() >= 16, "truncated v2 header");
    let n_chains = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let draws_per_chain = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    assert_eq!(flags & (1 << 1), 0, "worker abstained unexpectedly");
    let draw_bytes_len = (n_chains as usize) * (draws_per_chain as usize) * (dim as usize) * 8;
    assert!(bytes.len() >= 16 + draw_bytes_len, "truncated v2 draws");
    (
        n_chains,
        draws_per_chain,
        dim,
        bytes[16..16 + draw_bytes_len].to_vec(),
    )
}

fn read_sidecar_json(out_path: &Path) -> serde_json::Value {
    let sidecar = PathBuf::from(format!("{}.json", out_path.display()));
    let text = fs::read_to_string(&sidecar).expect("read sidecar json");
    serde_json::from_str(&text).expect("parse sidecar json")
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    f: &Fixture,
    tag: &str,
    mir: Option<&Path>,
    threads: Option<usize>,
    config_json: Option<&str>,
    env_overrides: &[(&str, &str)],
) -> (Vec<u8>, serde_json::Value) {
    let out_path = f.dir.join(format!("out_{tag}.bin"));
    let mut cmd = Command::new(WORKER_BIN);
    cmd.arg("--bridgestan-so")
        .arg(&f.so_path)
        .arg("--data")
        .arg(&f.data_path)
        .arg("--max-draws")
        .arg("40")
        .arg("--max-evals")
        .arg("0")
        .arg("--n-chains")
        .arg("4")
        .arg("--seed")
        .arg("2026")
        .arg("--out")
        .arg(&out_path);
    if let Some(m) = mir {
        cmd.arg("--mir-file").arg(m);
    }
    if let Some(t) = threads {
        cmd.arg("--threads").arg(t.to_string());
    }
    if let Some(cfg_text) = config_json {
        let cfg_path = f.dir.join(format!("cfg_{tag}.json"));
        fs::write(&cfg_path, cfg_text).expect("write config json");
        cmd.arg("--config").arg(&cfg_path);
    }
    cmd.env_remove("NUMENOMICS_CASCADE_PARALLEL_COMPILED");
    cmd.env_remove("NUMENOMICS_CASCADE_COMPILED");
    cmd.env_remove("NUMENOMICS_CASCADE_WHITEBOX");
    cmd.env_remove("NUMENOMICS_V06_PARALLEL_COMPILED");
    cmd.env_remove("NUMENOMICS_V06_COMPILED");
    cmd.env_remove("NUMENOMICS_V06_WHITEBOX");
    for &(k, v) in env_overrides {
        cmd.env(k, v);
    }
    let output = cmd.output().expect("spawn numenomics-worker");
    assert!(
        output.status.success(),
        "numenomics-worker ({tag}) failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (c, n, d, draws) = parse_v2_draws(&out_path);
    assert_eq!((c, n, d), (4, 40, 4));
    let diag = read_sidecar_json(&out_path);
    (draws, diag)
}

#[test]
fn nonthreaded_bridgestan_worker_compiled_parallel_is_bit_identical_and_respects_gates() {
    let f = fixture();

    // 1. Strictly serial baseline via `--threads 1`.
    let (draws_t1, diag_t1) = run_worker(f, "t1", Some(&f.mir_path), Some(1), None, &[]);
    assert_eq!(diag_t1["compiled_density_active"], true);

    // 2. Compiled parallel via `--threads 4` on a `STAN_THREADS=false` .so!
    let (draws_t4, diag_t4) = run_worker(f, "t4", Some(&f.mir_path), Some(4), None, &[]);
    assert_eq!(diag_t4["compiled_density_active"], true);
    assert_eq!(
        draws_t4, draws_t1,
        "--threads 4 compiled-parallel draws must be bit-identical to --threads 1"
    );
    assert_eq!(diag_t4["total_evals"], diag_t1["total_evals"]);
    assert_eq!(diag_t4["oracle_evals"], diag_t1["oracle_evals"]);
    let oracle_evals = diag_t4["oracle_evals"].as_u64().unwrap();
    let total_evals = diag_t4["total_evals"].as_u64().unwrap();
    assert!(
        oracle_evals < total_evals / 4,
        "expected compiled sampling to avoid FFI calls: oracle={oracle_evals} total={total_evals}"
    );

    // 3. Kill switch (both clean `NUMENOMICS_CASCADE_PARALLEL_COMPILED=0` and legacy
    //    `NUMENOMICS_V06_PARALLEL_COMPILED=0`) with `--threads 4`.
    for (tag, env_key) in [
        ("kill_clean", "NUMENOMICS_CASCADE_PARALLEL_COMPILED"),
        ("kill_legacy", "NUMENOMICS_V06_PARALLEL_COMPILED"),
    ] {
        let (draws_kill, diag_kill) =
            run_worker(f, tag, Some(&f.mir_path), Some(4), None, &[(env_key, "0")]);
        assert_eq!(diag_kill["compiled_density_active"], true);
        assert_eq!(draws_kill, draws_t1);
    }

    // 4. Config file `{"parallel_chains": false}` with `--threads 4`.
    let (draws_cfg_false, diag_cfg_false) = run_worker(
        f,
        "cfg_false",
        Some(&f.mir_path),
        Some(4),
        Some(r#"{"parallel_chains": false}"#),
        &[],
    );
    assert_eq!(diag_cfg_false["compiled_density_active"], true);
    assert_eq!(draws_cfg_false, draws_t1);

    // 5. Fallback without MIR (no ModelGraph) with `--threads 4`: stays strictly serial on the
    //    `STAN_THREADS=false` .so (verified by C atomic detector `g_active_ad`).
    let (_draws_no_mir, diag_no_mir) = run_worker(f, "no_mir", None, Some(4), None, &[]);
    assert_eq!(diag_no_mir["compiled_density_active"], false);

    // 6. Fallback with mismatching MIR (certification fails) with `--threads 4`: stays strictly
    //    serial on the `STAN_THREADS=false` .so.
    let (_draws_wrong, diag_wrong) =
        run_worker(f, "wrong_mir", Some(&f.wrong_mir_path), Some(4), None, &[]);
    assert_eq!(diag_wrong["compiled_density_active"], false);
}

//! Real shared-library integration tests for `numenomics-stan` and `numenomics-stan-worker`.
//!
//! Compiles tiny self-contained C mock `BridgeStan` 2.9 shared libraries at test time
//! into a temporary directory (zero dependency on `CmdStan`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};
use std::thread;

use numenomics_core::oracle::{
    BatchLogDensityEvaluator, DensityEvaluator, DensityOracle, DerivativeSource, EvalOutcome,
    ExecutionAffinity, GradEvaluator, HessianEvaluator, HvpEvaluator, LocalOracle,
    NormalizationProvenance, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PlanValidationError};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_stan::abi::{
    BridgeStanAbiVersion, BridgeStanError, BridgeStanLibrary, BridgeStanModel, parse_model_info,
};
use numenomics_stan::oracle::{
    BridgeStanConfig, BridgeStanOracle, ConstantAttestation, NonThreadedPolicy,
};
use numenomics_stan::sha256::sha256_file_hex;
use numenomics_stan::worker::{
    StanPoolConfig, WORKER_PROTOCOL_VERSION, WorkerClient, WorkerError, WorkerHandshakeRequest,
    compute_data_json_sha256, compute_param_names_hash, verify_handshake,
};

const WORKER_BIN: &str = env!("CARGO_BIN_EXE_numenomics-stan-worker");

/// C source for a self-contained `BridgeStan` 2.9 mock shared library.
///
/// Compile-time macros:
/// - `MOCK_MAJOR`, `MOCK_MINOR`, `MOCK_PATCH`: ABI version globals
/// - `MOCK_STAN_THREADS`: 1 (`STAN_THREADS=true`) or 0 (`STAN_THREADS=false`)
/// - `MOCK_AD_HESSIAN`: 1 (`BRIDGESTAN_AD_HESSIAN=true`) or 0 (`BRIDGESTAN_AD_HESSIAN=false`)
/// - `MOCK_CHECK_SERIALIZED`: if 1, detects concurrent entry via atomic counter to prove
///   `STAN_GLOBAL_AD_LOCK` serializes across multiple non-threaded handles.
const MOCK_BRIDGESTAN_C: &str = r#"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>

#ifndef MOCK_MAJOR
#define MOCK_MAJOR 2
#endif
#ifndef MOCK_MINOR
#define MOCK_MINOR 9
#endif
#ifndef MOCK_PATCH
#define MOCK_PATCH 0
#endif
#ifndef MOCK_STAN_THREADS
#define MOCK_STAN_THREADS 1
#endif
#ifndef MOCK_AD_HESSIAN
#define MOCK_AD_HESSIAN 1
#endif
#ifndef MOCK_CHECK_SERIALIZED
#define MOCK_CHECK_SERIALIZED 0
#endif
#ifndef MOCK_PRINT_STDOUT
#define MOCK_PRINT_STDOUT 0
#endif

const int bs_major_version = MOCK_MAJOR;
const int bs_minor_version = MOCK_MINOR;
const int bs_patch_version = MOCK_PATCH;

typedef struct bs_model {
    double td_offset[2];
    double data_scale;
} bs_model;

typedef struct bs_rng {
    uint64_t state;
} bs_rng;

#if MOCK_CHECK_SERIALIZED
static _Atomic int g_active_ad_users = 0;

static int enter_ad(char** error_msg) {
    int prev = atomic_fetch_add(&g_active_ad_users, 1);
    if (prev != 0) {
        atomic_fetch_sub(&g_active_ad_users, 1);
        if (error_msg) {
            const char* msg = "DATA RACE: concurrent entry into non-STAN_THREADS AD stack";
            char* copy = (char*)malloc(strlen(msg) + 1);
            if (copy) strcpy(copy, msg);
            *error_msg = copy;
        }
        return -1;
    }
    /* Brief busy loop to widen any race window if locking were missing. */
    for (volatile int k = 0; k < 2000; ++k) {}
    return 0;
}

static void leave_ad(void) {
    atomic_fetch_sub(&g_active_ad_users, 1);
}
#endif

static uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double u64_to_unit(uint64_t x) {
    return ((double)(x >> 11)) * (1.0 / 9007199254740992.0);
}

bs_model* bs_model_construct(const char* data, unsigned int seed, char** error_msg) {
#if MOCK_CHECK_SERIALIZED
    if (enter_ad(error_msg) != 0) return NULL;
#endif
    bs_model* m = (bs_model*)malloc(sizeof(bs_model));
    if (!m) {
        if (error_msg) {
            const char* msg = "out of memory";
            char* copy = (char*)malloc(strlen(msg) + 1);
            if (copy) strcpy(copy, msg);
            *error_msg = copy;
        }
#if MOCK_CHECK_SERIALIZED
        leave_ad();
#endif
        return NULL;
    }
    /* Deterministic random transformed data derived strictly from `seed`. */
    uint64_t st = ((uint64_t)seed) ^ 0x123456789abcdef0ULL;
    m->td_offset[0] = (u64_to_unit(splitmix64(&st)) - 0.5) * 4.0;
    m->td_offset[1] = (u64_to_unit(splitmix64(&st)) - 0.5) * 4.0;
    m->data_scale = (data && strstr(data, "\"scale\":2")) ? 2.0 : 1.0;
#if MOCK_CHECK_SERIALIZED
    leave_ad();
#endif
    return m;
}

void bs_model_destruct(bs_model* m) {
    free(m);
}

void bs_free_error_msg(char* error_msg) {
    free(error_msg);
}

const char* bs_name(const bs_model* m) {
    (void)m;
#if MOCK_STAN_THREADS
    return "mock_threaded_ad_model";
#else
    return "mock_nonthreaded_fd_model";
#endif
}

const char* bs_model_info(const bs_model* m) {
    (void)m;
    return
        "stan_version_major=2\n"
        "stan_version_minor=35\n"
#if MOCK_STAN_THREADS
        "STAN_THREADS=true\n"
#else
        "STAN_THREADS=false\n"
#endif
#if MOCK_AD_HESSIAN
        "BRIDGESTAN_AD_HESSIAN=true\n"
#else
        "BRIDGESTAN_AD_HESSIAN=false\n"
#endif
        "STAN_OPENCL=false\n";
}

int bs_param_unc_num(const bs_model* m) {
    (void)m;
    return 2;
}

int bs_param_num(const bs_model* m, bool include_tp, bool include_gq) {
    (void)m;
    int n = 2;
    if (include_tp) n += 1;
    if (include_gq) n += 1;
    return n;
}

const char* bs_param_unc_names(const bs_model* m) {
    (void)m;
    return "mu,log_sigma";
}

const char* bs_param_names(const bs_model* m, bool include_tp, bool include_gq) {
    (void)m;
    if (include_tp && include_gq) return "mu,sigma,tp_sum,gq_draw";
    if (include_tp) return "mu,sigma,tp_sum";
    if (include_gq) return "mu,sigma,gq_draw";
    return "mu,sigma";
}

/* Target: -0.5 * scale * ((x0 - td0)^2 + 2*(x1 - td1)^2) + (jacobian ? x1 : 0) + (propto ? 0 : -log(2*pi)) */
static double eval_lp(const bs_model* m, bool propto, bool jacobian, const double* x) {
    double d0 = x[0] - m->td_offset[0];
    double d1 = x[1] - m->td_offset[1];
    double lp = -0.5 * m->data_scale * (d0 * d0 + 2.0 * d1 * d1);
    if (jacobian) lp += x[1];
    if (!propto) lp -= 1.8378770664093453; /* log(2*pi) */
    return lp;
}

int bs_log_density(const bs_model* m, bool propto, bool jacobian,
                   const double* theta_unc, double* lp, char** error_msg) {
#if MOCK_CHECK_SERIALIZED
    if (enter_ad(error_msg) != 0) return -1;
#endif
#if MOCK_PRINT_STDOUT
    printf("STAN PRINT NOISE: {invalid json framing line 1\nSTAN PRINT NOISE: line 2\n");
    fflush(stdout);
#endif
    *lp = eval_lp(m, propto, jacobian, theta_unc);
#if MOCK_CHECK_SERIALIZED
    leave_ad();
#endif
    return 0;
}

int bs_log_density_gradient(const bs_model* m, bool propto, bool jacobian,
                            const double* theta_unc, double* val, double* grad,
                            char** error_msg) {
#if MOCK_CHECK_SERIALIZED
    if (enter_ad(error_msg) != 0) return -1;
#endif
#if MOCK_PRINT_STDOUT
    printf("STAN GRAD PRINT NOISE: not json!\n");
    fflush(stdout);
#endif
    *val = eval_lp(m, propto, jacobian, theta_unc);
    grad[0] = -m->data_scale * (theta_unc[0] - m->td_offset[0]);
    grad[1] = -2.0 * m->data_scale * (theta_unc[1] - m->td_offset[1]) + (jacobian ? 1.0 : 0.0);
#if MOCK_CHECK_SERIALIZED
    leave_ad();
#endif
    return 0;
}

int bs_log_density_hessian(const bs_model* m, bool propto, bool jacobian,
                           const double* theta_unc, double* val, double* grad,
                           double* hessian, char** error_msg) {
#if MOCK_CHECK_SERIALIZED
    if (enter_ad(error_msg) != 0) return -1;
#endif
    *val = eval_lp(m, propto, jacobian, theta_unc);
    grad[0] = -m->data_scale * (theta_unc[0] - m->td_offset[0]);
    grad[1] = -2.0 * m->data_scale * (theta_unc[1] - m->td_offset[1]) + (jacobian ? 1.0 : 0.0);
    hessian[0] = -m->data_scale;
    hessian[1] = 0.0;
    hessian[2] = 0.0;
    hessian[3] = -2.0 * m->data_scale;
#if MOCK_CHECK_SERIALIZED
    leave_ad();
#endif
    return 0;
}

int bs_log_density_hessian_vector_product(const bs_model* m, bool propto, bool jacobian,
                                          const double* theta_unc, const double* v,
                                          double* val, double* hvp, char** error_msg) {
#if MOCK_CHECK_SERIALIZED
    if (enter_ad(error_msg) != 0) return -1;
#endif
    *val = eval_lp(m, propto, jacobian, theta_unc);
    hvp[0] = -m->data_scale * v[0];
    hvp[1] = -2.0 * m->data_scale * v[1];
#if MOCK_CHECK_SERIALIZED
    leave_ad();
#endif
    return 0;
}

bs_rng* bs_rng_construct(unsigned int seed, char** error_msg) {
    (void)error_msg;
    bs_rng* r = (bs_rng*)malloc(sizeof(bs_rng));
    if (r) r->state = (uint64_t)seed + 1ULL;
    return r;
}

void bs_rng_destruct(bs_rng* rng) {
    free(rng);
}

int bs_param_constrain(const bs_model* m, bool include_tp, bool include_gq,
                       const double* theta_unc, double* theta, bs_rng* rng,
                       char** error_msg) {
#if MOCK_CHECK_SERIALIZED
    if (enter_ad(error_msg) != 0) return -1;
#endif
    theta[0] = theta_unc[0];
    theta[1] = exp(theta_unc[1]);
    int idx = 2;
    if (include_tp) {
        theta[idx++] = theta[0] + theta[1] + m->td_offset[0];
    }
    if (include_gq) {
        if (!rng) {
            if (error_msg) {
                const char* msg = "rng is required for generated quantities";
                char* copy = (char*)malloc(strlen(msg) + 1);
                if (copy) strcpy(copy, msg);
                *error_msg = copy;
            }
#if MOCK_CHECK_SERIALIZED
            leave_ad();
#endif
            return -1;
        }
        theta[idx++] = u64_to_unit(splitmix64(&rng->state));
    }
#if MOCK_CHECK_SERIALIZED
    leave_ad();
#endif
    return 0;
}

int bs_param_unconstrain(const bs_model* m, const double* theta,
                         double* theta_unc, char** error_msg) {
    (void)m;
    if (theta[1] <= 0.0) {
        if (error_msg) {
            const char* msg = "sigma must be positive";
            char* copy = (char*)malloc(strlen(msg) + 1);
            if (copy) strcpy(copy, msg);
            *error_msg = copy;
        }
        return -1;
    }
    theta_unc[0] = theta[0];
    theta_unc[1] = log(theta[1]);
    return 0;
}
"#;

struct MockLibs {
    _dir: PathBuf,
    threaded_ad: PathBuf,
    nonthreaded_fd: PathBuf,
    nonthreaded_noisy_stdout: PathBuf,
    bad_abi: PathBuf,
}

fn mock_libs() -> &'static MockLibs {
    static LIBS: OnceLock<MockLibs> = OnceLock::new();
    LIBS.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("numenomics_stan_mock_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir for mock BridgeStan libs");
        let src_path = dir.join("mock_bridgestan.c");
        std::fs::write(&src_path, MOCK_BRIDGESTAN_C).expect("write mock C source");

        let ext = std::env::consts::DLL_EXTENSION;
        let threaded_ad = dir.join(format!("libmock_threaded_ad.{ext}"));
        let nonthreaded_fd = dir.join(format!("libmock_nonthreaded_fd.{ext}"));
        let nonthreaded_noisy_stdout = dir.join(format!("libmock_nonthreaded_noisy_stdout.{ext}"));
        let bad_abi = dir.join(format!("libmock_bad_abi.{ext}"));

        compile_mock(
            &src_path,
            &threaded_ad,
            &[
                "-DMOCK_MAJOR=2",
                "-DMOCK_MINOR=9",
                "-DMOCK_PATCH=0",
                "-DMOCK_STAN_THREADS=1",
                "-DMOCK_AD_HESSIAN=1",
                "-DMOCK_CHECK_SERIALIZED=0",
            ],
        );
        compile_mock(
            &src_path,
            &nonthreaded_fd,
            &[
                "-DMOCK_MAJOR=2",
                "-DMOCK_MINOR=9",
                "-DMOCK_PATCH=0",
                "-DMOCK_STAN_THREADS=0",
                "-DMOCK_AD_HESSIAN=0",
                "-DMOCK_CHECK_SERIALIZED=1",
            ],
        );
        compile_mock(
            &src_path,
            &nonthreaded_noisy_stdout,
            &[
                "-DMOCK_MAJOR=2",
                "-DMOCK_MINOR=9",
                "-DMOCK_PATCH=0",
                "-DMOCK_STAN_THREADS=0",
                "-DMOCK_AD_HESSIAN=0",
                "-DMOCK_CHECK_SERIALIZED=0",
                "-DMOCK_PRINT_STDOUT=1",
            ],
        );
        compile_mock(
            &src_path,
            &bad_abi,
            &[
                "-DMOCK_MAJOR=1",
                "-DMOCK_MINOR=0",
                "-DMOCK_PATCH=0",
                "-DMOCK_STAN_THREADS=1",
                "-DMOCK_AD_HESSIAN=1",
                "-DMOCK_CHECK_SERIALIZED=0",
            ],
        );

        MockLibs {
            _dir: dir,
            threaded_ad,
            nonthreaded_fd,
            nonthreaded_noisy_stdout,
            bad_abi,
        }
    })
}

fn compile_mock(src: &Path, out: &Path, defines: &[&str]) {
    let compilers: &[&str] = if cfg!(windows) {
        &["gcc", "clang", "cc"]
    } else {
        &["cc", "gcc", "clang"]
    };
    let mut last_err = None;
    for compiler in compilers {
        let mut cmd = Command::new(compiler);
        cmd.arg("-shared").arg("-O2");
        if !cfg!(windows) {
            cmd.arg("-fPIC");
        } else if *compiler == "gcc" {
            cmd.arg("-Wl,--export-all-symbols");
        }
        cmd.args(defines).arg(src).arg("-o").arg(out);
        if !cfg!(windows) {
            cmd.arg("-lm");
        }
        match cmd.status() {
            Ok(status) => {
                assert!(
                    status.success(),
                    "failed to compile mock BridgeStan shared library {} with `{compiler}`",
                    out.display()
                );
                return;
            }
            Err(err) => last_err = Some((compiler, err)),
        }
    }
    panic!(
        "failed to invoke any C compiler ({compilers:?}) to build {}: {last_err:?}",
        out.display()
    );
}

#[test]
fn parse_model_info_strict_key_value_exhaustive() {
    // 1. Both true
    let info_both_true = "\
        stan_version_major=2\n\
        STAN_THREADS=true\n\
        BRIDGESTAN_AD_HESSIAN=true\n\
    ";
    let flags = parse_model_info(info_both_true);
    assert!(flags.stan_threads);
    assert!(flags.ad_hessian);
    assert_eq!(flags.hessian_source, DerivativeSource::ExactAd);

    // 2. Both explicitly false (BridgeStan 2.9 emits `BRIDGESTAN_AD_HESSIAN=false`!)
    // A buggy substring check for "BRIDGESTAN_AD_HESSIAN" would misclassify this as ExactAd.
    let info_both_false = "\
        STAN_THREADS=false\r\n\
        BRIDGESTAN_AD_HESSIAN=false\r\n\
    ";
    let flags = parse_model_info(info_both_false);
    assert!(!flags.stan_threads);
    assert!(!flags.ad_hessian);
    assert_eq!(flags.hessian_source, DerivativeSource::FiniteDifference);

    // 3. STAN_THREADS=true, BRIDGESTAN_AD_HESSIAN=false
    let info_mixed = "  STAN_THREADS = true  \n  BRIDGESTAN_AD_HESSIAN = false  \n";
    let flags = parse_model_info(info_mixed);
    assert!(flags.stan_threads);
    assert!(!flags.ad_hessian);
    assert_eq!(flags.hessian_source, DerivativeSource::FiniteDifference);

    // 4. STAN_THREADS=false, BRIDGESTAN_AD_HESSIAN=true
    let info_rev = "STAN_THREADS=false\nBRIDGESTAN_AD_HESSIAN=true\n";
    let flags = parse_model_info(info_rev);
    assert!(!flags.stan_threads);
    assert!(flags.ad_hessian);
    assert_eq!(flags.hessian_source, DerivativeSource::ExactAd);

    // 5. Substring traps and absent keys
    let info_traps = "\
        # BRIDGESTAN_AD_HESSIAN=true\n\
        MY_STAN_THREADS=true\n\
        BRIDGESTAN_AD_HESSIAN=true_ish\n\
        STAN_THREADS=1\n\
    ";
    let flags = parse_model_info(info_traps);
    assert!(!flags.stan_threads);
    assert!(!flags.ad_hessian);
    assert_eq!(flags.hessian_source, DerivativeSource::FiniteDifference);
}

#[test]
fn abi_version_mismatch_is_rejected_fast() {
    let libs = mock_libs();
    let err = BridgeStanLibrary::open(&libs.bad_abi).expect_err("ABI 1.0.0 must be rejected");
    match err {
        BridgeStanError::IncompatibleAbiVersion { actual } => {
            assert_eq!(
                actual,
                BridgeStanAbiVersion {
                    major: 1,
                    minor: 0,
                    patch: 0
                }
            );
        }
        other => panic!("expected IncompatibleAbiVersion, got {other:?}"),
    }
}

#[test]
fn threaded_ad_in_process_concurrent_eval() {
    let libs = mock_libs();
    let cfg = BridgeStanConfig::new(&libs.threaded_ad)
        .with_model_construction_seed(777)
        .with_gq_seed(999)
        .with_propto(false)
        .with_jacobian(true);

    let oracle = Arc::new(BridgeStanOracle::open(cfg).expect("open threaded AD mock"));
    assert!(!oracle.is_worker_pool());
    assert_eq!(
        oracle.abi_version(),
        BridgeStanAbiVersion {
            major: 2,
            minor: 9,
            patch: 0
        }
    );

    let desc = oracle.descriptor();
    assert_eq!(desc.dim, 2);
    assert_eq!(desc.affinity, ExecutionAffinity::ConcurrentWorkers);
    assert_eq!(desc.grad_source, Some(DerivativeSource::ExactAd));
    assert_eq!(desc.hessian_source, Some(DerivativeSource::ExactAd));

    // Parallel NUTS plan preparation must succeed for STAN_THREADS=true.
    let plan = InferencePlan::nuts(4, 100, 200, 42);
    let _prepared = plan
        .prepare_parallel(oracle.as_ref(), &ExecutionDevice::cpu())
        .expect("threaded BridgeStan must pass prepare_parallel");

    // Reference evaluation on main thread.
    let theta = [0.75, -0.25];
    let dir = [1.5, -0.5];
    let mut ref_eval = oracle.acquire_evaluator().expect("acquire_evaluator");
    let ref_lp = ref_eval.log_density(&theta).expect("log_density");
    let mut ref_grad = [0.0; 2];
    let ref_lp_g = ref_eval
        .log_density_grad(&theta, &mut ref_grad)
        .expect("log_density_grad");
    assert_eq!(ref_lp, ref_lp_g);

    let mut ref_hess_grad = [0.0; 2];
    let mut ref_hess = [0.0; 4];
    let ref_lp_h = ref_eval
        .log_density_hessian(&theta, &mut ref_hess_grad, &mut ref_hess)
        .expect("log_density_hessian");
    assert_eq!(ref_lp, ref_lp_h);
    assert_eq!(ref_grad, ref_hess_grad);
    assert!((ref_hess[0] - (-1.0)).abs() < 1e-12);
    assert!((ref_hess[3] - (-2.0)).abs() < 1e-12);

    let mut ref_hvp = [0.0; 2];
    let ref_lp_hvp = ref_eval
        .log_density_hvp(&theta, &dir, &mut ref_hvp)
        .expect("log_density_hvp");
    assert_eq!(ref_lp, ref_lp_hvp);
    assert!((ref_hvp[0] - (-1.5)).abs() < 1e-12);
    assert!((ref_hvp[1] - 1.0).abs() < 1e-12);

    // Constrain with TP + GQ using a Philox substream (strictly separate from model_construction_seed).
    let mut sub = Substream::new(42, PhaseDomain::StanGeneratedQuantities, 0, 0);
    let mut constrained = [0.0; 4];
    ref_eval
        .constrain(&theta, true, true, Some(&mut sub), &mut constrained)
        .expect("constrain with TP + GQ");
    assert!((constrained[0] - theta[0]).abs() < 1e-12);
    assert!((constrained[1] - theta[1].exp()).abs() < 1e-12);
    assert!(constrained[3].is_finite());

    // Roundtrip unconstrain.
    let mut unc_roundtrip = [0.0; 2];
    ref_eval
        .unconstrain(&constrained[..2], &mut unc_roundtrip)
        .expect("unconstrain");
    assert!((unc_roundtrip[0] - theta[0]).abs() < 1e-12);
    assert!((unc_roundtrip[1] - theta[1]).abs() < 1e-12);

    // Concurrent multi-thread evaluation across 4 worker threads.
    let mut handles = Vec::new();
    for t in 0..4_u32 {
        let o = Arc::clone(&oracle);
        handles.push(thread::spawn(move || {
            let mut eval = o.spawn_worker_evaluator().expect("spawn_worker_evaluator");
            for _ in 0..50 {
                let lp = eval.log_density(&theta).expect("concurrent log_density");
                assert_eq!(lp, ref_lp);
                let mut g = [0.0; 2];
                let lpg = eval
                    .log_density_grad(&theta, &mut g)
                    .expect("concurrent grad");
                assert_eq!(lpg, ref_lp);
                assert_eq!(g, ref_grad);
                let mut h = [0.0; 4];
                let mut hg = [0.0; 2];
                let lph = eval
                    .log_density_hessian(&theta, &mut hg, &mut h)
                    .expect("concurrent hessian");
                assert_eq!(lph, ref_lp);
                assert_eq!(h, ref_hess);
                let mut out_c = [0.0; 4];
                let mut s = Substream::new(42, PhaseDomain::StanGeneratedQuantities, t, 0);
                eval.constrain(&theta, true, true, Some(&mut s), &mut out_c)
                    .expect("concurrent constrain");
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }
}

#[test]
fn non_threaded_worker_pool_scalar_batch_and_restart_parity() {
    let libs = mock_libs();
    let pool_cfg = StanPoolConfig {
        worker_binary: Some(PathBuf::from(WORKER_BIN)),
        search_dirs: Vec::new(),
    };
    let seed = 2026_1206_u32;

    // 1. Open non-STAN_THREADS model in default WorkerProcessPool mode.
    let worker_oracle = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.nonthreaded_fd)
            .with_model_construction_seed(seed)
            .with_gq_seed(555)
            .with_data_json(r#"{"scale":2}"#)
            .with_propto(false)
            .with_jacobian(true)
            .with_non_threaded_policy(NonThreadedPolicy::WorkerProcessPool(pool_cfg)),
    )
    .expect("open non-threaded oracle via worker pool");

    assert!(worker_oracle.is_worker_pool());
    let desc = worker_oracle.descriptor();
    assert_eq!(desc.affinity, ExecutionAffinity::ConcurrentWorkers);
    assert_eq!(
        desc.hessian_source,
        Some(DerivativeSource::FiniteDifference)
    );

    // 2. Open reference in-process oracle (ProcessGlobalLock) with IDENTICAL model_construction_seed.
    let ref_oracle = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.nonthreaded_fd)
            .with_model_construction_seed(seed)
            .with_gq_seed(555)
            .with_data_json(r#"{"scale":2}"#)
            .with_propto(false)
            .with_jacobian(true)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
    )
    .expect("open reference ProcessGlobalLock oracle");

    // 3. Open a different-seed oracle to prove `transformed data` actually depends on seed.
    let diff_seed_oracle = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.nonthreaded_fd)
            .with_model_construction_seed(seed + 1)
            .with_data_json(r#"{"scale":2}"#)
            .with_propto(false)
            .with_jacobian(true)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
    )
    .expect("open different-seed oracle");

    let points: [[f64; 2]; 4] = [[0.0, 0.0], [1.25, -0.5], [-0.75, 0.3], [2.0, 1.1]];
    let states_flat: Vec<f64> = points.iter().flatten().copied().collect();

    let mut ref_eval = ref_oracle.acquire_evaluator().expect("ref eval");
    let mut diff_eval = diff_seed_oracle.acquire_evaluator().expect("diff eval");
    let mut worker_eval = worker_oracle
        .spawn_worker_evaluator()
        .expect("spawn worker eval");

    // Verify seed changes transformed data output.
    let first_ref_lp = ref_eval.log_density(&points[0]).expect("ref lp0");
    let first_diff_lp = diff_eval.log_density(&points[0]).expect("diff lp0");
    assert_ne!(
        first_ref_lp, first_diff_lp,
        "random transformed data must depend on model_construction_seed"
    );

    // Scalar in-process vs scalar worker bit-for-bit parity.
    let mut expected_lps = Vec::with_capacity(points.len());
    for pt in &points {
        let lp_ref = ref_eval.log_density(pt).expect("ref scalar");
        let lp_wrk = worker_eval.log_density(pt).expect("worker scalar");
        assert_eq!(
            lp_ref, lp_wrk,
            "scalar worker must match in-process bit-for-bit"
        );
        expected_lps.push(lp_ref);

        let mut g_ref = [0.0; 2];
        let mut g_wrk = [0.0; 2];
        assert_eq!(
            ref_eval.log_density_grad(pt, &mut g_ref).expect("ref grad"),
            worker_eval
                .log_density_grad(pt, &mut g_wrk)
                .expect("worker grad")
        );
        assert_eq!(g_ref, g_wrk);
    }

    // Batched worker evaluation parity.
    let mut batch_out = vec![EvalOutcome::OutsideSupport; points.len()];
    worker_eval
        .log_density_batch(&states_flat, points.len(), &mut batch_out)
        .expect("worker batch");
    assert_eq!(
        batch_out, expected_lps,
        "batched worker must match scalar bit-for-bit"
    );

    // Restarted worker parity: PID must change AND results must remain bit-for-bit identical!
    let pid_before = worker_eval.worker_pid().expect("worker pid before restart");
    worker_eval.restart_worker().expect("restart worker");
    let pid_after = worker_eval.worker_pid().expect("worker pid after restart");
    assert_ne!(
        pid_before, pid_after,
        "restart must spawn a new worker OS process"
    );

    let mut restarted_batch = vec![EvalOutcome::OutsideSupport; points.len()];
    worker_eval
        .log_density_batch(&states_flat, points.len(), &mut restarted_batch)
        .expect("restarted worker batch");
    assert_eq!(
        restarted_batch, expected_lps,
        "restarted worker with identical model_construction_seed must match bit-for-bit"
    );
}

#[test]
fn worker_handshake_mismatch_is_rejected() {
    let libs = mock_libs();
    let seed = 2026_1206_u32;
    let canonical = std::fs::canonicalize(&libs.nonthreaded_fd).expect("canonicalize");
    let lib_sha = sha256_file_hex(&canonical).expect("sha256 lib");
    let data_sha = compute_data_json_sha256(Some(r#"{"scale":2}"#)).expect("sha256 data");
    let names_hash = compute_param_names_hash(&["mu".to_owned(), "log_sigma".to_owned()]);

    let valid_handshake = WorkerHandshakeRequest {
        protocol_version: WORKER_PROTOCOL_VERSION,
        library_path: canonical.to_string_lossy().into_owned(),
        library_sha256: lib_sha,
        abi_version: BridgeStanAbiVersion {
            major: 2,
            minor: 9,
            patch: 0,
        },
        data_json: Some(r#"{"scale":2}"#.to_owned()),
        data_json_sha256: data_sha,
        model_construction_seed: seed,
        unc_dim: 2,
        constrained_dim: 2,
        param_names_hash: names_hash,
        propto: false,
        jacobian: true,
    };

    // 1. Mismatched library_sha256 rejected by live WorkerClient::spawn.
    let mut bad_sha = valid_handshake.clone();
    bad_sha.library_sha256 =
        "0000000000000000000000000000000000000000000000000000000000000000".to_owned();
    let err = WorkerClient::spawn(PathBuf::from(WORKER_BIN), bad_sha)
        .expect_err("mismatched library_sha256 must fail handshake");
    assert!(matches!(
        err,
        WorkerError::HandshakeMismatch {
            field: "library_sha256",
            ..
        }
    ));

    // 2. Mismatched unc_dim rejected by live WorkerClient::spawn.
    let mut bad_dim = valid_handshake.clone();
    bad_dim.unc_dim = 99;
    let err = WorkerClient::spawn(PathBuf::from(WORKER_BIN), bad_dim)
        .expect_err("mismatched unc_dim must fail handshake");
    assert!(matches!(
        err,
        WorkerError::HandshakeMismatch {
            field: "unc_dim",
            ..
        }
    ));

    // 3. Valid handshake succeeds, and direct verify_handshake rejects protocol_version mismatch.
    let mut good_client = WorkerClient::spawn(PathBuf::from(WORKER_BIN), valid_handshake.clone())
        .expect("valid worker handshake");
    let mut wrong_proto = good_client.handshake_ack().clone();
    wrong_proto.protocol_version = 999;
    assert!(matches!(
        verify_handshake(&valid_handshake, &wrong_proto),
        Err(WorkerError::HandshakeMismatch {
            field: "protocol_version",
            ..
        })
    ));
    let _ = good_client.log_density(&[0.0, 0.0]).expect("eval");
}

#[test]
fn process_global_lock_serializes_two_concurrent_non_threaded_handles() {
    let libs = mock_libs();
    let oracle_a = Arc::new(
        BridgeStanOracle::open(
            BridgeStanConfig::new(&libs.nonthreaded_fd)
                .with_model_construction_seed(101)
                .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
        )
        .expect("open handle A"),
    );
    let oracle_b = Arc::new(
        BridgeStanOracle::open(
            BridgeStanConfig::new(&libs.nonthreaded_fd)
                .with_model_construction_seed(202)
                .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
        )
        .expect("open handle B"),
    );

    assert_eq!(
        oracle_a.descriptor().affinity,
        ExecutionAffinity::AnyThreadSerialized
    );
    assert_eq!(
        oracle_b.descriptor().affinity,
        ExecutionAffinity::AnyThreadSerialized
    );

    // Parallel dispatch must be rejected for AnyThreadSerialized!
    let plan = InferencePlan::nuts(2, 10, 20, 7);
    let err = plan
        .prepare_parallel(oracle_a.as_ref(), &ExecutionDevice::cpu())
        .expect_err("AnyThreadSerialized must be rejected by prepare_parallel");
    assert_eq!(
        err,
        PlanValidationError::AffinityViolation {
            required: ExecutionAffinity::ConcurrentWorkers,
            actual: ExecutionAffinity::AnyThreadSerialized,
        }
    );

    // Concurrent calls across TWO separate handles must be serialized by the single
    // process-global STAN_GLOBAL_AD_LOCK (the C mock returns an error on any overlap!).
    let t1 = {
        let a = Arc::clone(&oracle_a);
        thread::spawn(move || {
            let mut eval = a.acquire_evaluator().expect("eval A");
            let mut grad = [0.0; 2];
            for i in 0..80 {
                let x = f64::from(i) * 0.01;
                eval.log_density_grad(&[x, -x], &mut grad)
                    .expect("handle A eval must not race");
            }
        })
    };
    let t2 = {
        let b = Arc::clone(&oracle_b);
        thread::spawn(move || {
            let mut eval = b.acquire_evaluator().expect("eval B");
            let mut grad = [0.0; 2];
            let mut hess = [0.0; 4];
            for i in 0..80 {
                let x = f64::from(i) * 0.02;
                eval.log_density_hessian(&[x, x * 0.5], &mut grad, &mut hess)
                    .expect("handle B eval must not race");
            }
        })
    };

    t1.join().expect("thread 1 panicked");
    t2.join().expect("thread 2 panicked");
}

#[test]
fn propto_false_defaults_to_unknown_and_requires_attestation_for_absolute_evidence() {
    let libs = mock_libs();
    let evidence_plan = InferencePlan::absolute_evidence(100, 123);
    let cpu = ExecutionDevice::cpu();

    // 1. propto = true -> Unnormalized -> rejected by AbsoluteEvidence.
    let unnorm = BridgeStanOracle::open(BridgeStanConfig::new(&libs.threaded_ad).with_propto(true))
        .expect("open propto=true");
    assert_eq!(
        unnorm
            .descriptor()
            .kind
            .density_semantics()
            .expect("density")
            .normalization,
        NormalizationProvenance::Unnormalized
    );
    assert!(matches!(
        evidence_plan.prepare(&unnorm, &cpu),
        Err(PlanValidationError::IncompatibleDensitySemantics { .. })
    ));

    // 2. propto = false WITHOUT attestation -> Unknown -> rejected by AbsoluteEvidence!
    let unattested =
        BridgeStanOracle::open(BridgeStanConfig::new(&libs.threaded_ad).with_propto(false))
            .expect("open propto=false unattested");
    assert_eq!(
        unattested
            .descriptor()
            .kind
            .density_semantics()
            .expect("density")
            .normalization,
        NormalizationProvenance::Unknown
    );
    assert!(matches!(
        evidence_plan.prepare(&unattested, &cpu),
        Err(PlanValidationError::IncompatibleDensitySemantics { .. })
    ));

    // 3. propto = false WITH explicit Exact attestation -> Exact -> accepted by AbsoluteEvidence!
    let attested = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.threaded_ad)
            .with_propto(false)
            .with_attested_normalization(ConstantAttestation::Exact {
                justification: "Audited proper priors and complete likelihood constants".to_owned(),
            }),
    )
    .expect("open propto=false attested");
    assert_eq!(
        attested
            .descriptor()
            .kind
            .density_semantics()
            .expect("density")
            .normalization,
        NormalizationProvenance::Exact
    );
    let _prepared = evidence_plan
        .prepare(&attested, &cpu)
        .expect("attested Exact BridgeStan must pass AbsoluteEvidence plan preparation");

    // 4. propto = true WITH Exact attestation -> rejected at open()!
    let invalid = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.threaded_ad)
            .with_propto(true)
            .with_attested_normalization(ConstantAttestation::Exact {
                justification: "invalid".to_owned(),
            }),
    );
    assert!(matches!(invalid, Err(BridgeStanError::InvalidConfig(_))));
}

#[test]
fn param_constrain_rejects_rng_from_different_dso() {
    let libs = mock_libs();
    let lib_a = BridgeStanLibrary::open(&libs.threaded_ad).expect("open lib A");
    let lib_b = BridgeStanLibrary::open(&libs.nonthreaded_fd).expect("open lib B");
    assert_ne!(
        lib_a.library_id(),
        lib_b.library_id(),
        "distinct DSOs must receive distinct library_id values"
    );

    let model_a = BridgeStanModel::new(&lib_a, None, 11).expect("construct model A");
    let model_b = BridgeStanModel::new(&lib_b, None, 22).expect("construct model B");
    let mut rng_b = model_b.new_rng(33).expect("construct rng B");

    let theta = [0.25, -0.5];
    let mut out = [0.0; 4];
    let err = model_a
        .param_constrain(&theta, true, true, Some(&mut rng_b), &mut out)
        .expect_err("passing RNG from a different DSO must return LibraryMismatch");
    assert!(
        matches!(
            err,
            BridgeStanError::LibraryMismatch {
                model_library_id,
                rng_library_id,
            } if model_library_id == lib_a.library_id() && rng_library_id == lib_b.library_id()
        ),
        "expected LibraryMismatch, got {err:?}"
    );
}

#[test]
fn worker_protocol_survives_stan_stdout_print_noise() {
    let libs = mock_libs();
    let cfg = BridgeStanConfig::new(&libs.nonthreaded_noisy_stdout)
        .with_non_threaded_policy(NonThreadedPolicy::WorkerProcessPool(StanPoolConfig {
            worker_binary: Some(PathBuf::from(WORKER_BIN)),
            ..StanPoolConfig::default()
        }))
        .with_model_construction_seed(12345);
    let oracle = BridgeStanOracle::open(cfg).expect("open noisy-stdout worker oracle");
    assert!(oracle.is_worker_pool());

    let mut eval = oracle
        .spawn_worker_evaluator()
        .expect("spawn worker evaluator");
    let theta = [0.3, -0.4];
    for _ in 0..5 {
        let lp = eval
            .log_density(&theta)
            .expect("log_density must survive stdout noise");
        assert!(matches!(lp, EvalOutcome::Finite(v) if v.is_finite()));

        let mut grad = [0.0; 2];
        let lp_grad = eval
            .log_density_grad(&theta, &mut grad)
            .expect("log_density_grad must survive stdout noise");
        assert!(matches!(lp_grad, EvalOutcome::Finite(v) if v.is_finite()));
        assert!(grad.iter().all(|g| g.is_finite()));
    }
}

#[test]
fn consecutive_gq_constrain_calls_advance_rng_state() {
    let libs = mock_libs();
    let theta = [0.5, -0.25];

    // 1. In-process evaluator: persistent BridgeStanRng must advance state across calls.
    let inproc_oracle =
        BridgeStanOracle::open(BridgeStanConfig::new(&libs.threaded_ad).with_gq_seed(777))
            .expect("open in-process oracle");
    let mut inproc_eval = inproc_oracle
        .acquire_evaluator()
        .expect("acquire in-process evaluator");
    let mut out1 = [0.0; 4];
    let mut out2 = [0.0; 4];
    let mut out3 = [0.0; 4];
    inproc_eval
        .constrain(&theta, true, true, None, &mut out1)
        .expect("gq draw 1");
    inproc_eval
        .constrain(&theta, true, true, None, &mut out2)
        .expect("gq draw 2");
    inproc_eval
        .constrain(&theta, true, true, None, &mut out3)
        .expect("gq draw 3");
    assert_ne!(
        out1[3].to_bits(),
        out2[3].to_bits(),
        "consecutive in-process GQ draws must not repeat identical RNG output"
    );
    assert_ne!(
        out2[3].to_bits(),
        out3[3].to_bits(),
        "consecutive in-process GQ draws must keep advancing PRNG state"
    );

    // 2. Worker-pool evaluator: consecutive GQ draws must also advance seed/PRNG state.
    let worker_oracle = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.nonthreaded_fd)
            .with_non_threaded_policy(NonThreadedPolicy::WorkerProcessPool(StanPoolConfig {
                worker_binary: Some(PathBuf::from(WORKER_BIN)),
                ..StanPoolConfig::default()
            }))
            .with_gq_seed(777),
    )
    .expect("open worker oracle");
    let mut worker_eval = worker_oracle
        .spawn_worker_evaluator()
        .expect("spawn worker evaluator");
    let mut w1 = [0.0; 4];
    let mut w2 = [0.0; 4];
    let mut w3 = [0.0; 4];
    worker_eval
        .constrain(&theta, true, true, None, &mut w1)
        .expect("worker gq draw 1");
    worker_eval
        .constrain(&theta, true, true, None, &mut w2)
        .expect("worker gq draw 2");
    worker_eval
        .constrain(&theta, true, true, None, &mut w3)
        .expect("worker gq draw 3");
    assert_ne!(
        w1[3].to_bits(),
        w2[3].to_bits(),
        "consecutive worker GQ draws must not repeat identical RNG output"
    );
    assert_ne!(
        w2[3].to_bits(),
        w3[3].to_bits(),
        "consecutive worker GQ draws must keep advancing PRNG state"
    );
}

#[test]
fn param_names_for_matches_include_tp_and_gq_across_inprocess_and_worker() {
    let libs = mock_libs();
    let inproc = BridgeStanOracle::open(BridgeStanConfig::new(&libs.threaded_ad))
        .expect("open threaded oracle");
    let worker = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.nonthreaded_fd).with_non_threaded_policy(
            NonThreadedPolicy::WorkerProcessPool(StanPoolConfig {
                worker_binary: Some(PathBuf::from(WORKER_BIN)),
                ..StanPoolConfig::default()
            }),
        ),
    )
    .expect("open worker oracle");

    for oracle in [&inproc, &worker] {
        assert_eq!(oracle.param_names_for(false, false), &["mu", "sigma"]);
        assert_eq!(oracle.param_num_for(false, false), 2);
        assert_eq!(
            oracle.param_names_for(true, false),
            &["mu", "sigma", "tp_sum"]
        );
        assert_eq!(oracle.param_num_for(true, false), 3);
        assert_eq!(
            oracle.param_names_for(false, true),
            &["mu", "sigma", "gq_draw"]
        );
        assert_eq!(oracle.param_num_for(false, true), 3);
        assert_eq!(
            oracle.param_names_for(true, true),
            &["mu", "sigma", "tp_sum", "gq_draw"]
        );
        assert_eq!(oracle.param_num_for(true, true), 4);
    }
}

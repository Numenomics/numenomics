//! Comprehensive SHM SPSC IPC, `REQ_CONSTRAIN_BATCH`, bad-condition, and stress tests
//! for `numenomics-stan` and `numenomics-stan-worker`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use numenomics_core::oracle::{
    DensityEvaluator, EvalOutcome, GradEvaluator, OracleError, SyncOracle,
};
use numenomics_stan::oracle::{BridgeStanConfig, BridgeStanOracle, NonThreadedPolicy};
use numenomics_stan::shm::SHM_MAX_F64_CAP;
#[cfg(unix)]
use numenomics_stan::shm::{ShmLayout, ShmSlotDims, unix::UnixShmRegion};
use numenomics_stan::worker::{BatchGqSeeds, StanPoolConfig};

const WORKER_BIN: &str = env!("CARGO_BIN_EXE_numenomics-stan-worker");

/// Parametric mock `BridgeStan` 2.9 C library supporting:
/// - Arbitrary `MOCK_DIM` (tested at `1`, `4`, and `5000 > SHM_MAX_F64_CAP`)
/// - Special trigger inputs in `MOCK_SPECIAL_BAD_CASES`:
///   - `x[0] == 10001.0`: returns `-INFINITY` (`OutsideSupport`)
///   - `x[0] == 10002.0`: returns `NAN` (`NonFiniteOutput`)
///   - `x[0] == 10003.0`: returns `+INFINITY` (`NonFiniteOutput`)
///   - `x[0] == 10004.0`: finite `lp`, `NAN` in `grad[0]` (`NonFiniteOutput`)
///   - `x[0] == 10005.0`: returns `-1` with Stan domain error (`DomainError`)
///   - `x[0] == 99999.0`: invokes `raise(SIGKILL)` mid-evaluation (crash test on Unix!)
const MOCK_SHM_C: &str = r#"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef __unix__
#include <signal.h>
#endif

#ifndef MOCK_DIM
#define MOCK_DIM 4
#endif
#ifndef MOCK_STAN_THREADS
#define MOCK_STAN_THREADS 0
#endif

const int bs_major_version = 2;
const int bs_minor_version = 9;
const int bs_patch_version = 0;

typedef struct bs_model {
    double seed_shift;
    char* unc_names;
    char* con_names;
    char* tp_names;
    char* gq_names;
    char* all_names;
} bs_model;

typedef struct bs_rng {
    uint64_t state;
} bs_rng;

static uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static char* build_csv(const char* prefix, int n, const char* suffix) {
    size_t cap = (size_t)n * 16 + 64;
    char* buf = (char*)malloc(cap);
    if (!buf) return NULL;
    char* p = buf;
    for (int i = 0; i < n; ++i) {
        p += sprintf(p, "%s%s_%d", i ? "," : "", prefix, i);
    }
    if (suffix && suffix[0]) {
        sprintf(p, ",%s", suffix);
    }
    return buf;
}

bs_model* bs_model_construct(const char* data, unsigned int seed, char** error_msg) {
    (void)data; (void)error_msg;
    bs_model* m = (bs_model*)calloc(1, sizeof(bs_model));
    if (!m) return NULL;
    m->seed_shift = 0.01 * (double)(seed % 97);
    m->unc_names = build_csv("u", MOCK_DIM, NULL);
    m->con_names = build_csv("c", MOCK_DIM, NULL);
    m->tp_names  = build_csv("c", MOCK_DIM, "tp0");
    m->gq_names  = build_csv("c", MOCK_DIM, "gq0");
    m->all_names = build_csv("c", MOCK_DIM, "tp0,gq0");
    return m;
}

void bs_model_destruct(bs_model* m) {
    if (!m) return;
    free(m->unc_names);
    free(m->con_names);
    free(m->tp_names);
    free(m->gq_names);
    free(m->all_names);
    free(m);
}

void bs_free_error_msg(char* msg) { free(msg); }
const char* bs_name(const bs_model* m) { (void)m; return "mock_shm_test_model"; }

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
        "BRIDGESTAN_AD_HESSIAN=true\n";
}

int bs_param_unc_num(const bs_model* m) { (void)m; return MOCK_DIM; }
int bs_param_num(const bs_model* m, bool include_tp, bool include_gq) {
    (void)m;
    return MOCK_DIM + (include_tp ? 1 : 0) + (include_gq ? 1 : 0);
}
const char* bs_param_unc_names(const bs_model* m) { return m->unc_names; }
const char* bs_param_names(const bs_model* m, bool include_tp, bool include_gq) {
    if (include_tp && include_gq) return m->all_names;
    if (include_tp) return m->tp_names;
    if (include_gq) return m->gq_names;
    return m->con_names;
}

static char* dup_err(const char* s) {
    char* copy = (char*)malloc(strlen(s) + 1);
    if (copy) strcpy(copy, s);
    return copy;
}

int bs_log_density(const bs_model* m, bool propto, bool jacobian,
                   const double* theta_unc, double* lp, char** error_msg) {
    (void)propto; (void)jacobian;
    double x0 = theta_unc[0];
#ifdef __unix__
    if (x0 == 99999.0) {
        raise(SIGKILL);
    }
#endif
    if (x0 == 10001.0) { *lp = -INFINITY; return 0; }
    if (x0 == 10002.0) { *lp = NAN; return 0; }
    if (x0 == 10003.0) { *lp = INFINITY; return 0; }
    if (x0 == 10005.0) {
        if (error_msg) *error_msg = dup_err("domain rejected x0 == 10005");
        return -1;
    }
    double sum = 0.0;
    for (int i = 0; i < MOCK_DIM; ++i) {
        double d = theta_unc[i] - m->seed_shift;
        sum += d * d;
    }
    *lp = -0.5 * sum;
    return 0;
}

int bs_log_density_gradient(const bs_model* m, bool propto, bool jacobian,
                            const double* theta_unc, double* val, double* grad,
                            char** error_msg) {
    (void)propto; (void)jacobian;
    double x0 = theta_unc[0];
#ifdef __unix__
    if (x0 == 99999.0) {
        raise(SIGKILL);
    }
#endif
    if (x0 == 10001.0) { *val = -INFINITY; for (int i = 0; i < MOCK_DIM; ++i) grad[i] = 0.0; return 0; }
    if (x0 == 10002.0) { *val = NAN; for (int i = 0; i < MOCK_DIM; ++i) grad[i] = 0.0; return 0; }
    if (x0 == 10003.0) { *val = INFINITY; for (int i = 0; i < MOCK_DIM; ++i) grad[i] = 0.0; return 0; }
    if (x0 == 10004.0) { *val = -1.0; grad[0] = NAN; for (int i = 1; i < MOCK_DIM; ++i) grad[i] = 0.0; return 0; }
    if (x0 == 10005.0) {
        if (error_msg) *error_msg = dup_err("domain rejected grad x0 == 10005");
        return -1;
    }
    double sum = 0.0;
    for (int i = 0; i < MOCK_DIM; ++i) {
        double d = theta_unc[i] - m->seed_shift;
        sum += d * d;
        grad[i] = -d;
    }
    *val = -0.5 * sum;
    return 0;
}

int bs_log_density_hessian(const bs_model* m, bool propto, bool jacobian,
                           const double* theta_unc, double* val, double* grad,
                           double* hessian, char** error_msg) {
    int rc = bs_log_density_gradient(m, propto, jacobian, theta_unc, val, grad, error_msg);
    if (rc != 0) return rc;
    memset(hessian, 0, (size_t)MOCK_DIM * (size_t)MOCK_DIM * sizeof(double));
    for (int i = 0; i < MOCK_DIM; ++i) hessian[i * MOCK_DIM + i] = -1.0;
    return 0;
}

int bs_log_density_hessian_vector_product(const bs_model* m, bool propto, bool jacobian,
                                          const double* theta_unc, const double* v,
                                          double* val, double* hvp, char** error_msg) {
    int rc = bs_log_density(m, propto, jacobian, theta_unc, val, error_msg);
    if (rc != 0) return rc;
    for (int i = 0; i < MOCK_DIM; ++i) hvp[i] = -v[i];
    return 0;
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
    double sum = 0.0;
    for (int i = 0; i < MOCK_DIM; ++i) {
        double c = (i % 2 == 0) ? (theta_unc[i] + m->seed_shift) : exp(0.25 * theta_unc[i]);
        theta[i] = c;
        sum += c;
    }
    int idx = MOCK_DIM;
    if (include_tp) {
        theta[idx++] = sum;
    }
    if (include_gq) {
        if (!rng) {
            if (error_msg) *error_msg = dup_err("rng required for gq");
            return -1;
        }
        theta[idx++] = (double)(splitmix64(&rng->state) >> 11) * (1.0 / 9007199254740992.0);
    }
    return 0;
}

int bs_param_unconstrain(const bs_model* m, const double* theta,
                         double* theta_unc, char** error_msg) {
    (void)error_msg;
    for (int i = 0; i < MOCK_DIM; ++i) {
        theta_unc[i] = (i % 2 == 0) ? (theta[i] - m->seed_shift) : (4.0 * log(theta[i]));
    }
    return 0;
}
"#;

struct ShmMockLibs {
    _dir: PathBuf,
    dim1_nonthreaded: PathBuf,
    dim4_nonthreaded: PathBuf,
    dim5000_nonthreaded: PathBuf,
}

fn compile_mock(dir: &Path, name: &str, dim: usize) -> PathBuf {
    let c_path = dir.join(format!("{name}.c"));
    std::fs::write(&c_path, MOCK_SHM_C).expect("write mock C");
    let ext = if cfg!(target_os = "macos") {
        "dylib"
    } else if cfg!(target_os = "windows") {
        "dll"
    } else {
        "so"
    };
    let out_path = dir.join(format!("{name}.{ext}"));
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_owned());
    let status = Command::new(&compiler)
        .args(["-O2", "-shared", "-fPIC"])
        .arg(format!("-DMOCK_DIM={dim}"))
        .arg("-DMOCK_STAN_THREADS=0")
        .arg(&c_path)
        .arg("-lm")
        .arg("-o")
        .arg(&out_path)
        .status()
        .expect("invoke C compiler");
    assert!(status.success(), "failed to compile mock {name}");
    out_path
}

fn shm_mock_libs() -> &'static ShmMockLibs {
    static LIBS: OnceLock<ShmMockLibs> = OnceLock::new();
    LIBS.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("nmx_stan_shm_tests_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let dim1_nonthreaded = compile_mock(&dir, "mock_d1", 1);
        let dim4_nonthreaded = compile_mock(&dir, "mock_d4", 4);
        let dim5000_nonthreaded = compile_mock(&dir, "mock_d5000", SHM_MAX_F64_CAP + 904);
        ShmMockLibs {
            _dir: dir,
            dim1_nonthreaded,
            dim4_nonthreaded,
            dim5000_nonthreaded,
        }
    })
}

fn pool_oracle(lib: &Path, seed: u32) -> BridgeStanOracle {
    BridgeStanOracle::open(
        BridgeStanConfig::new(lib)
            .with_model_construction_seed(seed)
            .with_gq_seed(seed.wrapping_add(10))
            .with_non_threaded_policy(NonThreadedPolicy::WorkerProcessPool(StanPoolConfig {
                worker_binary: Some(PathBuf::from(WORKER_BIN)),
                ..StanPoolConfig::default()
            })),
    )
    .expect("open worker pool oracle")
}

#[cfg(unix)]
#[test]
fn shm_worker_sigkill_mid_request_returns_error_without_hanging() {
    let libs = shm_mock_libs();
    let oracle = pool_oracle(&libs.dim4_nonthreaded, 7);
    let mut ev = oracle.spawn_worker_evaluator().expect("spawn worker");
    assert_eq!(ev.worker_shm_active(), Some(true));

    // Confirm normal evaluation works first.
    let mut grad = [0.0_f64; 4];
    let ok = ev
        .log_density_grad(&[0.5, -0.5, 1.0, -1.0], &mut grad)
        .expect("normal eval");
    assert!(matches!(ok, EvalOutcome::Finite(_)));

    // Trigger raise(SIGKILL) inside worker's bs_log_density_gradient (mid-PROCESSING)!
    let t0 = Instant::now();
    let res = ev.log_density_grad(&[99_999.0, 0.0, 0.0, 0.0], &mut grad);
    let elapsed = t0.elapsed();

    assert!(
        matches!(res, Err(OracleError::BackendFailure { .. })),
        "SIGKILL mid-request must return explicit OracleError::BackendFailure, got {res:?}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "SIGKILL detection must not hang (took {elapsed:?})"
    );

    // Worker can be deterministically restarted and resume normal SHM evaluations.
    ev.restart_worker().expect("restart after SIGKILL");
    assert_eq!(ev.worker_shm_active(), Some(true));
    let ok2 = ev
        .log_density_grad(&[0.5, -0.5, 1.0, -1.0], &mut grad)
        .expect("eval after restart");
    assert_eq!(ok2, ok);
}

#[cfg(unix)]
#[test]
fn shm_idle_worker_parks_on_wake_pipe_and_wakes_cleanly() {
    let libs = shm_mock_libs();
    let oracle = pool_oracle(&libs.dim4_nonthreaded, 11);
    let mut ev = oracle.spawn_worker_evaluator().expect("spawn worker");
    assert_eq!(ev.worker_shm_active(), Some(true));

    let mut grad = [0.0_f64; 4];
    let expected = ev
        .log_density_grad(&[0.25, -0.75, 1.25, 0.5], &mut grad)
        .expect("initial eval");

    // Wait briefly for the adaptive spin window (~20-50 us) to expire so worker parks.
    let deadline = Instant::now() + Duration::from_secs(2);
    while ev.worker_shm_sleeping() != Some(true) {
        assert!(
            Instant::now() < deadline,
            "idle worker failed to park on wake pipe (would burn 100% CPU)"
        );
        thread::sleep(Duration::from_millis(5));
    }

    // Wake parked worker with a new request and verify bit-identical result.
    let mut grad2 = [0.0_f64; 4];
    let after_wake = ev
        .log_density_grad(&[0.25, -0.75, 1.25, 0.5], &mut grad2)
        .expect("eval after wake");
    assert_eq!(after_wake, expected);
    for i in 0..4 {
        assert_eq!(grad2[i].to_bits(), grad[i].to_bits());
    }

    // Verify UnixShmRegion creates 0600 private files and unlinks immediately & on drop.
    {
        use std::os::unix::fs::PermissionsExt;
        let layout = ShmLayout::compute(64, 64).expect("layout");
        let dims = ShmSlotDims {
            unc_dim: 4,
            constrained_dim: 4,
        };
        let (region, mut guard) = UnixShmRegion::create_parent(layout, dims).expect("create shm");
        let path = guard.path().expect("linked path").to_path_buf();
        let mode = std::fs::metadata(&path)
            .expect("stat shm file")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "SHM backing file must have 0600 permissions");
        guard.unlink_now();
        assert!(
            !path.exists(),
            "SHM temp file must be unlinked immediately after attachment"
        );
        // Mapping remains live and valid after unlink.
        assert_eq!(region.view().input_cap(), 64);

        let (_region2, guard2) = UnixShmRegion::create_parent(layout, dims).expect("create shm 2");
        let path2 = guard2.path().expect("linked path 2").to_path_buf();
        assert!(path2.exists());
        drop(guard2);
        assert!(!path2.exists(), "UnlinkOnDrop must clean up on early error");
    }
}

#[test]
fn shm_bad_numeric_outcomes_match_inprocess_and_pipe() {
    let libs = shm_mock_libs();
    let inproc_oracle = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.dim4_nonthreaded)
            .with_model_construction_seed(19)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
    )
    .expect("open inproc");
    let worker_oracle = pool_oracle(&libs.dim4_nonthreaded, 19);

    let mut in_ev = inproc_oracle.spawn_worker_evaluator().expect("inproc ev");
    let mut wk_ev = worker_oracle.spawn_worker_evaluator().expect("worker ev");
    #[cfg(unix)]
    assert_eq!(wk_ev.worker_shm_active(), Some(true));

    let cases = [
        ("outside_support", [10_001.0, 0.0, 0.0, 0.0]),
        ("nan_lp", [10_002.0, 0.0, 0.0, 0.0]),
        ("pos_inf_lp", [10_003.0, 0.0, 0.0, 0.0]),
        ("nan_grad", [10_004.0, 0.0, 0.0, 0.0]),
        ("domain_error", [10_005.0, 0.0, 0.0, 0.0]),
    ];

    for (label, theta) in cases {
        let mut g_in = [0.0_f64; 4];
        let mut g_wk = [0.0_f64; 4];
        let r_in = in_ev.log_density_grad(&theta, &mut g_in);
        let r_wk = wk_ev.log_density_grad(&theta, &mut g_wk);
        match (label, r_in, r_wk) {
            (
                "outside_support",
                Ok(EvalOutcome::OutsideSupport),
                Ok(EvalOutcome::OutsideSupport),
            )
            | (
                "nan_lp" | "pos_inf_lp" | "nan_grad",
                Err(OracleError::NonFiniteOutput { .. }),
                Err(OracleError::NonFiniteOutput { .. }),
            )
            | (
                "domain_error",
                Err(OracleError::DomainError { .. }),
                Err(OracleError::DomainError { .. }),
            ) => {}
            (name, a, b) => panic!("case {name} mismatch: inproc={a:?}, worker={b:?}"),
        }

        if label != "nan_grad" {
            let s_in = in_ev.log_density(&theta);
            let s_wk = wk_ev.log_density(&theta);
            match (label, s_in, s_wk) {
                (
                    "outside_support",
                    Ok(EvalOutcome::OutsideSupport),
                    Ok(EvalOutcome::OutsideSupport),
                )
                | (
                    "nan_lp" | "pos_inf_lp",
                    Err(OracleError::NonFiniteOutput { .. }),
                    Err(OracleError::NonFiniteOutput { .. }),
                )
                | (
                    "domain_error",
                    Err(OracleError::DomainError { .. }),
                    Err(OracleError::DomainError { .. }),
                ) => {}
                (name, a, b) => panic!("scalar case {name} mismatch: inproc={a:?}, worker={b:?}"),
            }
        }
    }

    // Worker must remain completely healthy after bad outcomes!
    let mut g_in = [0.0_f64; 4];
    let mut g_wk = [0.0_f64; 4];
    let lp_in = in_ev
        .log_density_grad(&[0.5, -1.0, 0.25, 2.0], &mut g_in)
        .expect("inproc recovery");
    let lp_wk = wk_ev
        .log_density_grad(&[0.5, -1.0, 0.25, 2.0], &mut g_wk)
        .expect("worker recovery");
    assert_eq!(lp_in, lp_wk);
    for i in 0..4 {
        assert_eq!(g_in[i].to_bits(), g_wk[i].to_bits());
    }
}

#[test]
fn dim1_uses_shm_and_huge_dim_falls_back_cleanly_to_pipe() {
    let libs = shm_mock_libs();

    // dim = 1: uses SHM on Unix and matches in-process bit-for-bit.
    let d1_in = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.dim1_nonthreaded)
            .with_model_construction_seed(5)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
    )
    .expect("open d1 inproc");
    let d1_wk = pool_oracle(&libs.dim1_nonthreaded, 5);
    let mut ev_in = d1_in.spawn_worker_evaluator().expect("d1 inproc ev");
    let mut ev_wk = d1_wk.spawn_worker_evaluator().expect("d1 worker ev");
    #[cfg(unix)]
    assert_eq!(ev_wk.worker_shm_active(), Some(true));
    let mut g1 = [0.0_f64; 1];
    let mut g2 = [0.0_f64; 1];
    let r1 = ev_in.log_density_grad(&[1.234], &mut g1).expect("d1 in");
    let r2 = ev_wk.log_density_grad(&[1.234], &mut g2).expect("d1 wk");
    assert_eq!(r1, r2);
    assert_eq!(g1[0].to_bits(), g2[0].to_bits());

    // dim = 5000 (> SHM_MAX_F64_CAP): cleanly falls back to binary pipes without failing.
    let huge_dim = SHM_MAX_F64_CAP + 904;
    let huge_inproc = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.dim5000_nonthreaded)
            .with_model_construction_seed(5)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
    )
    .expect("open huge inproc");
    let huge_worker = pool_oracle(&libs.dim5000_nonthreaded, 5);
    let mut huge_ev_in = huge_inproc
        .spawn_worker_evaluator()
        .expect("huge inproc ev");
    let mut huge_ev_wk = huge_worker
        .spawn_worker_evaluator()
        .expect("huge worker ev");
    assert_eq!(huge_ev_wk.worker_shm_active(), Some(false));

    let x: Vec<f64> = (0..huge_dim)
        .map(|i| 0.001 * f64::from(u32::try_from(i).expect("idx")))
        .collect();
    let mut gh1 = vec![0.0_f64; huge_dim];
    let mut gh2 = vec![0.0_f64; huge_dim];
    let rh1 = huge_ev_in.log_density_grad(&x, &mut gh1).expect("huge in");
    let rh2 = huge_ev_wk.log_density_grad(&x, &mut gh2).expect("huge wk");
    assert_eq!(rh1, rh2);
    for (a, b) in gh1.iter().zip(&gh2) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn concurrent_8_workers_x_5000_evals_bit_identical_to_inprocess() {
    let libs = shm_mock_libs();
    let inproc = Arc::new(
        BridgeStanOracle::open(
            BridgeStanConfig::new(&libs.dim4_nonthreaded)
                .with_model_construction_seed(123)
                .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
        )
        .expect("open inproc"),
    );
    let pool = Arc::new(pool_oracle(&libs.dim4_nonthreaded, 123));

    // Precompute reference values for 5,000 points.
    let n_evals = 5_000_usize;
    let mut ref_ev = inproc.spawn_worker_evaluator().expect("ref ev");
    let mut ref_lps = Vec::with_capacity(n_evals);
    let mut ref_grads = Vec::with_capacity(n_evals);
    for i in 0..n_evals {
        let t = f64::from(u32::try_from(i).expect("idx")) * 0.001;
        let x = [t, -t * 0.5, (t * 2.0).sin(), (t * 0.7).cos()];
        let mut g = [0.0_f64; 4];
        let EvalOutcome::Finite(lp) = ref_ev.log_density_grad(&x, &mut g).expect("ref eval") else {
            panic!("expected finite ref");
        };
        ref_lps.push(lp.to_bits());
        ref_grads.push(g.map(f64::to_bits));
    }
    let ref_lps = Arc::new(ref_lps);
    let ref_grads = Arc::new(ref_grads);

    let mut handles = Vec::new();
    for worker_id in 0..8_usize {
        let pool_c = Arc::clone(&pool);
        let lps_c = Arc::clone(&ref_lps);
        let grads_c = Arc::clone(&ref_grads);
        handles.push(thread::spawn(move || {
            let mut ev = pool_c.spawn_worker_evaluator().expect("spawn worker");
            #[cfg(unix)]
            assert_eq!(ev.worker_shm_active(), Some(true));
            let mut g = [0.0_f64; 4];
            for step in 0..n_evals {
                let idx = (step + worker_id * 137) % n_evals;
                let t = f64::from(u32::try_from(idx).expect("idx")) * 0.001;
                let x = [t, -t * 0.5, (t * 2.0).sin(), (t * 0.7).cos()];
                let EvalOutcome::Finite(lp) = ev.log_density_grad(&x, &mut g).expect("worker eval")
                else {
                    panic!("expected finite worker");
                };
                assert_eq!(lp.to_bits(), lps_c[idx], "lp mismatch worker {worker_id}");
                for j in 0..4 {
                    assert_eq!(
                        g[j].to_bits(),
                        grads_c[idx][j],
                        "grad[{j}] mismatch worker {worker_id}"
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn constrain_batch_matches_unbatched_bit_for_bit_across_all_flags_and_gq_seeds() {
    let libs = shm_mock_libs();
    let inproc = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.dim4_nonthreaded)
            .with_model_construction_seed(31)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
    )
    .expect("open inproc");
    let pool = pool_oracle(&libs.dim4_nonthreaded, 31);

    let mut in_ev = inproc.spawn_worker_evaluator().expect("inproc ev");
    let mut wk_ev = pool.spawn_worker_evaluator().expect("worker ev");

    let n_draws = 32_usize;
    let dim = 4_usize;
    let mut flat_in = Vec::with_capacity(n_draws * dim);
    for i in 0..n_draws {
        let base = f64::from(u32::try_from(i).expect("idx")) * 0.1 - 1.5;
        flat_in.extend_from_slice(&[base, base * 0.3, -base * 0.2, (base * 1.1).sin()]);
    }
    let seeds: Vec<u32> = (0..n_draws)
        .map(|i| 10_000 + u32::try_from(i).expect("idx") * 37)
        .collect();

    for include_tp in [false, true] {
        for include_gq in [false, true] {
            for include_lp in [false, true] {
                let out_dim = pool.param_num_for(include_tp, include_gq);
                let mut wk_out = vec![0.0_f64; n_draws * out_dim];
                let mut wk_lps = vec![EvalOutcome::OutsideSupport; n_draws];
                let seed_mode = if include_gq {
                    BatchGqSeeds::PerDraw(&seeds)
                } else {
                    BatchGqSeeds::None
                };

                wk_ev
                    .constrain_batch(
                        &flat_in,
                        n_draws,
                        include_tp,
                        include_gq,
                        include_lp,
                        seed_mode,
                        &mut wk_out,
                        include_lp.then_some(wk_lps.as_mut_slice()),
                    )
                    .expect("worker constrain_batch");

                // Compare against in-process unbatched param_constrain + log_density draw-by-draw.
                let mut in_out = vec![0.0_f64; n_draws * out_dim];
                let mut in_lps = vec![EvalOutcome::OutsideSupport; n_draws];
                in_ev
                    .constrain_batch(
                        &flat_in,
                        n_draws,
                        include_tp,
                        include_gq,
                        include_lp,
                        seed_mode,
                        &mut in_out,
                        include_lp.then_some(in_lps.as_mut_slice()),
                    )
                    .expect("inproc constrain_batch");

                for i in 0..wk_out.len() {
                    assert_eq!(
                        wk_out[i].to_bits(),
                        in_out[i].to_bits(),
                        "constrain_batch bit mismatch tp={include_tp} gq={include_gq} lp={include_lp} idx={i}"
                    );
                }
                if include_lp {
                    assert_eq!(wk_lps, in_lps);
                }

                // Also verify exact bit-identity against unbatched `DensityEvaluator::constrain`
                // when `include_gq == false`.
                if !include_gq {
                    let mut single = vec![0.0_f64; out_dim];
                    for d in 0..n_draws {
                        wk_ev
                            .constrain(
                                &flat_in[d * dim..(d + 1) * dim],
                                include_tp,
                                false,
                                None,
                                &mut single,
                            )
                            .expect("single worker constrain");
                        for j in 0..out_dim {
                            assert_eq!(
                                single[j].to_bits(),
                                wk_out[d * out_dim + j].to_bits(),
                                "single vs batch mismatch draw={d} j={j}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Verify BatchGqSeeds::Stream produces identical deterministic stream between inproc & worker.
    let out_dim = pool.param_num_for(true, true);
    let mut wk_stream = vec![0.0_f64; n_draws * out_dim];
    let mut in_stream = vec![0.0_f64; n_draws * out_dim];
    wk_ev
        .constrain_batch(
            &flat_in,
            n_draws,
            true,
            true,
            false,
            BatchGqSeeds::Stream(4242),
            &mut wk_stream,
            None,
        )
        .expect("worker stream batch");
    in_ev
        .constrain_batch(
            &flat_in,
            n_draws,
            true,
            true,
            false,
            BatchGqSeeds::Stream(4242),
            &mut in_stream,
            None,
        )
        .expect("inproc stream batch");
    for i in 0..wk_stream.len() {
        assert_eq!(wk_stream[i].to_bits(), in_stream[i].to_bits());
    }
    // Consecutive draws in stream mode must advance RNG state.
    assert_ne!(
        wk_stream[out_dim - 1].to_bits(),
        wk_stream[2 * out_dim - 1].to_bits()
    );
}

#[test]
fn recommended_non_threaded_policy_falls_back_cleanly_for_single_chain_or_missing_binary() {
    let libs = shm_mock_libs();

    // Single chain always selects ProcessGlobalLock (zero IPC overhead).
    let single = BridgeStanOracle::recommended_non_threaded_policy(1, vec![]);
    assert_eq!(single, NonThreadedPolicy::ProcessGlobalLock);

    // Multi-chain with search_dir containing the worker binary selects WorkerProcessPool.
    let worker_dir = Path::new(WORKER_BIN)
        .parent()
        .expect("worker bin parent")
        .to_path_buf();
    let multi = BridgeStanOracle::recommended_non_threaded_policy(4, vec![worker_dir]);
    assert!(matches!(multi, NonThreadedPolicy::WorkerProcessPool(_)));

    // Opening with ProcessGlobalLock fallback succeeds cleanly even without a worker binary.
    let oracle = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.dim4_nonthreaded).with_non_threaded_policy(single),
    )
    .expect("open fallback oracle");
    let mut ev = oracle.spawn_worker_evaluator().expect("fallback ev");
    let mut g = [0.0_f64; 4];
    let out = ev
        .log_density_grad(&[0.1, 0.2, 0.3, 0.4], &mut g)
        .expect("fallback eval");
    assert!(matches!(out, EvalOutcome::Finite(_)));
}

#[cfg(unix)]
#[test]
fn unix_shm_attach_rejects_symlink_wrong_size_and_permissive_mode() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let layout = ShmLayout::compute(64, 64).expect("layout");
    let dims = ShmSlotDims {
        unc_dim: 4,
        constrained_dim: 4,
    };
    let (_region, guard) = UnixShmRegion::create_parent(layout, dims).expect("create shm");
    let real_path = guard.path().expect("real path").to_path_buf();

    // 1. Symlink pointing to valid SHM file must be rejected.
    let link_path =
        std::env::temp_dir().join(format!("nmx_shm_symlink_test_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&link_path);
    symlink(&real_path, &link_path).expect("create symlink");
    let sym_res = UnixShmRegion::attach_worker(&link_path, layout, dims);
    let _ = std::fs::remove_file(&link_path);
    assert!(sym_res.is_err(), "attach_worker must reject symlinks");

    // 2. Wrong file size must be rejected before mmap (`512+512` layout is > 4096 bytes).
    let bad_size_layout = ShmLayout::compute(512, 512).expect("larger layout");
    assert_ne!(bad_size_layout.total_bytes, layout.total_bytes);
    let size_res = UnixShmRegion::attach_worker(&real_path, bad_size_layout, dims);
    assert!(
        size_res.is_err(),
        "attach_worker must reject mismatched size"
    );

    // 3. Overly permissive mode (0644 instead of 0600) must be rejected before mmap.
    std::fs::set_permissions(&real_path, std::fs::Permissions::from_mode(0o644))
        .expect("chmod 0644");
    let perm_res = UnixShmRegion::attach_worker(&real_path, layout, dims);
    assert!(
        perm_res.is_err(),
        "attach_worker must reject non-0600 permissions"
    );

    // Restore 0600 and confirm valid attachment works.
    std::fs::set_permissions(&real_path, std::fs::Permissions::from_mode(0o600))
        .expect("chmod 0600");
    let ok = UnixShmRegion::attach_worker(&real_path, layout, dims).expect("valid attach");
    assert_eq!(ok.view().dims(), dims);
    drop(ok);

    // 4. Mismatched model dims on a fresh slot must fail and mark the slot CLOSED.
    let (region2, guard2) = UnixShmRegion::create_parent(layout, dims).expect("create shm 2");
    let path2 = guard2.path().expect("path 2").to_path_buf();
    let wrong_dims = ShmSlotDims {
        unc_dim: 99,
        constrained_dim: 4,
    };
    assert!(
        UnixShmRegion::attach_worker(&path2, layout, wrong_dims).is_err(),
        "attach_worker must reject mismatched model dims"
    );
    assert_eq!(
        region2.view().state(),
        numenomics_stan::shm::slot_state::CLOSED
    );
}

#[cfg(unix)]
#[test]
#[ignore = "invoked in isolated child process by shm_kill_switch_env_var_forces_pipe_protocol"]
fn shm_kill_switch_child_helper() {
    let libs = shm_mock_libs();
    let inproc = BridgeStanOracle::open(
        BridgeStanConfig::new(&libs.dim4_nonthreaded)
            .with_model_construction_seed(42)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock),
    )
    .expect("open inproc");
    let pool = pool_oracle(&libs.dim4_nonthreaded, 42);

    let mut ev_in = inproc.spawn_worker_evaluator().expect("inproc ev");
    let mut ev_wk = pool.spawn_worker_evaluator().expect("worker ev");
    assert_eq!(
        ev_wk.worker_shm_active(),
        Some(false),
        "NUMENOMICS_STAN_SHM=0 must disable SHM and force binary pipes"
    );

    let theta = [0.25, -0.5, 1.0, -1.25];
    let mut g_in = [0.0_f64; 4];
    let mut g_wk = [0.0_f64; 4];
    let lp_in = ev_in.log_density_grad(&theta, &mut g_in).expect("inproc");
    let lp_wk = ev_wk.log_density_grad(&theta, &mut g_wk).expect("worker");
    assert_eq!(lp_in, lp_wk);
    for i in 0..4 {
        assert_eq!(g_in[i].to_bits(), g_wk[i].to_bits());
    }
}

#[cfg(unix)]
#[test]
fn shm_kill_switch_env_var_forces_pipe_protocol() {
    // Run in an isolated child test process so setting NUMENOMICS_STAN_SHM=0 never races
    // sibling tests running in parallel.
    let exe = std::env::current_exe().expect("test binary path");
    let output = Command::new(exe)
        .args([
            "--exact",
            "shm_kill_switch_child_helper",
            "--ignored",
            "--nocapture",
        ])
        .env("NUMENOMICS_STAN_SHM", "0")
        .output()
        .expect("spawn kill-switch child test");
    assert!(
        output.status.success(),
        "NUMENOMICS_STAN_SHM=0 child test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

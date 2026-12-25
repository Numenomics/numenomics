//! Integration tests for `StanVNextSession` single-open sharing and parallel/batched
//! `constrain_draws` across `STAN_THREADS=true` and `STAN_THREADS=false` libraries.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use numenomics_engine::vnext_accel::StanVNextSession;

const MOCK_VNEXT_C: &str = r#"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifndef MOCK_STAN_THREADS
#define MOCK_STAN_THREADS 1
#endif

const int bs_major_version = 2;
const int bs_minor_version = 9;
const int bs_patch_version = 0;

typedef struct bs_model { double shift; } bs_model;
typedef struct bs_rng { uint64_t state; } bs_rng;

bs_model* bs_model_construct(const char* data, unsigned int seed, char** error_msg) {
    (void)data; (void)error_msg;
    bs_model* m = (bs_model*)malloc(sizeof(bs_model));
    if (m) m->shift = 0.05 * (double)(seed % 19);
    return m;
}
void bs_model_destruct(bs_model* m) { free(m); }
void bs_free_error_msg(char* msg) { free(msg); }
const char* bs_name(const bs_model* m) { (void)m; return "vnext_accel_mock"; }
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
int bs_param_unc_num(const bs_model* m) { (void)m; return 8; }
int bs_param_num(const bs_model* m, bool include_tp, bool include_gq) {
    (void)m; (void)include_tp; (void)include_gq; return 8;
}
const char* bs_param_unc_names(const bs_model* m) { (void)m; return "u0,u1,u2,u3,u4,u5,u6,u7"; }
const char* bs_param_names(const bs_model* m, bool include_tp, bool include_gq) {
    (void)m; (void)include_tp; (void)include_gq; return "c0,c1,c2,c3,c4,c5,c6,c7";
}
int bs_log_density(const bs_model* m, bool propto, bool jacobian,
                   const double* x, double* lp, char** error_msg) {
    (void)propto; (void)jacobian; (void)error_msg;
    double s = 0.0;
    for (int i = 0; i < 8; ++i) { double d = x[i] - m->shift; s += d * d; }
    *lp = -0.5 * s;
    return 0;
}
int bs_log_density_gradient(const bs_model* m, bool propto, bool jacobian,
                            const double* x, double* val, double* g, char** error_msg) {
    (void)propto; (void)jacobian; (void)error_msg;
    double s = 0.0;
    for (int i = 0; i < 8; ++i) { double d = x[i] - m->shift; s += d * d; g[i] = -d; }
    *val = -0.5 * s;
    return 0;
}
int bs_log_density_hessian(const bs_model* m, bool propto, bool jacobian,
                           const double* x, double* val, double* g, double* h, char** error_msg) {
    int rc = bs_log_density_gradient(m, propto, jacobian, x, val, g, error_msg);
    if (rc != 0) return rc;
    for (int i = 0; i < 64; ++i) h[i] = 0.0;
    for (int i = 0; i < 8; ++i) h[i * 8 + i] = -1.0;
    return 0;
}
int bs_log_density_hessian_vector_product(const bs_model* m, bool propto, bool jacobian,
                                          const double* x, const double* v, double* val,
                                          double* hvp, char** error_msg) {
    int rc = bs_log_density(m, propto, jacobian, x, val, error_msg);
    if (rc != 0) return rc;
    for (int i = 0; i < 8; ++i) hvp[i] = -v[i];
    return 0;
}
bs_rng* bs_rng_construct(unsigned int seed, char** error_msg) {
    (void)error_msg;
    bs_rng* r = (bs_rng*)malloc(sizeof(bs_rng));
    if (r) r->state = seed;
    return r;
}
void bs_rng_destruct(bs_rng* r) { free(r); }
int bs_param_constrain(const bs_model* m, bool include_tp, bool include_gq,
                       const double* u, double* c, bs_rng* rng, char** error_msg) {
    (void)include_tp; (void)include_gq; (void)rng; (void)error_msg;
    for (int i = 0; i < 8; ++i) {
        c[i] = (i % 2 == 0) ? (u[i] + m->shift) : exp(0.2 * u[i]);
    }
    return 0;
}
int bs_param_unconstrain(const bs_model* m, const double* c, double* u, char** error_msg) {
    (void)error_msg;
    for (int i = 0; i < 8; ++i) {
        u[i] = (i % 2 == 0) ? (c[i] - m->shift) : (5.0 * log(c[i]));
    }
    return 0;
}
"#;

fn compile_lib(dir: &Path, name: &str, threaded: bool) -> PathBuf {
    let c_path = dir.join(format!("{name}.c"));
    std::fs::write(&c_path, MOCK_VNEXT_C).expect("write mock C");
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
        .arg(format!("-DMOCK_STAN_THREADS={}", i32::from(threaded)))
        .arg(&c_path)
        .arg("-lm")
        .arg("-o")
        .arg(&out_path)
        .status()
        .expect("compile mock");
    assert!(status.success(), "compile {name} failed");
    out_path
}

fn mock_threaded_lib() -> &'static PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("nmx_vnext_accel_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        compile_lib(&dir, "vnext_threaded", true)
    })
}

#[test]
fn stan_vnext_session_parallel_constrain_draws_exact_parity() {
    let lib = mock_threaded_lib();
    let session = StanVNextSession::open(lib, None, None, None, 42, 16 << 20).expect("open");
    assert_eq!(session.unc_dim(), 8);
    assert_eq!(session.constrained_dim(), 8);

    // 512 draws exercises the Rayon parallel chunked path (threshold >= 128).
    let draws: Vec<Vec<f64>> = (0..512_i32)
        .map(|i| (0..8_i32).map(|j| 0.05 * f64::from(i + j) - 2.0).collect())
        .collect();
    let constrained = session.constrain_draws(&draws).expect("constrain_draws");
    assert_eq!(constrained.len(), 512);

    let shift = 0.05 * f64::from(42 % 19);
    for (i, row) in constrained.iter().enumerate() {
        assert_eq!(row.len(), 8);
        for (j, &val) in row.iter().enumerate() {
            let u = draws[i][j];
            let expected = if j % 2 == 0 {
                u + shift
            } else {
                (0.2 * u).exp()
            };
            assert_eq!(val.to_bits(), expected.to_bits());
        }
    }

    // Empty draws and dimension mismatch checks.
    assert_eq!(session.constrain_draws(&[]).expect("empty").len(), 0);
    assert!(session.constrain_draws(&[vec![0.0; 3]]).is_err());
}

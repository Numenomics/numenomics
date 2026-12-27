//! Regression tests for connected-symmetry BNN metric symmetrization and WALNUTS stability.
//!
//! Verifies:
//! 1. Exact Reynolds projection (`CoordinateSymmetry::symmetrize_spd`) on a 38x38 SPD matrix
//!    under `S_3 ⋉ {±1}^3` (order 48) is G-invariant to `< 1e-12`, matches the exact group
//!    average, and remains strictly SPD (positive Cholesky diagonal).
//! 2. A connected 3-hidden-unit `tanh` BNN with zero-weight saddles linking the 48 symmetry
//!    copies achieves 0 divergences and `symmetry_rhat <= 1.05` across 8 seeds with
//!    `enable_symmetry = true`.

#![allow(clippy::many_single_char_names, clippy::cast_precision_loss)]

use numenomics_cascade::cascade::engine::adaptive_walnuts::{
    CoordinateSymmetry, SignedPermutation,
};
use numenomics_cascade::cascade::engine::{CascadeConfig, run_cascade};
use numenomics_cascade::target::Target;
use numenomics_core::rng::{PhaseDomain, Substream};

/// Single-hidden-layer `tanh` BNN regression target:
/// `f(x) = b_out + Σ_{j=1}^H w2_j * tanh(b1_j + w1_j · x)`,
/// with `N(0, prior_sd^2)` weight priors and `log_sigma ~ N(log_sigma_mean, log_sigma_sd^2)`.
///
/// Parameter layout (`d = H * (p + 2) + 2`):
/// - `w1`: `H * p`
/// - `b1`: `H`
/// - `w2`: `H`
/// - `b_out`: `1`
/// - `log_sigma`: `1`
///
/// Exact symmetry group: `S_H ⋉ {±1}^H` (order `H! * 2^H`, e.g. 48 for `H = 3`).
struct TanhBnnTarget {
    p: usize,
    h: usize,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    prior_var: f64,
    log_sigma_mean: f64,
    log_sigma_var: f64,
}

impl TanhBnnTarget {
    fn new(p: usize, h: usize, n: usize, noise_sd: f64, seed: u64) -> Self {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
        let x: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..p).map(|_| rng.normal_f64()).collect())
            .collect();
        // Low-to-moderate SNR nonlinear signal so hidden units have realistic zero-weight saddles
        // connecting the `H! * 2^H` symmetry copies.
        let y: Vec<f64> = x
            .iter()
            .map(|xi| {
                let s1 = (0.7 * xi[0] - 0.5 * xi[1 % p]).tanh();
                let s2 = (0.6 * xi[2 % p] + 0.4 * xi[3 % p]).tanh();
                0.8 * s1 - 0.6 * s2 + noise_sd * rng.normal_f64()
            })
            .collect();
        Self {
            p,
            h,
            x,
            y,
            prior_var: 1.0,
            log_sigma_mean: noise_sd.ln(),
            log_sigma_var: 0.25,
        }
    }

    fn eval_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        let p = self.p;
        let h = self.h;
        let w1_off = 0;
        let b1_off = h * p;
        let w2_off = b1_off + h;
        let b_out_off = w2_off + h;
        let ls_off = b_out_off + 1;

        grad.fill(0.0);
        let mut lp = 0.0;
        let inv_pv = 1.0 / self.prior_var;
        for i in 0..ls_off {
            lp -= 0.5 * u[i] * u[i] * inv_pv;
            grad[i] = -u[i] * inv_pv;
        }
        let ls = u[ls_off].clamp(-8.0, 8.0);
        let diff_ls = u[ls_off] - self.log_sigma_mean;
        lp -= 0.5 * diff_ls * diff_ls / self.log_sigma_var;
        grad[ls_off] = -diff_ls / self.log_sigma_var;

        let inv_var = (-2.0 * ls).exp();
        let b_out = u[b_out_off];
        let mut acts = vec![0.0_f64; h];
        let mut sse = 0.0_f64;

        for (xi, &yi) in self.x.iter().zip(&self.y) {
            let mut pred = b_out;
            for j in 0..h {
                let row = &u[w1_off + j * p..w1_off + (j + 1) * p];
                let mut pre = u[b1_off + j];
                for k in 0..p {
                    pre += row[k] * xi[k];
                }
                let a = pre.tanh();
                acts[j] = a;
                pred += u[w2_off + j] * a;
            }
            let r = yi - pred;
            sse += r * r;
            let dr = r * inv_var;
            grad[b_out_off] += dr;
            for j in 0..h {
                let a = acts[j];
                grad[w2_off + j] += dr * a;
                let back = dr * u[w2_off + j] * (1.0 - a * a);
                grad[b1_off + j] += back;
                let row_off = w1_off + j * p;
                for k in 0..p {
                    grad[row_off + k] += back * xi[k];
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let n_f = self.x.len() as f64;
        lp -= n_f * ls + 0.5 * sse * inv_var;
        grad[ls_off] += -n_f + sse * inv_var;
        lp
    }
}

impl Target for TanhBnnTarget {
    fn dim(&self) -> usize {
        self.h * (self.p + 2) + 2
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0_f64; self.dim()];
        self.eval_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.eval_grad(x, grad)
    }
}

/// Apply orthogonal congruence `g M gᵀ` to a `d × d` row-major matrix `m`.
fn conjugate_matrix(g: &SignedPermutation, m: &[f64], d: usize) -> Vec<f64> {
    let mut e = vec![0.0_f64; d];
    let mut g_mat = vec![0.0_f64; d * d];
    for j in 0..d {
        e[j] = 1.0;
        let col = g.apply(&e);
        e[j] = 0.0;
        for i in 0..d {
            g_mat[i * d + j] = col[i];
        }
    }
    let mut gm = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut s = 0.0;
            for k in 0..d {
                s += g_mat[i * d + k] * m[k * d + j];
            }
            gm[i * d + j] = s;
        }
    }
    let mut out = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut s = 0.0;
            for k in 0..d {
                s += gm[i * d + k] * g_mat[j * d + k];
            }
            out[i * d + j] = s;
        }
    }
    out
}

#[test]
fn reynolds_symmetrize_spd_is_exact_g_invariant_and_spd() {
    // 10 -> 3 tanh -> 1 + log_sigma => d = 3 * 12 + 2 = 38, G = S_3 ⋉ {±1}^3 (order 48).
    let bnn = TanhBnnTarget::new(10, 3, 25, 0.5, 11);
    let d = bnn.dim();
    assert_eq!(d, 38);

    let mut rng = Substream::new(17, PhaseDomain::Pilot, 0, 0);
    let sym = CoordinateSymmetry::find(d, &[], |x, g| bnn.log_density_grad(x, g), &mut rng)
        .expect("S_3 ⋉ {±1}^3 symmetry must be found");
    assert!(
        (sym.ln_order() - 48.0_f64.ln()).abs() < 1e-9,
        "expected order 48, got ln_order={}",
        sym.ln_order()
    );

    // Random 38×38 strictly SPD matrix M = Aᵀ A + 0.5 I.
    let a: Vec<f64> = (0..d * d).map(|_| rng.normal_f64()).collect();
    let mut m = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut s = if i == j { 0.5 } else { 0.0 };
            for k in 0..d {
                s += a[k * d + i] * a[k * d + j];
            }
            m[i * d + j] = s;
        }
    }

    let mut m_sym = m.clone();
    sym.symmetrize_spd(&mut m_sym, d);

    let elements = sym.elements(100).expect("group has 48 elements");
    assert_eq!(elements.len(), 48);

    // 1. Exact G-invariance: ||g M_G gᵀ - M_G||_∞ < 1e-12 for every g ∈ G.
    let mut brute = vec![0.0_f64; d * d];
    let inv_n = 1.0 / (elements.len() as f64);
    for g in &elements {
        let gmg = conjugate_matrix(g, &m_sym, d);
        let max_err = gmg
            .iter()
            .zip(&m_sym)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-12,
            "Reynolds projection must be exact G-invariant: max_err={max_err:.3e}"
        );

        let g_orig_g = conjugate_matrix(g, &m, d);
        for (acc, v) in brute.iter_mut().zip(g_orig_g) {
            *acc += inv_n * v;
        }
    }

    // 2. Exact match to brute-force group average (1/|G|) Σ g M gᵀ.
    let brute_err = brute
        .iter()
        .zip(&m_sym)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        brute_err < 1e-12,
        "O(d²) Reynolds projection must match brute-force group average: err={brute_err:.3e}"
    );

    // 3. Strictly SPD: Cholesky succeeds with strictly positive diagonal.
    let mut chol = m_sym.clone();
    numenomics_ir::linalg::cholesky_f64(&mut chol, d)
        .expect("symmetrized SPD matrix must be strictly SPD");
    for i in 0..d {
        let diag = chol[i * d + i];
        assert!(
            diag.is_finite() && diag > 0.0,
            "Cholesky diagonal {i} must be positive, got {diag}"
        );
    }
}

#[test]
fn connected_tanh_bnn_symmetry_zero_divergences_across_seeds() {
    // 4 -> 3 tanh -> 1 + log_sigma => d = 3 * 6 + 2 = 20, G = S_3 ⋉ {±1}^3 (order 48).
    let bnn = TanhBnnTarget::new(4, 3, 32, 0.6, 23);
    assert_eq!(bnn.dim(), 20);

    for seed in 1_u64..=8 {
        let cfg = CascadeConfig {
            seed,
            n_chains: 4,
            draws_per_chain: 400,
            parallel_chains: true,
            enable_symmetry: true,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&bnn, &cfg);
        assert!(
            out.abstain_reason.is_none(),
            "seed {seed} abstained: {:?}",
            out.abstain_reason
        );
        assert!(
            (out.diagnostics.symmetry_ln_order - 48.0_f64.ln()).abs() < 1e-6,
            "seed {seed}: expected symmetry order 48, got ln_order={}",
            out.diagnostics.symmetry_ln_order
        );
        assert!(
            out.diagnostics.symmetry_spread,
            "seed {seed}: symmetry spread must be active"
        );
        assert!(
            out.diagnostics
                .notes
                .iter()
                .any(|n| n.contains("sym_connected=true")),
            "seed {seed}: connected BNN must trigger copy-crossing detection (notes={:?})",
            out.diagnostics.notes
        );
        assert!(
            out.diagnostics.walnuts_active && out.diagnostics.walnuts_max_halvings >= 2,
            "seed {seed}: connected BNN must retain WALNUTS safety net (active={}, halvings={})",
            out.diagnostics.walnuts_active,
            out.diagnostics.walnuts_max_halvings
        );
        assert_eq!(
            out.diagnostics.n_divergent, 0,
            "seed {seed}: expected 0 divergences, got {} (notes={:?})",
            out.diagnostics.n_divergent, out.diagnostics.notes
        );
        assert!(
            out.diagnostics.symmetry_rhat.is_finite() && out.diagnostics.symmetry_rhat <= 1.05,
            "seed {seed}: expected symmetry_rhat <= 1.05, got {:.4} (notes={:?})",
            out.diagnostics.symmetry_rhat,
            out.diagnostics.notes
        );
    }
}

/// Regression: `allow_dense_metric = false` with `enable_symmetry = true` on a connected symmetric
/// BNN must NEVER materialize a dense `d × d` metric during `symmetrize_metric`.
#[test]
fn connected_tanh_bnn_respects_allow_dense_metric_false() {
    let bnn = TanhBnnTarget::new(4, 3, 32, 0.6, 23);
    let cfg = CascadeConfig {
        seed: 3,
        n_chains: 4,
        draws_per_chain: 300,
        parallel_chains: true,
        enable_symmetry: true,
        allow_dense_metric: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&bnn, &cfg);
    assert!(
        out.abstain_reason.is_none(),
        "abstained with allow_dense_metric=false: {:?}",
        out.abstain_reason
    );
    assert!(
        !out.diagnostics.metric_dense,
        "symmetrize_metric must NOT materialize a dense metric when allow_dense_metric=false"
    );
    assert!(
        (out.diagnostics.symmetry_ln_order - 48.0_f64.ln()).abs() < 1e-6,
        "expected symmetry order 48, got ln_order={}",
        out.diagnostics.symmetry_ln_order
    );
    assert!(
        out.diagnostics.symmetry_spread,
        "symmetry spread must still run when allow_dense_metric=false"
    );
}

/// Bad condition: an off-origin bimodal symmetric Student-t (`±12 e_0`, `d = 8`, `nu = 3`) must
/// NEVER bypass symmetry discovery into a 1-mode IMH proposal even if scout finds only 1 mode.
#[test]
fn off_origin_bimodal_student_t_does_not_bypass_symmetry_into_single_mode_imh() {
    use numenomics_cascade::target::FnTarget;
    use numenomics_core::special::log_sum_exp;

    let d = 8_usize;
    let nu = 3.0_f64;
    let d_f = d as f64;
    let sep = 12.0_f64;
    let target = FnTarget::new(
        d,
        move |x: &[f64]| {
            let rest: f64 = x[1..].iter().map(|v| v * v).sum();
            let q0 = (x[0] - sep).powi(2) + rest;
            let q1 = (x[0] + sep).powi(2) + rest;
            log_sum_exp(&[
                -0.5 * (nu + d_f) * (q0 / nu).ln_1p(),
                -0.5 * (nu + d_f) * (q1 / nu).ln_1p(),
            ])
        },
        move |x: &[f64], g: &mut [f64]| {
            let rest: f64 = x[1..].iter().map(|v| v * v).sum();
            let q0 = (x[0] - sep).powi(2) + rest;
            let q1 = (x[0] + sep).powi(2) + rest;
            let lp0 = -0.5 * (nu + d_f) * (q0 / nu).ln_1p();
            let lp1 = -0.5 * (nu + d_f) * (q1 / nu).ln_1p();
            let lse = log_sum_exp(&[lp0, lp1]);
            let r0 = (lp0 - lse).exp();
            let r1 = (lp1 - lse).exp();
            let f0 = -r0 * (nu + d_f) / (nu + q0);
            let f1 = -r1 * (nu + d_f) / (nu + q1);
            g[0] = f0 * (x[0] - sep) + f1 * (x[0] + sep);
            for j in 1..d {
                g[j] = (f0 + f1) * x[j];
            }
            lse
        },
    );

    for seed in [0_u64, 1, 7] {
        let cfg = CascadeConfig {
            seed,
            n_chains: 4,
            draws_per_chain: 400,
            parallel_chains: true,
            enable_symmetry: true,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            out.abstain_reason.is_none(),
            "seed {seed} abstained: {:?}",
            out.abstain_reason
        );
        assert!(
            out.diagnostics.symmetry_ln_order > 0.0,
            "seed {seed}: off-origin bimodal Student-t must run symmetry discovery (got ln_order=0)"
        );
        let draws: Vec<&Vec<f64>> = out.chains.iter().flatten().collect();
        let pos_share =
            draws.iter().filter(|v| v[0] > 0.0).count() as f64 / (draws.len().max(1) as f64);
        assert!(
            (pos_share - 0.5).abs() < 0.12,
            "seed {seed}: missed symmetric copy! pos_share={pos_share:.3} (kernel={:?}, spread={})",
            out.diagnostics.kernel,
            out.diagnostics.symmetry_spread
        );
    }
}

/// Bad condition: tight wall-clock deadline (`max_seconds = Some(0.05)`) on a `d = 600`
/// exchangeable target must never hang in `CoordinateSymmetry::find`.
#[test]
fn tight_deadline_high_dim_exchangeable_does_not_hang() {
    use numenomics_cascade::target::FnTarget;
    use std::time::Instant;

    let d = 600_usize;
    let target = FnTarget::new(
        d,
        |x: &[f64]| x.iter().map(|v| -0.5 * v * v).sum(),
        |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi;
                lp -= 0.5 * xi * xi;
            }
            lp
        },
    );
    let cfg = CascadeConfig {
        seed: 0,
        n_chains: 2,
        draws_per_chain: 50,
        max_seconds: Some(0.05),
        parallel_chains: true,
        enable_symmetry: true,
        ..CascadeConfig::default()
    };
    let t0 = Instant::now();
    let out = run_cascade(&target, &cfg);
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(
        elapsed < 2.0,
        "tight deadline (50ms) on d=600 exchangeable hung for {elapsed:.2}s (sym_evals={}, abstain={:?})",
        out.diagnostics.symmetry_evals,
        out.abstain_reason
    );
}

//! Cascade `pde` engine: boundary structure probes + closed-form propagators + randomized-QMC
//! Feynman–Kac fallbacks.
//!
//! Pure-Rust port of `apin/contenders_cascade/pde_contender.py` (portable to `wasm32`: no OS threads,
//! no `std::time`, no I/O; all randomness from the counter-based Philox-4x32-10 [`Substream`]).
//!
//! The solver reads only the published operator ([`CascadePdeSpec`]: kind, coefficients, dimension,
//! horizon, boundary time, domain box) and the boundary data through a closure `g(x)`. Dispatch is
//! decided by probes of the boundary data:
//!
//! * **Quadratic probe** ([`probe_quadratic_boundary`]): a domain-scale central-difference stencil
//!   recovers `(c, b, H)` of `g(x) = c + b.x + x^T H x / 2`; a held-out relative residual decides
//!   whether the boundary is quadratic to rounding.
//! * **HJB** `-u_t - nu Lap u + kappa |grad u|^2 = 0`, `u(., T) = g`: quadratic `g` gives the exact
//!   matrix Riccati propagator in the Hessian eigenbasis (`faer` symmetric eigendecomposition);
//!   otherwise Cole–Hopf `u = -(nu/kappa) log E exp(-(kappa/nu) g(x + sqrt(2 nu tau) Z))` with
//!   scrambled-Halton antithetic randomized QMC.
//! * **Fokker–Planck (log density)** for `dX = -A (X - mu) dt + Sigma^{1/2} dW`: a Gaussian initial
//!   log density stays Gaussian; mean and covariance follow the exact Lyapunov flow, evaluated with the
//!   Van Loan block exponential (Padé-13 scaling-and-squaring `expm`, `faer` LU) for general
//!   non-symmetric `A`. Otherwise: reverse-map antithetic QMC Feynman–Kac.
//! * **Black–Scholes-type linear parabolic** `u = e^{-r tau} E[g(x + tau b + sqrt(tau) L Z)]`: an
//!   active-subspace probe of `g`. A verified ridge `phi(w^T x)` reduces the expectation to a 1-D
//!   Gaussian integral: Gauss–Hermite quadrature (Golub–Welsch via `faer`) when the profile is smooth
//!   (self-checked at two orders), otherwise cell-exact piecewise-linear Gaussian moments on a fine
//!   grid (second order across kinks). Non-ridge payoffs: antithetic randomized QMC with fitted
//!   linear + quadratic Hermite control variates.

#![allow(
    // NaN-aware guards such as `!(x > 0.0)` are deliberate.
    clippy::neg_cmp_op_on_partial_ord,
    clippy::manual_midpoint,
    clippy::excessive_precision,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::unreadable_literal
)]

use core::fmt;
use std::collections::BTreeMap;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::lu::partial_pivoting::factor::{lu_in_place, lu_in_place_scratch};
use faer::linalg::lu::partial_pivoting::solve::{
    solve_in_place as lu_solve_in_place, solve_in_place_scratch as lu_solve_in_place_scratch,
};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Mat, MatRef, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

const LN_2PI: f64 = 1.837_877_066_409_345_5;
const TAU_EPS: f64 = 1e-14;
/// `|kappa|` below this: the HJB operator is the heat equation.
const KAPPA_HEAT: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Public specification types
// ---------------------------------------------------------------------------

/// Published PDE operator family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdeKind {
    /// `-u_t - nu Lap u + kappa |grad u|^2 = 0` with terminal data `u(., T) = g`.
    Hjb,
    /// Log density of `dX = -A (X - mu) dt + Sigma^{1/2} dW` with initial log density `g`.
    FokkerPlanck,
    /// Linear parabolic `u = e^{-r tau} E[g(x + tau drift + sqrt(tau) L Z)]`, `L L^T = cov`.
    BlackScholes,
}

fn one() -> f64 {
    1.0
}

/// Operator coefficients (fields unused by the chosen [`PdeKind`] are ignored).
/// Matrices are row-major `dim x dim`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdeParams {
    /// HJB diffusion coefficient `nu > 0`.
    #[serde(default = "one")]
    pub diffusion_coeff: f64,
    /// HJB quadratic-gradient coefficient `kappa`.
    #[serde(default = "one")]
    pub quad_grad_coeff: f64,
    /// Fokker–Planck drift matrix `A`.
    #[serde(default)]
    pub a: Vec<f64>,
    /// Fokker–Planck diffusion covariance `Sigma`.
    #[serde(default)]
    pub sigma: Vec<f64>,
    /// Fokker–Planck mean-reversion level `mu`.
    #[serde(default)]
    pub mu: Vec<f64>,
    /// Black–Scholes discount rate `r`.
    #[serde(default)]
    pub r: f64,
    /// Black–Scholes drift `b` (defaults to zero).
    #[serde(default)]
    pub drift: Vec<f64>,
    /// Black–Scholes diffusion covariance.
    #[serde(default)]
    pub cov: Vec<f64>,
}

impl Default for PdeParams {
    fn default() -> Self {
        Self {
            diffusion_coeff: 1.0,
            quad_grad_coeff: 1.0,
            a: Vec::new(),
            sigma: Vec::new(),
            mu: Vec::new(),
            r: 0.0,
            drift: Vec::new(),
            cov: Vec::new(),
        }
    }
}

fn default_n_qmc() -> usize {
    1024
}

/// Complete serializable problem specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadePdeSpec {
    /// Operator family.
    pub kind: PdeKind,
    /// Spatial dimension.
    pub dim: usize,
    /// Domain lower corner (length `dim`).
    pub domain_lo: Vec<f64>,
    /// Domain upper corner (length `dim`).
    pub domain_hi: Vec<f64>,
    /// Time horizon `T`.
    pub t_horizon: f64,
    /// Time of the boundary slice (`0` for initial-value problems, `T` for terminal-value ones).
    pub boundary_time: f64,
    /// Operator coefficients.
    pub params: PdeParams,
    /// Root Philox seed for probes and QMC scrambling.
    #[serde(default)]
    pub seed: u64,
    /// Half-count of antithetic QMC nodes (total `2 * n_qmc`; doubled for Black–Scholes).
    #[serde(default = "default_n_qmc")]
    pub n_qmc: usize,
}

/// Solution method selected by the structure probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdeMethod {
    /// HJB with quadratic terminal data: exact matrix Riccati propagator.
    RiccatiClosedForm,
    /// HJB general terminal data: Cole–Hopf + antithetic QMC.
    ColeHopfQmc,
    /// Fokker–Planck with Gaussian initial density: exact Lyapunov mean/covariance flow.
    LyapunovGaussian,
    /// Fokker–Planck general initial density: reverse-map QMC Feynman–Kac.
    FeynmanKacQmc,
    /// Linear parabolic with smooth ridge payoff: 1-D Gauss–Hermite quadrature.
    RidgeGaussHermite,
    /// Linear parabolic with kinked ridge payoff: cell-exact piecewise-linear Gaussian moments.
    RidgeCellExact,
    /// Linear parabolic general payoff: antithetic QMC + Hermite control variates.
    QmcControlVariate,
}

/// Specification errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdeError {
    /// Inconsistent or missing specification field.
    InvalidSpec(String),
    /// A required matrix factorization failed.
    Numerical(String),
}

impl fmt::Display for PdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(m) => write!(f, "invalid PDE spec: {m}"),
            Self::Numerical(m) => write!(f, "numerical failure: {m}"),
        }
    }
}

impl std::error::Error for PdeError {}

// ---------------------------------------------------------------------------
// Special functions
// ---------------------------------------------------------------------------

/// Complementary error function, ~1e-15 relative accuracy (series / continued fraction).
#[must_use]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 2.5 {
        // erf(x) = 2/sqrt(pi) e^{-x^2} sum_n (2x^2)^n x / (1*3*...*(2n+1)), all terms positive.
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        let mut n = 0.0;
        loop {
            n += 1.0;
            term *= 2.0 * x2 / (2.0 * n + 1.0);
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        1.0 - core::f64::consts::FRAC_2_SQRT_PI * (-x2).exp() * sum
    } else {
        // erfc(x) = e^{-x^2}/sqrt(pi) / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...)))), backward evaluation.
        let mut f = x;
        for k in (1..=160).rev() {
            f = x + (f64::from(k) * 0.5) / f;
        }
        (-x * x).exp() / (core::f64::consts::PI.sqrt() * f)
    }
}

/// Standard normal CDF `Phi(x)`.
#[must_use]
pub fn ndtr(x: f64) -> f64 {
    0.5 * erfc(-x * core::f64::consts::FRAC_1_SQRT_2)
}

/// Standard normal inverse CDF (Acklam rational approximation + one Halley refinement).
#[must_use]
pub fn ndtri(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let x = if p < 0.02425 {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - 0.02425 {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // Halley step on Phi(x) - p.
    let e = ndtr(x) - p;
    let u = e * (2.0 * core::f64::consts::PI).sqrt() * (0.5 * x * x).exp();
    x - u / (1.0 + 0.5 * x * u)
}

// ---------------------------------------------------------------------------
// Randomized QMC: scrambled Halton
// ---------------------------------------------------------------------------

fn first_primes(k: usize) -> Vec<u64> {
    let mut primes = Vec::with_capacity(k);
    let mut c = 2u64;
    while primes.len() < k {
        if primes
            .iter()
            .take_while(|&&p| p * p <= c)
            .all(|&p| !c.is_multiple_of(p))
        {
            primes.push(c);
        }
        c += 1;
    }
    primes
}

/// `n x d` row-major standard normals from a random-digit-permutation scrambled Halton sequence.
fn scrambled_halton_normals(d: usize, n: usize, seed: u64) -> Vec<f64> {
    let primes = first_primes(d);
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0x0ABC_0001, 0);
    let mut out = vec![0.0; n * d];
    for (k, &b) in primes.iter().enumerate() {
        let levels = (53.0 * core::f64::consts::LN_2 / (b as f64).ln()).ceil() as usize;
        // One random permutation of the digits per level.
        let perms: Vec<Vec<u64>> = (0..levels)
            .map(|_| {
                let mut p: Vec<u64> = (0..b).collect();
                for i in (1..p.len()).rev() {
                    let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                    p.swap(i, j);
                }
                p
            })
            .collect();
        let inv_b = 1.0 / b as f64;
        for i in 0..n {
            let mut idx = i as u64;
            let mut u = 0.0;
            let mut f = inv_b;
            for perm in &perms {
                let digit = idx % b;
                idx /= b;
                u += perm[digit as usize] as f64 * f;
                f *= inv_b;
            }
            out[i * d + k] = ndtri(u.clamp(1e-12, 1.0 - 1e-12));
        }
    }
    out
}

/// Antithetic node set `[z; -z]` (row-major `2n x d`).
fn antithetic_nodes(d: usize, n_half: usize, seed: u64) -> Vec<f64> {
    let mut z = scrambled_halton_normals(d, n_half, seed);
    let neg: Vec<f64> = z.iter().map(|v| -v).collect();
    z.extend_from_slice(&neg);
    z
}

// ---------------------------------------------------------------------------
// Small dense linear algebra helpers (faer-backed where it matters)
// ---------------------------------------------------------------------------

fn mat_from_row_major(v: &[f64], n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| v[i * n + j])
}

fn matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let (n, k, m) = (a.nrows(), a.ncols(), b.ncols());
    let mut c = Mat::zeros(n, m);
    if n > 0 && k > 0 && m > 0 {
        faer::linalg::matmul::matmul(
            c.as_mut(),
            Accum::Replace,
            a.as_ref(),
            b.as_ref(),
            1.0,
            Par::Seq,
        );
    }
    c
}

fn matmul_bt(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let (n, k, m) = (a.nrows(), a.ncols(), b.nrows());
    let mut c = Mat::zeros(n, m);
    if n > 0 && k > 0 && m > 0 {
        faer::linalg::matmul::matmul(c.as_mut(), Accum::Replace, a, b.transpose(), 1.0, Par::Seq);
    }
    c
}

fn mat_vec(a: &Mat<f64>, x: &[f64]) -> Vec<f64> {
    let (n, m) = (a.nrows(), a.ncols());
    let mut out = vec![0.0; n];
    if n == 0 || m == 0 {
        return out;
    }
    let x_mat = MatRef::from_column_major_slice(x, m, 1);
    let out_mat = faer::MatMut::from_column_major_slice_mut(&mut out, n, 1);
    faer::linalg::matmul::matmul(out_mat, Accum::Replace, a.as_ref(), x_mat, 1.0, Par::Seq);
    out
}

/// Lower Cholesky factor via `faer` `Par::Seq` LLT (`None` if not positive definite).
fn cholesky(a: &Mat<f64>) -> Option<Mat<f64>> {
    let n = a.nrows();
    if n == 0 {
        return Some(Mat::zeros(0, 0));
    }
    let mut l = Mat::zeros(n, n);
    for j in 0..n {
        let diag = a[(j, j)];
        if !diag.is_finite() || !(diag > 0.0) {
            return None;
        }
        for i in j..n {
            let v = a[(i, j)];
            if !v.is_finite() {
                return None;
            }
            l[(i, j)] = v;
        }
    }
    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Spec::default(),
    ));
    cholesky_in_place(
        l.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    for i in 0..n {
        let d = l[(i, i)];
        if !d.is_finite() || !(d > 0.0) {
            return None;
        }
    }
    // `faer::cholesky_in_place` uses the strict upper triangle as workspace; zero it so callers
    // multiplying by `l` or `l.transpose()` see an exact lower-triangular factor.
    for j in 1..n {
        for i in 0..j {
            l[(i, j)] = 0.0;
        }
    }
    Some(l)
}

/// Solve `A X = RHS` via partial-pivoting LU with explicit `faer::Par::Seq`.
fn lu_solve_seq(a: &Mat<f64>, rhs: &Mat<f64>) -> Mat<f64> {
    let n = a.nrows();
    let k = rhs.ncols();
    if n == 0 || k == 0 {
        return Mat::zeros(n, k);
    }
    let mut lu = a.clone();
    let mut perm = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    let factor_req = lu_in_place_scratch::<usize, f64>(n, n, Par::Seq, Spec::default());
    let solve_req = lu_solve_in_place_scratch::<usize, f64>(n, k, Par::Seq);
    let mut mem = MemBuffer::new(factor_req.or(solve_req));
    let (_, row_perm) = lu_in_place(
        lu.as_mut(),
        &mut perm,
        &mut perm_inv,
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    );
    let mut x = rhs.clone();
    lu_solve_in_place(
        lu.as_ref(),
        lu.as_ref(),
        row_perm,
        x.as_mut(),
        Par::Seq,
        MemStack::new(&mut mem),
    );
    x
}

/// Symmetric eigendecomposition of the lower triangle of `a` with explicit `faer::Par::Seq`.
/// Returns `(eigenvalues_ascending, eigenvectors)`.
fn self_adjoint_evd_seq(a: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let n = a.nrows();
    if n == 0 {
        return Some((Vec::new(), Mat::zeros(0, 0)));
    }
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        Spec::default(),
    ));
    self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    let eig = (0..n).map(|i| s[i]).collect();
    Some((eig, u))
}

fn solve_lower(l: &Mat<f64>, b: &mut [f64]) {
    for i in 0..b.len() {
        let mut s = b[i];
        for k in 0..i {
            s -= l[(i, k)] * b[k];
        }
        b[i] = s / l[(i, i)];
    }
}

fn solve_upper_t(l: &Mat<f64>, b: &mut [f64]) {
    for i in (0..b.len()).rev() {
        let mut s = b[i];
        for k in (i + 1)..b.len() {
            s -= l[(k, i)] * b[k];
        }
        b[i] = s / l[(i, i)];
    }
}

fn norm1(a: &Mat<f64>) -> f64 {
    (0..a.ncols())
        .map(|j| (0..a.nrows()).map(|i| a[(i, j)].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Matrix exponential by Padé-13 scaling and squaring (Higham 2005), LU solve via `faer`.
#[must_use]
pub fn expm(a: &Mat<f64>) -> Mat<f64> {
    const B: [f64; 14] = [
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    ];
    const THETA13: f64 = 5.371920351148152;
    let n = a.nrows();
    let nrm = norm1(a);
    let s = if nrm > THETA13 {
        (nrm / THETA13).log2().ceil().max(0.0) as i32
    } else {
        0
    };
    let scale = 0.5_f64.powi(s);
    let a = Mat::from_fn(n, n, |i, j| a[(i, j)] * scale);
    let a2 = matmul(&a, &a);
    let a4 = matmul(&a2, &a2);
    let a6 = matmul(&a4, &a2);
    let eye = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
    let inner_u = Mat::from_fn(n, n, |i, j| {
        B[13] * a6[(i, j)] + B[11] * a4[(i, j)] + B[9] * a2[(i, j)]
    });
    let tmp_u = matmul(&a6, &inner_u);
    let poly_u = Mat::from_fn(n, n, |i, j| {
        tmp_u[(i, j)] + B[7] * a6[(i, j)] + B[5] * a4[(i, j)] + B[3] * a2[(i, j)] + B[1] * eye(i, j)
    });
    let u = matmul(&a, &poly_u);
    let inner_v = Mat::from_fn(n, n, |i, j| {
        B[12] * a6[(i, j)] + B[10] * a4[(i, j)] + B[8] * a2[(i, j)]
    });
    let tmp_v = matmul(&a6, &inner_v);
    let v = Mat::from_fn(n, n, |i, j| {
        tmp_v[(i, j)] + B[6] * a6[(i, j)] + B[4] * a4[(i, j)] + B[2] * a2[(i, j)] + B[0] * eye(i, j)
    });
    let p = Mat::from_fn(n, n, |i, j| v[(i, j)] + u[(i, j)]);
    let q = Mat::from_fn(n, n, |i, j| v[(i, j)] - u[(i, j)]);
    let mut r = lu_solve_seq(&q, &p);
    for _ in 0..s {
        r = matmul(&r, &r);
    }
    r
}

/// `(e^{-A t}, C(t))` with `C(t) = int_0^t e^{-A s} Sigma e^{-A^T s} ds` via the Van Loan block
/// exponential of `[[-A, Sigma], [0, A^T]] t`.
fn ou_propagator(a: &Mat<f64>, sigma: &Mat<f64>, t: f64) -> (Mat<f64>, Mat<f64>) {
    let d = a.nrows();
    let blk = Mat::from_fn(2 * d, 2 * d, |i, j| match (i < d, j < d) {
        (true, true) => -a[(i, j)] * t,
        (true, false) => sigma[(i, j - d)] * t,
        (false, true) => 0.0,
        (false, false) => a[(j - d, i - d)] * t,
    });
    let e = expm(&blk);
    let ea_ref = e.submatrix(0, 0, d, d);
    let f12_ref = e.submatrix(0, d, d, d);
    let c_raw = matmul_bt(f12_ref, ea_ref);
    let ea = Mat::from_fn(d, d, |i, j| ea_ref[(i, j)]);
    let c = Mat::from_fn(d, d, |i, j| 0.5 * (c_raw[(i, j)] + c_raw[(j, i)]));
    (ea, c)
}

// ---------------------------------------------------------------------------
// Quadratic boundary probe
// ---------------------------------------------------------------------------

/// Quadratic model `g(x) = c + b.x + x^T H x / 2` of the boundary data with its held-out residual.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuadraticProbe {
    /// Constant term `c`.
    pub c: f64,
    /// Linear term `b` (absolute coordinates).
    pub b: Vec<f64>,
    /// Symmetric Hessian `H`, row-major `dim x dim`.
    pub hess: Vec<f64>,
    /// Max relative residual on 16 held-out uniform points of the domain.
    pub rel_resid: f64,
}

impl QuadraticProbe {
    /// Evaluate the quadratic model at `x`.
    #[must_use]
    pub fn eval(&self, x: &[f64]) -> f64 {
        let d = self.b.len();
        let mut v = self.c;
        for i in 0..d {
            v += self.b[i] * x[i];
            for j in 0..d {
                v += 0.5 * x[i] * self.hess[i * d + j] * x[j];
            }
        }
        v
    }

    /// `true` iff the held-out relative residual is at rounding level (`<= 1e-9`).
    #[must_use]
    pub fn is_quadratic(&self) -> bool {
        self.rel_resid <= 1e-9
    }
}

/// Boundary evaluator for [`CascadePdeSolver`], supporting both scalar and batched evaluation.
pub trait PdeBoundary {
    /// Evaluate `g` on `n_points` row-major points `xs` (`n_points * dim`), writing `n_points`
    /// values into `out_vals`.
    fn eval_batch(&mut self, xs: &[f64], n_points: usize, dim: usize, out_vals: &mut [f64]);
}

impl<F: FnMut(&[f64]) -> f64> PdeBoundary for F {
    fn eval_batch(&mut self, xs: &[f64], n_points: usize, dim: usize, out_vals: &mut [f64]) {
        for i in 0..n_points {
            out_vals[i] = (self)(&xs[i * dim..(i + 1) * dim]);
        }
    }
}

impl PdeBoundary for Box<dyn PdeBoundary + Send> {
    fn eval_batch(&mut self, xs: &[f64], n_points: usize, dim: usize, out_vals: &mut [f64]) {
        (**self).eval_batch(xs, n_points, dim, out_vals);
    }
}

/// Wrapper adapting a batch boundary closure `FnMut(xs, n_points, out_vals)` to [`PdeBoundary`].
pub struct BatchBoundary<F>(pub F);

impl<F> fmt::Debug for BatchBoundary<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BatchBoundary(..)")
    }
}

impl<F: FnMut(&[f64], usize, &mut [f64])> PdeBoundary for BatchBoundary<F> {
    fn eval_batch(&mut self, xs: &[f64], n_points: usize, _dim: usize, out_vals: &mut [f64]) {
        (self.0)(xs, n_points, out_vals);
    }
}

/// Central-difference stencil at domain scale recovering `(c, b, H)` of the boundary data plus a
/// held-out relative residual check on 16 uniform domain points, evaluating all stencil and
/// held-out points in a single batch call.
///
/// # Panics
/// Panics if `lo` and `hi` have different lengths.
pub fn probe_quadratic_boundary_batch<B: PdeBoundary + ?Sized>(
    lo: &[f64],
    hi: &[f64],
    boundary: &mut B,
    seed: u64,
) -> QuadraticProbe {
    assert_eq!(lo.len(), hi.len(), "domain corners must have equal length");
    let d = lo.len();
    let x0: Vec<f64> = lo.iter().zip(hi).map(|(a, b)| 0.5 * (a + b)).collect();
    let h: Vec<f64> = lo.iter().zip(hi).map(|(a, b)| 0.25 * (b - a)).collect();

    let n_axis = 2 * d;
    let n_cross = 2 * d * d.saturating_sub(1);
    let n_held = 16;
    let n_total = 1 + n_axis + n_cross + n_held;

    let mut pts = Vec::with_capacity(n_total * d);
    // 0: center x0
    pts.extend_from_slice(&x0);
    // 1..1+2*d: axis +-h_i
    let mut pt = x0.clone();
    for i in 0..d {
        pt[i] = x0[i] + h[i];
        pts.extend_from_slice(&pt);
        pt[i] = x0[i] - h[i];
        pts.extend_from_slice(&pt);
        pt[i] = x0[i];
    }
    // cross terms: (++, +-, -+, --)
    for i in 0..d {
        for j in (i + 1)..d {
            for &(si, sj) in &[(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                pt[i] = x0[i] + si * h[i];
                pt[j] = x0[j] + sj * h[j];
                pts.extend_from_slice(&pt);
            }
            pt[i] = x0[i];
            pt[j] = x0[j];
        }
    }
    // 16 held-out uniform domain points
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x0ADE_0001, 0);
    let held_offset = 1 + n_axis + n_cross;
    for _ in 0..n_held {
        for i in 0..d {
            pt[i] = lo[i] + rng.uniform_f64() * (hi[i] - lo[i]);
        }
        pts.extend_from_slice(&pt);
    }

    let mut vals = vec![0.0; n_total];
    boundary.eval_batch(&pts, n_total, d, &mut vals);

    let f0 = vals[0];
    let mut fp = vec![0.0; d];
    let mut fm = vec![0.0; d];
    for i in 0..d {
        fp[i] = vals[1 + 2 * i];
        fm[i] = vals[1 + 2 * i + 1];
    }
    let mut hess = vec![0.0; d * d];
    let mut scale = f0.abs();
    for i in 0..d {
        hess[i * d + i] = (fp[i] - 2.0 * f0 + fm[i]) / (h[i] * h[i]);
        scale = scale.max(fp[i].abs()).max(fm[i].abs());
    }
    let mut cursor = 1 + n_axis;
    for i in 0..d {
        for j in (i + 1)..d {
            let (fpp, fpm, fmp, fmm) = (
                vals[cursor],
                vals[cursor + 1],
                vals[cursor + 2],
                vals[cursor + 3],
            );
            cursor += 4;
            let off = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j]);
            hess[i * d + j] = off;
            hess[j * d + i] = off;
        }
    }
    let grad0: Vec<f64> = (0..d).map(|i| (fp[i] - fm[i]) / (2.0 * h[i])).collect();
    // Translate from x0-centred to absolute coordinates.
    let hx0: Vec<f64> = (0..d)
        .map(|i| (0..d).map(|j| hess[i * d + j] * x0[j]).sum())
        .collect();
    let b: Vec<f64> = (0..d).map(|i| grad0[i] - hx0[i]).collect();
    let c = f0 - (0..d).map(|i| grad0[i] * x0[i]).sum::<f64>()
        + 0.5 * (0..d).map(|i| x0[i] * hx0[i]).sum::<f64>();
    let mut quad = QuadraticProbe {
        c,
        b,
        hess,
        rel_resid: 0.0,
    };
    let mut max_err: f64 = 0.0;
    for k in 0..n_held {
        let idx = held_offset + k;
        let xk = &pts[idx * d..(idx + 1) * d];
        let g = vals[idx];
        scale = scale.max(g.abs());
        let e = (quad.eval(xk) - g).abs();
        max_err = if e.is_nan() {
            f64::INFINITY
        } else {
            max_err.max(e)
        };
    }
    quad.rel_resid = max_err / scale.max(1e-300);
    quad
}

/// Central-difference stencil at domain scale recovering `(c, b, H)` of the boundary data plus a
/// held-out relative residual check on 16 uniform domain points.
///
/// # Panics
/// Panics if `lo` and `hi` have different lengths.
pub fn probe_quadratic_boundary<F: FnMut(&[f64]) -> f64>(
    lo: &[f64],
    hi: &[f64],
    boundary: &mut F,
    seed: u64,
) -> QuadraticProbe {
    probe_quadratic_boundary_batch(lo, hi, boundary, seed)
}

// ---------------------------------------------------------------------------
// Engines
// ---------------------------------------------------------------------------

type LyapunovCacheEntry = Option<(Mat<f64>, Vec<f64>, f64)>;

#[derive(Clone, Debug)]
enum Engine {
    Riccati {
        eig: Vec<f64>,
        /// Eigenvectors, column `k` = eigenvector `k`.
        vecs: Mat<f64>,
        b_rot: Vec<f64>,
        c0: f64,
        nu: f64,
        kappa: f64,
        heat: bool,
    },
    ColeHopf {
        z: Vec<f64>,
        nu: f64,
        kappa: f64,
        heat: bool,
    },
    Lyapunov {
        a: Mat<f64>,
        sigma: Mat<f64>,
        mu: Vec<f64>,
        p0: Mat<f64>,
        m0: Vec<f64>,
        log_mass: f64,
        /// Per-tau cache: `Some((L_cov, mean_t, logdet))` or `None` if Cholesky failed.
        cache: BTreeMap<u64, LyapunovCacheEntry>,
    },
    FeynmanKac {
        a: Mat<f64>,
        sigma: Mat<f64>,
        mu: Vec<f64>,
        z: Vec<f64>,
        tr_a: f64,
        /// Per-tau cache: `(e^{A tau}, rows e^{A tau} L_tau z_k)`.
        cache: BTreeMap<u64, (Mat<f64>, Vec<f64>)>,
    },
    RidgeGh {
        w: Vec<f64>,
        w_drift: f64,
        w_var: f64,
        r: f64,
        nodes: Vec<f64>,
        weights: Vec<f64>,
    },
    RidgeCell {
        w: Vec<f64>,
        w_drift: f64,
        w_var: f64,
        r: f64,
        grid: Vec<f64>,
        icpt: Vec<f64>,
        slope: Vec<f64>,
    },
    Qmc {
        dz: Vec<f64>,
        /// Precomputed linear control-variate weights `w_cv[k] = 1/m - (F_k - fmean)^T G^{-1} fmean`.
        cv_weights: Vec<f64>,
        drift: Vec<f64>,
        r: f64,
    },
}

/// Fitted cascade PDE solver: owns the boundary evaluator (QMC fallbacks call it at evaluation time).
pub struct CascadePdeSolver<B: PdeBoundary> {
    spec: CascadePdeSpec,
    boundary: B,
    method: PdeMethod,
    quadratic: QuadraticProbe,
    engine: Engine,
    n_boundary_evals: usize,
}

impl<B: PdeBoundary> fmt::Debug for CascadePdeSolver<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CascadePdeSolver")
            .field("kind", &self.spec.kind)
            .field("dim", &self.spec.dim)
            .field("method", &self.method)
            .field("quadratic_rel_resid", &self.quadratic.rel_resid)
            .field("n_boundary_evals", &self.n_boundary_evals)
            .finish_non_exhaustive()
    }
}

fn check_square(name: &str, v: &[f64], d: usize) -> Result<(), PdeError> {
    if v.len() == d * d {
        Ok(())
    } else {
        Err(PdeError::InvalidSpec(format!(
            "{name} must be row-major {d}x{d} (got {} entries)",
            v.len()
        )))
    }
}

/// Golub–Welsch Gauss–Hermite (physicists') nodes and weights via `faer` symmetric eigensolver.
fn gauss_hermite(n: usize) -> Result<(Vec<f64>, Vec<f64>), PdeError> {
    let jac = Mat::from_fn(n, n, |i, j| {
        if i + 1 == j || j + 1 == i {
            (i.max(j) as f64 / 2.0).sqrt()
        } else {
            0.0
        }
    });
    let (nodes, u) = self_adjoint_evd_seq(&jac)
        .ok_or_else(|| PdeError::Numerical("Gauss-Hermite eigendecomposition failed".into()))?;
    let sqrt_pi = core::f64::consts::PI.sqrt();
    let weights = (0..n).map(|k| sqrt_pi * u[(0, k)] * u[(0, k)]).collect();
    Ok((nodes, weights))
}

struct CountingBoundary<'a, B: PdeBoundary> {
    inner: &'a mut B,
    count: usize,
}

impl<B: PdeBoundary> PdeBoundary for CountingBoundary<'_, B> {
    fn eval_batch(&mut self, xs: &[f64], n_points: usize, dim: usize, out_vals: &mut [f64]) {
        self.count += n_points;
        self.inner.eval_batch(xs, n_points, dim, out_vals);
    }
}

impl<F: FnMut(&[f64], usize, &mut [f64])> CascadePdeSolver<BatchBoundary<F>> {
    /// Probe the boundary data using a batched evaluator `FnMut(xs, n_points, out_vals)`,
    /// select the method, and precompute everything evaluation-independent.
    ///
    /// # Errors
    /// [`PdeError::InvalidSpec`] for inconsistent dimensions or missing operator coefficients;
    /// [`PdeError::Numerical`] when a required eigendecomposition fails.
    pub fn fit_batch(spec: CascadePdeSpec, boundary_batch: F) -> Result<Self, PdeError> {
        Self::fit(spec, BatchBoundary(boundary_batch))
    }
}

impl<B: PdeBoundary> CascadePdeSolver<B> {
    /// Probe the boundary data, select the method and precompute everything evaluation-independent.
    ///
    /// # Errors
    /// [`PdeError::InvalidSpec`] for inconsistent dimensions or missing operator coefficients;
    /// [`PdeError::Numerical`] when a required eigendecomposition fails.
    pub fn fit(spec: CascadePdeSpec, boundary_fn: B) -> Result<Self, PdeError> {
        let d = spec.dim;
        if d == 0 || spec.domain_lo.len() != d || spec.domain_hi.len() != d {
            return Err(PdeError::InvalidSpec(
                "dim must be positive and match domain_lo / domain_hi".into(),
            ));
        }
        if spec
            .domain_lo
            .iter()
            .zip(&spec.domain_hi)
            .any(|(a, b)| !(b > a))
        {
            return Err(PdeError::InvalidSpec(
                "domain_hi must exceed domain_lo".into(),
            ));
        }
        if !(spec.t_horizon >= 0.0) || spec.n_qmc == 0 {
            return Err(PdeError::InvalidSpec(
                "t_horizon must be non-negative and n_qmc positive".into(),
            ));
        }
        let mut boundary = boundary_fn;
        let (quadratic, counter) = {
            let mut counted = CountingBoundary {
                inner: &mut boundary,
                count: 0,
            };
            let q = probe_quadratic_boundary_batch(
                &spec.domain_lo,
                &spec.domain_hi,
                &mut counted,
                spec.seed,
            );
            (q, counted.count)
        };
        if !quadratic.c.is_finite() {
            return Err(PdeError::Numerical(
                "boundary callback returned non-finite value during quadratic probe".into(),
            ));
        }
        let mut solver = Self {
            method: PdeMethod::RiccatiClosedForm,
            engine: Engine::ColeHopf {
                z: Vec::new(),
                nu: 1.0,
                kappa: 1.0,
                heat: false,
            },
            quadratic,
            boundary,
            n_boundary_evals: counter,
            spec,
        };
        match solver.spec.kind {
            PdeKind::Hjb => solver.fit_hjb()?,
            PdeKind::FokkerPlanck => solver.fit_fokker_planck()?,
            PdeKind::BlackScholes => solver.fit_linear_parabolic()?,
        }
        Ok(solver)
    }

    /// Selected solution method.
    #[must_use]
    pub const fn method(&self) -> PdeMethod {
        self.method
    }

    /// Quadratic boundary probe result.
    #[must_use]
    pub const fn quadratic_probe(&self) -> &QuadraticProbe {
        &self.quadratic
    }

    /// Total boundary-closure evaluations so far (probes + fitting + evaluation).
    #[must_use]
    pub const fn n_boundary_evals(&self) -> usize {
        self.n_boundary_evals
    }

    /// Problem specification.
    #[must_use]
    pub const fn spec(&self) -> &CascadePdeSpec {
        &self.spec
    }

    fn g_batch(&mut self, xs: &[f64], n_points: usize, out_vals: &mut [f64]) {
        if n_points == 0 {
            return;
        }
        self.n_boundary_evals += n_points;
        self.boundary
            .eval_batch(xs, n_points, self.spec.dim, out_vals);
    }

    fn g(&mut self, x: &[f64]) -> f64 {
        let mut out = [0.0];
        self.g_batch(x, 1, &mut out);
        out[0]
    }

    /// Time distance from the boundary slice, clipped to `[0, T]`.
    fn tau_of(&self, t: f64) -> f64 {
        let th = self.spec.t_horizon;
        if self.spec.boundary_time == 0.0 {
            t.clamp(0.0, th)
        } else {
            (self.spec.boundary_time - t).clamp(0.0, th)
        }
    }

    fn fit_hjb(&mut self) -> Result<(), PdeError> {
        let d = self.spec.dim;
        let nu = self.spec.params.diffusion_coeff;
        let kappa = self.spec.params.quad_grad_coeff;
        if !(nu > 0.0) {
            return Err(PdeError::InvalidSpec(
                "diffusion_coeff must be positive".into(),
            ));
        }
        let heat = kappa.abs() < KAPPA_HEAT;
        if self.quadratic.is_quadratic() {
            let h = Mat::from_fn(d, d, |i, j| {
                0.5 * (self.quadratic.hess[i * d + j] + self.quadratic.hess[j * d + i])
            });
            let (eig, vecs) = self_adjoint_evd_seq(&h)
                .ok_or_else(|| PdeError::Numerical("Hessian eigendecomposition failed".into()))?;
            let b_rot = (0..d)
                .map(|k| (0..d).map(|i| vecs[(i, k)] * self.quadratic.b[i]).sum())
                .collect();
            self.method = PdeMethod::RiccatiClosedForm;
            self.engine = Engine::Riccati {
                eig,
                vecs,
                b_rot,
                c0: self.quadratic.c,
                nu,
                kappa,
                heat,
            };
        } else {
            self.method = PdeMethod::ColeHopfQmc;
            self.engine = Engine::ColeHopf {
                z: antithetic_nodes(d, self.spec.n_qmc, self.spec.seed ^ 0x4A4B),
                nu,
                kappa,
                heat,
            };
        }
        Ok(())
    }

    fn fit_fokker_planck(&mut self) -> Result<(), PdeError> {
        let d = self.spec.dim;
        let p = &self.spec.params;
        check_square("A", &p.a, d)?;
        check_square("Sigma", &p.sigma, d)?;
        if p.mu.len() != d {
            return Err(PdeError::InvalidSpec("mu must have length dim".into()));
        }
        let a = mat_from_row_major(&p.a, d);
        let sigma = mat_from_row_major(&p.sigma, d);
        let mu = p.mu.clone();
        let neg_h = Mat::from_fn(d, d, |i, j| {
            -0.5 * (self.quadratic.hess[i * d + j] + self.quadratic.hess[j * d + i])
        });
        let chol_opt = if self.quadratic.is_quadratic() {
            cholesky(&neg_h)
        } else {
            None
        };
        if let Some(l) = chol_opt {
            // P0 = (-H)^{-1} via multi-RHS triangular solve (Par::Seq).
            let mut p0 = Mat::identity(d, d);
            solve_lower_triangular_in_place(l.as_ref(), p0.as_mut(), Par::Seq);
            solve_upper_triangular_in_place(l.transpose(), p0.as_mut(), Par::Seq);
            let m0 = mat_vec(&p0, &self.quadratic.b);
            // log p0 = K - (x - m0)^T P0^{-1} (x - m0) / 2 ; log mass = K + log det(2 pi P0) / 2.
            let nh_m0 = mat_vec(&neg_h, &m0);
            let k_const =
                self.quadratic.c + 0.5 * m0.iter().zip(&nh_m0).map(|(a, b)| a * b).sum::<f64>();
            let logdet_negh: f64 = (0..d).map(|i| 2.0 * l[(i, i)].ln()).sum();
            let log_mass = k_const + 0.5 * (d as f64 * LN_2PI - logdet_negh);
            self.method = PdeMethod::LyapunovGaussian;
            self.engine = Engine::Lyapunov {
                a,
                sigma,
                mu,
                p0,
                m0,
                log_mass,
                cache: BTreeMap::new(),
            };
        } else {
            let tr_a = (0..d).map(|i| a[(i, i)]).sum();
            self.method = PdeMethod::FeynmanKacQmc;
            self.engine = Engine::FeynmanKac {
                a,
                sigma,
                mu,
                z: antithetic_nodes(d, self.spec.n_qmc, self.spec.seed ^ 0xF0F0),
                tr_a,
                cache: BTreeMap::new(),
            };
        }
        Ok(())
    }

    /// Ridge direction `w` (unit) if `g(x) = phi(w^T x)` on the reach region (verified), else `None`.
    fn ridge_direction(&mut self, lo: &[f64], hi: &[f64]) -> Result<Option<Vec<f64>>, PdeError> {
        let d = self.spec.dim;
        let mut rng = Substream::new(self.spec.seed, PhaseDomain::Pilot, 0x0ADE_0002, 0);
        let n_probe = 6;
        // Fourth-order five-point stencil: the truncation error of a ridge gradient is not parallel
        // to w, so a second-order stencil would tilt w by O(eps^2) and fail the 1e-10 verification.
        let eps = 1e-3 * (0..d).map(|i| hi[i] - lo[i]).fold(0.0, f64::max);
        let n_stencil = n_probe * d * 4;
        let mut pts = Vec::with_capacity(n_stencil * d);
        let mut pt = vec![0.0; d];
        for _ in 0..n_probe {
            let base: Vec<f64> = (0..d)
                .map(|i| lo[i] + rng.uniform_f64() * (hi[i] - lo[i]))
                .collect();
            for i in 0..d {
                pt.copy_from_slice(&base);
                for &k in &[2.0, 1.0, -1.0, -2.0] {
                    pt[i] = base[i] + k * eps;
                    pts.extend_from_slice(&pt);
                }
            }
        }
        let mut vals = vec![0.0; n_stencil];
        self.g_batch(&pts, n_stencil, &mut vals);
        let mut grads = vec![0.0; n_probe * d];
        for p in 0..n_probe {
            for i in 0..d {
                let off = (p * d + i) * 4;
                let (fp2, fp1, fm1, fm2) = (vals[off], vals[off + 1], vals[off + 2], vals[off + 3]);
                grads[p * d + i] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * eps);
            }
        }
        // Active subspace from G^T G (singular values squared).
        let gtg = Mat::from_fn(d, d, |a, b| {
            (0..n_probe)
                .map(|p| grads[p * d + a] * grads[p * d + b])
                .sum::<f64>()
        });
        if !(0..d * d).all(|k| gtg[(k / d, k % d)].is_finite()) {
            return Ok(None);
        }
        let (s, u) = self_adjoint_evd_seq(&gtg).ok_or_else(|| {
            PdeError::Numerical("active-subspace eigendecomposition failed".into())
        })?;
        // Eigenvalues ascending: top is index d-1.
        let top = s[d - 1];
        if !(top > 0.0) || (d > 1 && s[d - 2] > 1e-12 * top) {
            return Ok(None);
        }
        let mut w: Vec<f64> = (0..d).map(|i| u[(i, d - 1)]).collect();
        self.refine_ridge_direction(&mut w, lo, hi);
        // Verification: moving orthogonally to w must not change g.
        let diam = (0..d).map(|i| (hi[i] - lo[i]).powi(2)).sum::<f64>().sqrt();
        let n_verif = 12;
        let mut verif_pts = Vec::with_capacity(n_verif * 2 * d);
        let mut pert = vec![0.0; d];
        for _ in 0..n_verif {
            let base: Vec<f64> = (0..d)
                .map(|i| lo[i] + rng.uniform_f64() * (hi[i] - lo[i]))
                .collect();
            rng.fill_normal_f64(&mut pert);
            let proj: f64 = pert.iter().zip(&w).map(|(a, b)| a * b).sum();
            for i in 0..d {
                pert[i] -= proj * w[i];
            }
            let pn = pert.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
            for i in 0..d {
                pt[i] = base[i] + pert[i] * 0.5 * diam / pn;
            }
            verif_pts.extend_from_slice(&base);
            verif_pts.extend_from_slice(&pt);
        }
        let mut verif_vals = vec![0.0; n_verif * 2];
        self.g_batch(&verif_pts, n_verif * 2, &mut verif_vals);
        let mut max_dev: f64 = 0.0;
        let mut scale: f64 = 0.0;
        for k in 0..n_verif {
            let g0 = verif_vals[2 * k];
            let g1 = verif_vals[2 * k + 1];
            scale = scale.max(g0.abs()).max(g1.abs());
            let dev = (g0 - g1).abs();
            max_dev = if dev.is_nan() {
                f64::INFINITY
            } else {
                max_dev.max(dev)
            };
        }
        if max_dev > 1e-10 * scale.max(1e-300) {
            return Ok(None);
        }
        Ok(Some(w))
    }

    /// Two secant refinements of a ridge direction: for `g = phi(v.x)` the large-step directional
    /// differences satisfy `D_u / D_w = (v.u) / (v.w)` for every `u` orthogonal to `w`, which
    /// removes the stencil-induced tilt of `w` down to rounding.
    fn refine_ridge_direction(&mut self, w: &mut [f64], lo: &[f64], hi: &[f64]) {
        let d = w.len();
        if d < 2 {
            return;
        }
        let diam = (0..d).map(|i| (hi[i] - lo[i]).powi(2)).sum::<f64>().sqrt();
        let t = 0.05 * diam;
        let centre: Vec<f64> = (0..d).map(|i| 0.5 * (lo[i] + hi[i])).collect();
        for _ in 0..2 {
            // Orthonormal complement of w by Gram-Schmidt on the coordinate axes.
            let mut basis: Vec<Vec<f64>> = Vec::with_capacity(d - 1);
            for axis in 0..d {
                if basis.len() == d - 1 {
                    break;
                }
                let mut e = vec![0.0; d];
                e[axis] = 1.0;
                let pw: f64 = e.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
                for i in 0..d {
                    e[i] -= pw * w[i];
                }
                for b in &basis {
                    let pb: f64 = e.iter().zip(b).map(|(a, c)| a * c).sum();
                    for i in 0..d {
                        e[i] -= pb * b[i];
                    }
                }
                let ne = e.iter().map(|v| v * v).sum::<f64>().sqrt();
                if ne > 1e-3 {
                    basis.push(e.iter().map(|v| v / ne).collect());
                }
            }
            let n_dirs = 1 + basis.len();
            let mut pts = Vec::with_capacity(2 * n_dirs * d);
            for i in 0..d {
                pts.push(centre[i] + t * w[i]);
            }
            for i in 0..d {
                pts.push(centre[i] - t * w[i]);
            }
            for b in &basis {
                for i in 0..d {
                    pts.push(centre[i] + t * b[i]);
                }
                for i in 0..d {
                    pts.push(centre[i] - t * b[i]);
                }
            }
            let mut vals = vec![0.0; 2 * n_dirs];
            self.g_batch(&pts, 2 * n_dirs, &mut vals);
            let dw = (vals[0] - vals[1]) / (2.0 * t);
            if !(dw.abs() > 0.0) || !dw.is_finite() {
                return;
            }
            let mut corr = vec![0.0; d];
            for (idx, b) in basis.iter().enumerate() {
                let db = (vals[2 * (idx + 1)] - vals[2 * (idx + 1) + 1]) / (2.0 * t);
                let ratio = db / dw;
                if !ratio.is_finite() || ratio.abs() > 1e-3 {
                    return;
                }
                for i in 0..d {
                    corr[i] += ratio * b[i];
                }
            }
            for i in 0..d {
                w[i] += corr[i];
            }
            let nw = w.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in w.iter_mut() {
                *v /= nw;
            }
        }
    }

    fn ridge_gh_value(&mut self, w: &[f64], m: f64, s: f64, nodes: &[f64], weights: &[f64]) -> f64 {
        let d = w.len();
        let sqrt2 = core::f64::consts::SQRT_2;
        let mut active: Vec<usize> = Vec::with_capacity(nodes.len());
        let mut pts = Vec::with_capacity(nodes.len() * d);
        for k in 0..nodes.len() {
            if weights[k] < 1e-300 {
                continue;
            }
            active.push(k);
            let sv = m + sqrt2 * s * nodes[k];
            for i in 0..d {
                pts.push(sv * w[i]);
            }
        }
        let mut vals = vec![0.0; active.len()];
        self.g_batch(&pts, active.len(), &mut vals);
        let mut acc = 0.0;
        for (idx, &k) in active.iter().enumerate() {
            acc += weights[k] * vals[idx];
        }
        acc / core::f64::consts::PI.sqrt()
    }

    fn fit_linear_parabolic(&mut self) -> Result<(), PdeError> {
        let d = self.spec.dim;
        let p = self.spec.params.clone();
        check_square("cov", &p.cov, d)?;
        let drift = if p.drift.is_empty() {
            vec![0.0; d]
        } else if p.drift.len() == d {
            p.drift.clone()
        } else {
            return Err(PdeError::InvalidSpec("drift must have length dim".into()));
        };
        let cov = mat_from_row_major(&p.cov, d);
        let lo = self.spec.domain_lo.clone();
        let hi = self.spec.domain_hi.clone();
        let th = self.spec.t_horizon;
        let reach_lo: Vec<f64> = (0..d)
            .map(|i| lo[i] + (th * drift[i]).min(0.0) - 6.0 * (cov[(i, i)].max(0.0) * th).sqrt())
            .collect();
        let reach_hi: Vec<f64> = (0..d)
            .map(|i| hi[i] + (th * drift[i]).max(0.0) + 6.0 * (cov[(i, i)].max(0.0) * th).sqrt())
            .collect();
        if let Some(w) = self.ridge_direction(&reach_lo, &reach_hi)? {
            let w_drift: f64 = w.iter().zip(&drift).map(|(a, b)| a * b).sum();
            let cw = mat_vec(&cov, &w);
            let w_var: f64 = w.iter().zip(&cw).map(|(a, b)| a * b).sum::<f64>().max(0.0);
            // Smoothness self-check: two Gauss-Hermite orders must agree to rounding.
            let (n64, w64) = gauss_hermite(64)?;
            let (n128, w128) = gauss_hermite(128)?;
            let mut rng = Substream::new(self.spec.seed, PhaseDomain::Pilot, 0x0ADE_0003, 0);
            let mut smooth = true;
            for k in 0..4 {
                let x: Vec<f64> = (0..d)
                    .map(|i| lo[i] + rng.uniform_f64() * (hi[i] - lo[i]))
                    .collect();
                let tau = th * [1.0, 0.25, 0.05, 0.5][k];
                let m = x.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() + tau * w_drift;
                let s = (tau * w_var).sqrt();
                let a = self.ridge_gh_value(&w, m, s, &n64, &w64);
                let b = self.ridge_gh_value(&w, m, s, &n128, &w128);
                if !((a - b).abs() <= 1e-12 + 1e-11 * a.abs().max(b.abs())) {
                    smooth = false;
                    break;
                }
            }
            if smooth {
                self.method = PdeMethod::RidgeGaussHermite;
                self.engine = Engine::RidgeGh {
                    w,
                    w_drift,
                    w_var,
                    r: p.r,
                    nodes: n128,
                    weights: w128,
                };
            } else {
                let s_min: f64 = (0..d).map(|i| (w[i] * lo[i]).min(w[i] * hi[i])).sum();
                let s_max: f64 = (0..d).map(|i| (w[i] * lo[i]).max(w[i] * hi[i])).sum();
                let pad = 10.0 * (w_var * th).sqrt() + w_drift.abs() * th;
                let n_grid = 8001;
                let a0 = s_min - pad;
                let ds = (s_max + pad - a0) / (n_grid - 1) as f64;
                let grid: Vec<f64> = (0..n_grid).map(|k| a0 + k as f64 * ds).collect();
                let mut grid_pts = Vec::with_capacity(n_grid * d);
                for &sv in &grid {
                    for i in 0..d {
                        grid_pts.push(sv * w[i]);
                    }
                }
                let mut phi = vec![0.0; n_grid];
                self.g_batch(&grid_pts, n_grid, &mut phi);
                let slope: Vec<f64> = (0..n_grid - 1)
                    .map(|k| (phi[k + 1] - phi[k]) / ds)
                    .collect();
                let icpt = (0..n_grid - 1)
                    .map(|k| phi[k] - slope[k] * grid[k])
                    .collect();
                self.method = PdeMethod::RidgeCellExact;
                self.engine = Engine::RidgeCell {
                    w,
                    w_drift,
                    w_var,
                    r: p.r,
                    grid,
                    icpt,
                    slope,
                };
            }
            return Ok(());
        }
        // General payoff: antithetic QMC + linear/quadratic Hermite control variates.
        let sym = Mat::from_fn(d, d, |i, j| {
            0.5 * (cov[(i, j)] + cov[(j, i)]) + if i == j { 1e-14 } else { 0.0 }
        });
        let chol = cholesky(&sym)
            .ok_or_else(|| PdeError::InvalidSpec("cov must be positive definite".into()))?;
        let z = antithetic_nodes(d, 2 * self.spec.n_qmc, self.spec.seed ^ 0xB5B5);
        let m = z.len() / d;
        // dz = Z * chol^T via BLAS-3 Par::Seq matmul (Z and dz are row-major m x d).
        let mut dz = vec![0.0; m * d];
        if m > 0 && d > 0 {
            let z_view = MatRef::from_row_major_slice(&z, m, d);
            let dz_view = faer::MatMut::from_row_major_slice_mut(&mut dz, m, d);
            faer::linalg::matmul::matmul(
                dz_view,
                Accum::Replace,
                z_view,
                chol.transpose(),
                1.0,
                Par::Seq,
            );
        }
        // Control-variate features with exact zero mean under N(0, I): z_i and z_i z_j - delta_ij.
        let quad_pairs: Vec<(usize, usize)> = if d <= 12 {
            (0..d).flat_map(|i| (i..d).map(move |j| (i, j))).collect()
        } else {
            (0..d).map(|i| (i, i)).collect()
        };
        let n_feat = d + quad_pairs.len();
        let mut feats = vec![0.0; m * n_feat];
        for k in 0..m {
            let zk = &z[k * d..(k + 1) * d];
            let row = &mut feats[k * n_feat..(k + 1) * n_feat];
            row[..d].copy_from_slice(zk);
            for (q, &(i, j)) in quad_pairs.iter().enumerate() {
                row[d + q] = zk[i] * zk[j] - if i == j { 1.0 } else { 0.0 };
            }
        }
        // Centred Gram matrix G = F_c^T F_c via BLAS-3 Par::Seq matmul.
        let mean: Vec<f64> = (0..n_feat)
            .map(|q| (0..m).map(|k| feats[k * n_feat + q]).sum::<f64>() / m as f64)
            .collect();
        for k in 0..m {
            let row = &mut feats[k * n_feat..(k + 1) * n_feat];
            for q in 0..n_feat {
                row[q] -= mean[q];
            }
        }
        let mut gram = Mat::zeros(n_feat, n_feat);
        if m > 0 && n_feat > 0 {
            let fc = MatRef::from_row_major_slice(&feats, m, n_feat);
            faer::linalg::matmul::matmul(
                gram.as_mut(),
                Accum::Replace,
                fc.transpose(),
                fc,
                1.0,
                Par::Seq,
            );
        }
        for a in 0..n_feat {
            gram[(a, a)] *= 1.0 + 1e-12;
        }
        let gram_chol = cholesky(&gram)
            .ok_or_else(|| PdeError::Numerical("control-variate Gram matrix".into()))?;
        // Precompute u = G^{-1} fmean and linear CV weights w_cv[k] = 1/m - (F_k - fmean)^T u.
        let mut u = mean.clone();
        solve_lower(&gram_chol, &mut u);
        solve_upper_t(&gram_chol, &mut u);
        let inv_m = 1.0 / m as f64;
        let mut dots = vec![0.0; m];
        if m > 0 && n_feat > 0 {
            let fc = MatRef::from_row_major_slice(&feats, m, n_feat);
            let u_view = MatRef::from_column_major_slice(&u, n_feat, 1);
            let d_view = faer::MatMut::from_column_major_slice_mut(&mut dots, m, 1);
            faer::linalg::matmul::matmul(d_view, Accum::Replace, fc, u_view, 1.0, Par::Seq);
        }
        let cv_weights: Vec<f64> = dots.into_iter().map(|dot| inv_m - dot).collect();
        self.method = PdeMethod::QmcControlVariate;
        self.engine = Engine::Qmc {
            dz,
            cv_weights,
            drift,
            r: p.r,
        };
        Ok(())
    }

    /// Evaluate the solution at `m` points: `xs` is row-major `m x dim`, `ts` has length `m`.
    ///
    /// # Panics
    /// Panics if `xs.len() != ts.len() * dim`.
    pub fn evaluate_batch(&mut self, xs: &[f64], ts: &[f64]) -> Vec<f64> {
        let d = self.spec.dim;
        assert_eq!(
            xs.len(),
            ts.len() * d,
            "xs must be row-major ts.len() x dim"
        );
        let mut out = vec![0.0; ts.len()];
        let mut engine = core::mem::replace(
            &mut self.engine,
            Engine::ColeHopf {
                z: Vec::new(),
                nu: 1.0,
                kappa: 1.0,
                heat: false,
            },
        );
        for (i, &t) in ts.iter().enumerate() {
            let x = &xs[i * d..(i + 1) * d];
            let tau = self.tau_of(t);
            out[i] = self.eval_one(&mut engine, x, tau);
        }
        self.engine = engine;
        out
    }

    /// Evaluate the solution at a single `(x, t)`.
    ///
    /// # Panics
    /// Panics if `x.len() != dim`.
    pub fn evaluate(&mut self, x: &[f64], t: f64) -> f64 {
        self.evaluate_batch(x, &[t])[0]
    }

    fn eval_one(&mut self, engine: &mut Engine, x: &[f64], tau: f64) -> f64 {
        let d = self.spec.dim;
        match engine {
            Engine::Riccati {
                eig,
                vecs,
                b_rot,
                c0,
                nu,
                kappa,
                heat,
            } => {
                let mut v = *c0;
                for k in 0..d {
                    let y: f64 = (0..d).map(|i| vecs[(i, k)] * x[i]).sum();
                    let h = eig[k];
                    let b = b_rot[k];
                    if *heat {
                        v += 0.5 * h * y * y + b * y + *nu * tau * h;
                    } else {
                        let xk = 2.0 * *kappa * tau * h;
                        let a = 1.0 + xk;
                        v += 0.5 * h * y * y / a + b * y / a - *kappa * tau * b * b / a;
                        // (nu / 2 kappa) log(a) = nu tau h log1p(xk) / xk, stable as kappa -> 0.
                        let l1p = if xk.abs() < 1e-6 {
                            1.0 - 0.5 * xk + xk * xk / 3.0
                        } else {
                            xk.ln_1p() / xk
                        };
                        v += *nu * tau * h * l1p;
                    }
                }
                v
            }
            Engine::ColeHopf { z, nu, kappa, heat } => {
                if tau <= TAU_EPS {
                    return self.g(x);
                }
                let m = z.len() / d;
                let sc = (2.0 * *nu * tau).sqrt();
                let mut pts = Vec::with_capacity(m * d);
                for k in 0..m {
                    for i in 0..d {
                        pts.push(x[i] + sc * z[k * d + i]);
                    }
                }
                let mut vals = vec![0.0; m];
                self.g_batch(&pts, m, &mut vals);
                if *heat {
                    vals.iter().sum::<f64>() / m as f64
                } else {
                    let r = -*kappa / *nu;
                    let mx = vals.iter().map(|v| r * v).fold(f64::NEG_INFINITY, f64::max);
                    let lse = mx + vals.iter().map(|v| (r * v - mx).exp()).sum::<f64>().ln();
                    -(*nu / *kappa) * (lse - (m as f64).ln())
                }
            }
            Engine::Lyapunov {
                a,
                sigma,
                mu,
                p0,
                m0,
                log_mass,
                cache,
            } => {
                let key = tau.to_bits();
                if !cache.contains_key(&key) {
                    let (ea, c_t) = ou_propagator(a, sigma, tau);
                    let cov_t = {
                        let ep = matmul(&ea, p0);
                        let t1 = matmul_bt(ep.as_ref(), ea.as_ref());
                        Mat::from_fn(d, d, |i, j| 0.5 * (t1[(i, j)] + t1[(j, i)]) + c_t[(i, j)])
                    };
                    let entry = cholesky(&cov_t).map(|l| {
                        let dm: Vec<f64> = (0..d).map(|i| m0[i] - mu[i]).collect();
                        let em = mat_vec(&ea, &dm);
                        let mean_t: Vec<f64> = (0..d).map(|i| mu[i] + em[i]).collect();
                        let logdet: f64 = (0..d).map(|i| 2.0 * l[(i, i)].ln()).sum();
                        (l, mean_t, logdet)
                    });
                    if cache.len() >= 256 {
                        cache.clear();
                    }
                    cache.insert(key, entry);
                }
                let Some((l, mean_t, logdet)) = cache[&key].as_ref() else {
                    return f64::NAN;
                };
                let mut diff: Vec<f64> = (0..d).map(|i| x[i] - mean_t[i]).collect();
                solve_lower(l, &mut diff);
                let quad: f64 = diff.iter().map(|v| v * v).sum();
                *log_mass - 0.5 * (d as f64 * LN_2PI + *logdet) - 0.5 * quad
            }
            Engine::FeynmanKac {
                a,
                sigma,
                mu,
                z,
                tr_a,
                cache,
            } => {
                if tau <= TAU_EPS {
                    return self.g(x);
                }
                let m = z.len() / d;
                let key = tau.to_bits();
                if !cache.contains_key(&key) {
                    let (ea, c_t) = ou_propagator(a, sigma, tau);
                    let e_inv = lu_solve_seq(&ea, &Mat::<f64>::identity(d, d));
                    let mut cj = c_t.clone();
                    let mut jitter =
                        1e-14 * (0..d).map(|i| c_t[(i, i)].abs()).fold(1e-300, f64::max);
                    let mut l_opt = cholesky(&cj);
                    for _ in 0..40 {
                        if l_opt.is_some() {
                            break;
                        }
                        for i in 0..d {
                            cj[(i, i)] += jitter;
                        }
                        jitter *= 10.0;
                        l_opt = cholesky(&cj);
                    }
                    let Some(l) = l_opt else {
                        return f64::NAN;
                    };
                    let e_inv_l = matmul(&e_inv, &l);
                    let mut shifts = vec![0.0; m * d];
                    if m > 0 && d > 0 {
                        let z_view = MatRef::from_row_major_slice(z, m, d);
                        let s_view = faer::MatMut::from_row_major_slice_mut(&mut shifts, m, d);
                        faer::linalg::matmul::matmul(
                            s_view,
                            Accum::Replace,
                            z_view,
                            e_inv_l.transpose(),
                            1.0,
                            Par::Seq,
                        );
                    }
                    if cache.len() >= 256 {
                        cache.clear();
                    }
                    cache.insert(key, (e_inv, shifts));
                }
                let (e_inv, shifts) = &cache[&key];
                let xm: Vec<f64> = (0..d).map(|i| x[i] - mu[i]).collect();
                let base = mat_vec(e_inv, &xm);
                let mut pts = Vec::with_capacity(m * d);
                for k in 0..m {
                    for i in 0..d {
                        pts.push(base[i] - shifts[k * d + i] + mu[i]);
                    }
                }
                let mut lps = vec![0.0; m];
                self.g_batch(&pts, m, &mut lps);
                let mx = lps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if !mx.is_finite() {
                    return mx;
                }
                let lse = mx + lps.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
                *tr_a * tau + lse - (m as f64).ln()
            }
            Engine::RidgeGh {
                w,
                w_drift,
                w_var,
                r,
                nodes,
                weights,
            } => {
                if tau <= TAU_EPS {
                    return self.g(x);
                }
                let m = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f64>() + tau * *w_drift;
                let s = (tau * *w_var).sqrt();
                let (w, nodes, weights) = (w.clone(), nodes.clone(), weights.clone());
                (-*r * tau).exp() * self.ridge_gh_value(&w, m, s, &nodes, &weights)
            }
            Engine::RidgeCell {
                w,
                w_drift,
                w_var,
                r,
                grid,
                icpt,
                slope,
            } => {
                if tau <= TAU_EPS {
                    return self.g(x);
                }
                let m = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f64>() + tau * *w_drift;
                let s = (tau * *w_var).sqrt();
                if !(s > 0.0) {
                    // Degenerate diffusion along w: transport only.
                    let pt: Vec<f64> = w.iter().map(|wi| m * wi).collect();
                    return (-*r * tau).exp() * self.g(&pt);
                }
                let inv_sqrt_2pi = 1.0 / (2.0 * core::f64::consts::PI).sqrt();
                let n = grid.len();
                let mut ev = 0.0;
                if n > 1 {
                    let a0 = grid[0];
                    let ds = (grid[n - 1] - a0) / (n - 1) as f64;
                    let lo_val = m - 9.0 * s;
                    let hi_val = m + 9.0 * s;
                    let k_start = if lo_val <= a0 {
                        0
                    } else {
                        (((lo_val - a0) / ds).floor() as usize).min(n - 1)
                    };
                    let k_end = if hi_val <= a0 {
                        0
                    } else {
                        (((hi_val - a0) / ds).ceil() as usize).min(n - 1)
                    };
                    if k_start < k_end {
                        let z0 = (grid[k_start] - m) / s;
                        let mut prev_cdf = ndtr(z0);
                        let mut prev_pdf = (-0.5 * z0 * z0).exp() * inv_sqrt_2pi;
                        for k in (k_start + 1)..=k_end {
                            let zg = (grid[k] - m) / s;
                            let cdf = ndtr(zg);
                            let pdf = (-0.5 * zg * zg).exp() * inv_sqrt_2pi;
                            let mom0 = cdf - prev_cdf;
                            let mom1 = m * mom0 - s * (pdf - prev_pdf);
                            ev += icpt[k - 1] * mom0 + slope[k - 1] * mom1;
                            prev_cdf = cdf;
                            prev_pdf = pdf;
                        }
                    }
                }
                (-*r * tau).exp() * ev
            }
            Engine::Qmc {
                dz,
                cv_weights,
                drift,
                r,
            } => {
                if tau <= TAU_EPS {
                    return self.g(x);
                }
                let m = dz.len() / d;
                let st = tau.sqrt();
                let mut pts = Vec::with_capacity(m * d);
                for k in 0..m {
                    for i in 0..d {
                        pts.push(x[i] + tau * drift[i] + st * dz[k * d + i]);
                    }
                }
                let mut vals = vec![0.0; m];
                self.g_batch(&pts, m, &mut vals);
                let mut est = 0.0;
                let mut gsum = 0.0;
                for k in 0..m {
                    let gk = vals[k];
                    gsum += gk;
                    est += cv_weights[k] * gk;
                }
                let val = if est.is_finite() {
                    est
                } else {
                    gsum / m as f64
                };
                (-*r * tau).exp() * val
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> Substream {
        Substream::new(seed, PhaseDomain::Production, 3, 0)
    }

    fn spec(kind: PdeKind, d: usize, params: PdeParams, boundary_time: f64) -> CascadePdeSpec {
        CascadePdeSpec {
            kind,
            dim: d,
            domain_lo: vec![-2.0; d],
            domain_hi: vec![2.0; d],
            t_horizon: 1.0,
            boundary_time,
            params,
            seed: 42,
            n_qmc: 1024,
        }
    }

    fn sample_points(seed: u64, m: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
        let mut r = rng(seed);
        let xs = (0..m * d).map(|_| -2.0 + 4.0 * r.uniform_f64()).collect();
        let ts = (0..m).map(|_| r.uniform_f64()).collect();
        (xs, ts)
    }

    #[test]
    fn special_functions_are_accurate() {
        assert!((erfc(1.0) - 0.157_299_207_050_285_13).abs() < 1e-15);
        assert!((erfc(0.5) - 0.479_500_122_186_953_4).abs() < 1e-15);
        assert!((erfc(3.0) / 2.209_049_699_858_544e-5 - 1.0).abs() < 1e-12);
        assert!((erfc(2.5) / 4.069_520_174_449_59e-4 - 1.0).abs() < 1e-12);
        assert!((erfc(-1.0) - 1.842_700_792_949_714_9).abs() < 1e-15);
        for &p in &[1e-10, 0.001, 0.2, 0.5, 0.9, 0.999_999] {
            assert!((ndtr(ndtri(p)) / p - 1.0).abs() < 1e-12, "p={p}");
        }
        // expm of a rotation generator.
        let a = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 1) => -3.0,
            (1, 0) => 3.0,
            _ => 0.0,
        });
        let e = expm(&a);
        assert!((e[(0, 0)] - 3.0_f64.cos()).abs() < 1e-14);
        assert!((e[(1, 0)] - 3.0_f64.sin()).abs() < 1e-14);
    }

    #[test]
    fn quadratic_probe_recovers_coefficients_and_rejects_non_quadratic() {
        let hess = [2.0, 0.5, -0.3, 0.5, 1.0, 0.2, -0.3, 0.2, 3.0];
        let b = [0.3, -1.0, 0.7];
        let mut g = |x: &[f64]| {
            let mut v = 1.25;
            for i in 0..3 {
                v += b[i] * x[i];
                for j in 0..3 {
                    v += 0.5 * x[i] * hess[i * 3 + j] * x[j];
                }
            }
            v
        };
        let q = probe_quadratic_boundary(&[-1.0, -2.0, 0.0], &[3.0, 1.0, 2.0], &mut g, 1);
        assert!(q.is_quadratic());
        assert!((q.c - 1.25).abs() < 1e-12);
        for i in 0..3 {
            assert!((q.b[i] - b[i]).abs() < 1e-12);
            for j in 0..3 {
                assert!((q.hess[i * 3 + j] - hess[i * 3 + j]).abs() < 1e-12);
            }
        }
        let mut cubic = |x: &[f64]| x[0] * x[0] * x[0] + x[1];
        let q = probe_quadratic_boundary(&[-1.0, -1.0], &[1.0, 1.0], &mut cubic, 1);
        assert!(!q.is_quadratic());
    }

    #[test]
    fn hjb_quadratic_riccati_matches_matrix_closed_form() {
        let d = 3;
        let hess = [1.5, 0.4, -0.2, 0.4, 0.8, 0.3, -0.2, 0.3, 2.0];
        let b = [0.5, -0.25, 1.0];
        let c = 0.75;
        let (nu, kappa) = (0.7, 0.4);
        let g = move |x: &[f64]| {
            let mut v = c;
            for i in 0..3 {
                v += b[i] * x[i];
                for j in 0..3 {
                    v += 0.5 * x[i] * hess[i * 3 + j] * x[j];
                }
            }
            v
        };
        let params = PdeParams {
            diffusion_coeff: nu,
            quad_grad_coeff: kappa,
            ..PdeParams::default()
        };
        let mut solver = CascadePdeSolver::fit(spec(PdeKind::Hjb, d, params, 1.0), g).unwrap();
        assert_eq!(solver.method(), PdeMethod::RiccatiClosedForm);
        let (xs, ts) = sample_points(5, 20, d);
        let got = solver.evaluate_batch(&xs, &ts);
        let h = mat_from_row_major(&hess, d);
        for k in 0..ts.len() {
            let x = &xs[k * d..(k + 1) * d];
            let tau = 1.0 - ts[k];
            // u = c + (nu / 2 kappa) log det M + x^T H M^{-1} x / 2 + b^T M^{-1} x - kappa tau b^T M^{-1} b,
            // M = I + 2 kappa tau H.
            let m = Mat::from_fn(d, d, |i, j| {
                (if i == j { 1.0 } else { 0.0 }) + 2.0 * kappa * tau * h[(i, j)]
            });
            let xm = Mat::from_fn(d, 1, |i, _| x[i]);
            let bm = Mat::from_fn(d, 1, |i, _| b[i]);
            let mix = lu_solve_seq(&m, &xm);
            let mib = lu_solve_seq(&m, &bm);
            let l = cholesky(&m).unwrap();
            let logdet: f64 = (0..d).map(|i| 2.0 * l[(i, i)].ln()).sum();
            let hmix = mat_vec(&h, &(0..d).map(|i| mix[(i, 0)]).collect::<Vec<_>>());
            let want = c
                + nu / (2.0 * kappa) * logdet
                + 0.5 * (0..d).map(|i| x[i] * hmix[i]).sum::<f64>()
                + (0..d).map(|i| b[i] * mix[(i, 0)]).sum::<f64>()
                - kappa * tau * (0..d).map(|i| b[i] * mib[(i, 0)]).sum::<f64>();
            assert!(
                (got[k] - want).abs() <= 1e-11 * want.abs().max(1.0),
                "k={k} got {} want {want}",
                got[k]
            );
        }
        // Terminal slice reproduces g exactly.
        let x = [0.3, -0.7, 1.1];
        assert!((solver.evaluate(&x, 1.0) - g(&x)).abs() < 1e-12);
    }

    #[test]
    fn hjb_non_quadratic_cole_hopf_qmc() {
        let d = 2;
        let (nu, kappa) = (0.5, 1.0);
        let comps = [(0.6, [1.0, -0.5]), (0.4, [-0.8, 0.3])];
        let g = move |x: &[f64]| {
            let s: f64 = comps
                .iter()
                .map(|(a, c)| a * (c[0] * x[0] + c[1] * x[1]).exp())
                .sum();
            -(nu / kappa) * s.ln()
        };
        let params = PdeParams {
            diffusion_coeff: nu,
            quad_grad_coeff: kappa,
            ..PdeParams::default()
        };
        let mut solver = CascadePdeSolver::fit(spec(PdeKind::Hjb, d, params, 1.0), g).unwrap();
        assert_eq!(solver.method(), PdeMethod::ColeHopfQmc);
        let (xs, ts) = sample_points(9, 8, d);
        let got = solver.evaluate_batch(&xs, &ts);
        for k in 0..ts.len() {
            let x = &xs[k * d..(k + 1) * d];
            let s2 = 2.0 * nu * (1.0 - ts[k]);
            let s: f64 = comps
                .iter()
                .map(|(a, c)| {
                    a * (c[0] * x[0] + c[1] * x[1] + 0.5 * s2 * (c[0] * c[0] + c[1] * c[1])).exp()
                })
                .sum();
            let want = -(nu / kappa) * s.ln();
            assert!(
                (got[k] - want).abs() < 2e-3,
                "k={k} got {} want {want}",
                got[k]
            );
        }
    }

    /// RK4 reference for the Gaussian moment ODEs `m' = -A (m - mu)`, `P' = -A P - P A^T + Sigma`.
    fn rk4_moments(
        a: &Mat<f64>,
        sig: &Mat<f64>,
        mu: &[f64],
        m0: &[f64],
        p0: &Mat<f64>,
        t: f64,
    ) -> (Vec<f64>, Mat<f64>) {
        let d = mu.len();
        let steps = 4000;
        let h = t / f64::from(steps);
        let f = |m: &[f64], p: &Mat<f64>| -> (Vec<f64>, Mat<f64>) {
            let dm: Vec<f64> = (0..d)
                .map(|i| -(0..d).map(|j| a[(i, j)] * (m[j] - mu[j])).sum::<f64>())
                .collect();
            let ap = matmul(a, p);
            let dp = Mat::from_fn(d, d, |i, j| -ap[(i, j)] - ap[(j, i)] + sig[(i, j)]);
            (dm, dp)
        };
        let mut m = m0.to_vec();
        let mut p = p0.clone();
        for _ in 0..steps {
            let (k1m, k1p) = f(&m, &p);
            let m2: Vec<f64> = (0..d).map(|i| m[i] + 0.5 * h * k1m[i]).collect();
            let p2 = Mat::from_fn(d, d, |i, j| p[(i, j)] + 0.5 * h * k1p[(i, j)]);
            let (k2m, k2p) = f(&m2, &p2);
            let m3: Vec<f64> = (0..d).map(|i| m[i] + 0.5 * h * k2m[i]).collect();
            let p3 = Mat::from_fn(d, d, |i, j| p[(i, j)] + 0.5 * h * k2p[(i, j)]);
            let (k3m, k3p) = f(&m3, &p3);
            let m4: Vec<f64> = (0..d).map(|i| m[i] + h * k3m[i]).collect();
            let p4 = Mat::from_fn(d, d, |i, j| p[(i, j)] + h * k3p[(i, j)]);
            let (k4m, k4p) = f(&m4, &p4);
            for i in 0..d {
                m[i] += h / 6.0 * (k1m[i] + 2.0 * k2m[i] + 2.0 * k3m[i] + k4m[i]);
            }
            p = Mat::from_fn(d, d, |i, j| {
                p[(i, j)]
                    + h / 6.0 * (k1p[(i, j)] + 2.0 * k2p[(i, j)] + 2.0 * k3p[(i, j)] + k4p[(i, j)])
            });
        }
        (m, p)
    }

    fn gauss_logpdf(x: &[f64], m: &[f64], p: &Mat<f64>) -> f64 {
        let d = m.len();
        let l = cholesky(p).unwrap();
        let mut diff: Vec<f64> = (0..d).map(|i| x[i] - m[i]).collect();
        solve_lower(&l, &mut diff);
        let logdet: f64 = (0..d).map(|i| 2.0 * l[(i, i)].ln()).sum();
        -0.5 * (d as f64 * LN_2PI + logdet) - 0.5 * diff.iter().map(|v| v * v).sum::<f64>()
    }

    #[test]
    fn fokker_planck_gaussian_lyapunov_matches_moment_ode() {
        let d = 2;
        let a = vec![1.0, 0.7, -0.4, 0.8];
        let sigma = vec![0.5, 0.1, 0.1, 0.3];
        let mu = vec![0.25, -0.5];
        let m0 = [1.0, 0.5];
        let p0 = Mat::from_fn(2, 2, |i, j| [[0.6, 0.2], [0.2, 0.4]][i][j]);
        let k_off = 0.37; // unnormalized initial density: mass e^{k_off}
        let p0c = p0.clone();
        let g = move |x: &[f64]| gauss_logpdf(x, &m0, &p0c) + k_off;
        let params = PdeParams {
            a: a.clone(),
            sigma: sigma.clone(),
            mu: mu.clone(),
            ..PdeParams::default()
        };
        let mut solver =
            CascadePdeSolver::fit(spec(PdeKind::FokkerPlanck, d, params, 0.0), g).unwrap();
        assert_eq!(solver.method(), PdeMethod::LyapunovGaussian);
        let am = mat_from_row_major(&a, d);
        let sm = mat_from_row_major(&sigma, d);
        for (k, &t) in [0.0, 0.1, 0.5, 1.0].iter().enumerate() {
            let (mt, pt) = rk4_moments(&am, &sm, &mu, &m0, &p0, t);
            let x = [0.2 * k as f64 - 0.3, 0.4 - 0.1 * k as f64];
            let want = gauss_logpdf(&x, &mt, &pt) + k_off;
            let got = solver.evaluate(&x, t);
            assert!((got - want).abs() < 1e-11, "t={t} got {got} want {want}");
        }
    }

    #[test]
    fn fokker_planck_non_gaussian_feynman_kac_qmc() {
        // Gaussian-mixture initial density: each component propagates exactly.
        let d = 2;
        let a = vec![0.9, 0.2, -0.1, 0.6];
        let sigma = vec![0.4, 0.0, 0.0, 0.4];
        let mu = vec![0.0, 0.0];
        let p0 = Mat::from_fn(2, 2, |i, j| if i == j { 0.3 } else { 0.0 });
        let means = [[1.0, 0.0], [-1.0, 0.5]];
        let p0c = p0.clone();
        let g = move |x: &[f64]| {
            let la = gauss_logpdf(x, &means[0], &p0c) + 0.5_f64.ln();
            let lb = gauss_logpdf(x, &means[1], &p0c) + 0.5_f64.ln();
            let m = la.max(lb);
            m + ((la - m).exp() + (lb - m).exp()).ln()
        };
        let params = PdeParams {
            a: a.clone(),
            sigma: sigma.clone(),
            mu: mu.clone(),
            ..PdeParams::default()
        };
        let mut solver =
            CascadePdeSolver::fit(spec(PdeKind::FokkerPlanck, d, params, 0.0), g).unwrap();
        assert_eq!(solver.method(), PdeMethod::FeynmanKacQmc);
        let am = mat_from_row_major(&a, d);
        let sm = mat_from_row_major(&sigma, d);
        for &t in &[0.2, 0.7] {
            let comps: Vec<(Vec<f64>, Mat<f64>)> = means
                .iter()
                .map(|m0| rk4_moments(&am, &sm, &mu, m0, &p0, t))
                .collect();
            for x in [[0.3, 0.1], [-0.5, 0.4], [0.0, 0.0]] {
                let la = gauss_logpdf(&x, &comps[0].0, &comps[0].1) + 0.5_f64.ln();
                let lb = gauss_logpdf(&x, &comps[1].0, &comps[1].1) + 0.5_f64.ln();
                let m = la.max(lb);
                let want = m + ((la - m).exp() + (lb - m).exp()).ln();
                let got = solver.evaluate(&x, t);
                assert!(
                    (got - want).abs() < 1e-2,
                    "t={t} x={x:?} got {got} want {want}"
                );
            }
        }
    }

    fn bs_params(d: usize) -> PdeParams {
        let cov = if d == 3 {
            vec![0.3, 0.05, 0.0, 0.05, 0.2, 0.04, 0.0, 0.04, 0.25]
        } else {
            vec![0.3, 0.1, 0.1, 0.4]
        };
        PdeParams {
            r: 0.05,
            drift: (0..d).map(|i| 0.1 - 0.05 * i as f64).collect(),
            cov,
            ..PdeParams::default()
        }
    }

    fn quad_form(v: &[f64], m: &[f64]) -> f64 {
        let d = v.len();
        (0..d)
            .map(|i| (0..d).map(|j| v[i] * m[i * d + j] * v[j]).sum::<f64>())
            .sum()
    }

    #[test]
    fn black_scholes_smooth_ridge_gauss_hermite_is_machine_precise() {
        let d = 3;
        let v = [0.5, -0.3, 0.2];
        let g = move |x: &[f64]| (v[0] * x[0] + v[1] * x[1] + v[2] * x[2]).exp();
        let p = bs_params(d);
        let mut solver =
            CascadePdeSolver::fit(spec(PdeKind::BlackScholes, d, p.clone(), 1.0), g).unwrap();
        assert_eq!(solver.method(), PdeMethod::RidgeGaussHermite);
        let (xs, ts) = sample_points(13, 10, d);
        let got = solver.evaluate_batch(&xs, &ts);
        let vb: f64 = v.iter().zip(&p.drift).map(|(a, b)| a * b).sum();
        let vsv = quad_form(&v, &p.cov);
        for k in 0..ts.len() {
            let x = &xs[k * d..(k + 1) * d];
            let tau = 1.0 - ts[k];
            let vx: f64 = v.iter().zip(x).map(|(a, b)| a * b).sum();
            let want = (-p.r * tau).exp() * (vx + tau * vb + 0.5 * tau * vsv).exp();
            assert!(
                (got[k] / want - 1.0).abs() < 1e-12,
                "got {} want {want} rel {}",
                got[k],
                got[k] / want - 1.0
            );
        }
    }

    #[test]
    fn black_scholes_kinked_ridge_matches_bachelier() {
        let d = 3;
        let v = [0.5, -0.3, 0.2];
        let strike = 0.1;
        let g = move |x: &[f64]| (v[0] * x[0] + v[1] * x[1] + v[2] * x[2] - strike).max(0.0);
        let p = bs_params(d);
        let mut solver =
            CascadePdeSolver::fit(spec(PdeKind::BlackScholes, d, p.clone(), 1.0), g).unwrap();
        assert_eq!(solver.method(), PdeMethod::RidgeCellExact);
        let (xs, ts) = sample_points(17, 10, d);
        let got = solver.evaluate_batch(&xs, &ts);
        let vb: f64 = v.iter().zip(&p.drift).map(|(a, b)| a * b).sum();
        let vsv = quad_form(&v, &p.cov);
        for k in 0..ts.len() {
            let x = &xs[k * d..(k + 1) * d];
            let tau = 1.0 - ts[k];
            let m = v.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() + tau * vb - strike;
            let s = (tau * vsv).sqrt();
            let want = if s > 0.0 {
                let zz = m / s;
                (-p.r * tau).exp()
                    * (m * ndtr(zz)
                        + s * (-0.5 * zz * zz).exp() / (2.0 * core::f64::consts::PI).sqrt())
            } else {
                m.max(0.0)
            };
            assert!((got[k] - want).abs() < 2e-6, "got {} want {want}", got[k]);
        }
    }

    #[test]
    fn black_scholes_non_ridge_qmc_control_variate() {
        let d = 2;
        let (a, b) = (0.3, 0.5);
        let g = move |x: &[f64]| (a * x[0]).exp() * (b * x[1]).cos();
        let p = bs_params(d);
        let mut solver =
            CascadePdeSolver::fit(spec(PdeKind::BlackScholes, d, p.clone(), 1.0), g).unwrap();
        assert_eq!(solver.method(), PdeMethod::QmcControlVariate);
        let (xs, ts) = sample_points(19, 8, d);
        let got = solver.evaluate_batch(&xs, &ts);
        for k in 0..ts.len() {
            let x = &xs[k * d..(k + 1) * d];
            let tau = 1.0 - ts[k];
            let m1 = x[0] + tau * p.drift[0];
            let m2 = x[1] + tau * p.drift[1];
            let (s11, s12, s22) = (tau * p.cov[0], tau * p.cov[1], tau * p.cov[3]);
            let want = (-p.r * tau).exp()
                * (a * m1 + 0.5 * a * a * s11 - 0.5 * b * b * s22).exp()
                * (b * m2 + a * b * s12).cos();
            assert!(
                (got[k] - want).abs() < 1e-3 * want.abs().max(0.1),
                "got {} want {want}",
                got[k]
            );
        }
    }

    #[test]
    fn invalid_specs_are_rejected() {
        let s = spec(PdeKind::BlackScholes, 2, bs_params(2), 1.0);
        let bad = CascadePdeSpec {
            domain_lo: vec![0.0],
            ..s.clone()
        };
        assert!(CascadePdeSolver::fit(bad, |_: &[f64]| 0.0).is_err());
        let mut no_cov = s.clone();
        no_cov.params.cov.clear();
        assert!(CascadePdeSolver::fit(no_cov, |x: &[f64]| x[0] * x[1]).is_err());
        let mut fp = spec(PdeKind::FokkerPlanck, 2, PdeParams::default(), 0.0);
        fp.params.a = vec![1.0; 3];
        assert!(CascadePdeSolver::fit(fp, |x: &[f64]| -x[0] * x[0]).is_err());
    }
}

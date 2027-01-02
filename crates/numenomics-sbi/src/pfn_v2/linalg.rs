//! Pure-Rust, WASM-clean linear algebra, probability kernels, and quadrature for `pfn_v2`.

use crate::SbiError;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::{Mat, Par};
use numenomics_core::rng::Substream;
use numenomics_core::special::lgamma;
use std::f64::consts::PI;

pub(crate) type Result<T> = std::result::Result<T, SbiError>;

pub(crate) fn invalid(detail: impl Into<String>) -> SbiError {
    SbiError::InvalidConfig {
        detail: detail.into(),
    }
}

pub(crate) fn numerical(detail: impl Into<String>) -> SbiError {
    SbiError::NumericalFailure {
        detail: detail.into(),
    }
}

#[inline]
pub(crate) fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn softplus(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(crate) fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

pub(crate) fn logsumexp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let sum: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + sum.ln()
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    numenomics_core::simd::dot(a, b)
}

/// Dense row-major `Linear` layer (`y = W x + b`), shape `W: (out_dim, in_dim)`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LinearWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major weights of length `out_dim * in_dim`.
    pub weight: Vec<f64>,
    /// Bias of length `out_dim`.
    pub bias: Vec<f64>,
}

impl LinearWeights {
    pub fn validate(&self) -> Result<()> {
        if self.in_dim == 0 || self.out_dim == 0 {
            return Err(invalid("linear layer dimensions must be positive"));
        }
        if self.weight.len() != self.out_dim * self.in_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.out_dim * self.in_dim,
                actual: self.weight.len(),
            });
        }
        if self.bias.len() != self.out_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.out_dim,
                actual: self.bias.len(),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(numerical("non-finite linear weights"));
        }
        Ok(())
    }

    pub fn forward(&self, x: &[f64], out: &mut [f64]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for (o, (&b, out_slot)) in self.bias.iter().zip(out.iter_mut()).enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            *out_slot = b + dot(row, x);
        }
    }

    #[must_use]
    pub fn forward_vec(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.out_dim];
        self.forward(x, &mut out);
        out
    }
}

/// `LayerNorm` matching `PyTorch` `nn.LayerNorm(d, eps=1e-5)`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LayerNormWeights {
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    #[serde(default = "default_ln_eps")]
    pub eps: f64,
}

fn default_ln_eps() -> f64 {
    1e-5
}

impl LayerNormWeights {
    pub fn validate(&self) -> Result<()> {
        if self.weight.is_empty() || self.weight.len() != self.bias.len() {
            return Err(invalid("layer norm weight/bias mismatch"));
        }
        if !(self.eps > 0.0 && self.eps.is_finite()) {
            return Err(invalid("layer norm eps must be finite and positive"));
        }
        Ok(())
    }

    pub fn forward_in_place(&self, x: &mut [f64]) {
        let d = x.len() as f64;
        let mean = x.iter().sum::<f64>() / d;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / d;
        let inv_sd = 1.0 / (var + self.eps).sqrt();
        for ((xi, &w), &b) in x.iter_mut().zip(&self.weight).zip(&self.bias) {
            *xi = (*xi - mean) * inv_sd * w + b;
        }
    }
}

/// Lower-triangular Cholesky decomposition `L` (`L L^T = A`) of symmetric row-major `d x d` SPD matrix.
/// Clamps diagonal pivots smoothly at `eps` (matching `pure_cholesky` in Python).
pub(crate) fn cholesky_lower(a: &[f64], d: usize, eps: f64) -> Result<Vec<f64>> {
    if a.len() != d * d {
        return Err(SbiError::DimensionMismatch {
            expected: d * d,
            actual: a.len(),
        });
    }
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..i {
            let mut sum = f64::midpoint(a[i * d + j], a[j * d + i]);
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            let piv = l[j * d + j].max(1e-12);
            l[i * d + j] = sum / piv;
        }
        let mut diag = a[i * d + i];
        for k in 0..i {
            diag -= l[i * d + k] * l[i * d + k];
        }
        if !diag.is_finite() {
            return Err(numerical("non-finite Cholesky pivot"));
        }
        l[i * d + i] = diag.max(eps).sqrt();
    }
    Ok(l)
}

/// Strict Cholesky returning `Err` if matrix is not positive definite (used for exact GP factorizations).
pub(crate) fn cholesky_strict(a: &[f64], d: usize) -> Result<Vec<f64>> {
    if a.len() != d * d {
        return Err(SbiError::DimensionMismatch {
            expected: d * d,
            actual: a.len(),
        });
    }
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..i {
            let mut sum = f64::midpoint(a[i * d + j], a[j * d + i]);
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            l[i * d + j] = sum / l[j * d + j];
        }
        let mut diag = a[i * d + i];
        for k in 0..i {
            diag -= l[i * d + k] * l[i * d + k];
        }
        if !(diag > 0.0 && diag.is_finite()) {
            return Err(numerical("matrix is not positive definite"));
        }
        l[i * d + i] = diag.sqrt();
    }
    Ok(l)
}

/// Forward substitution solving `L x = b` for lower-triangular `L (d x d)`.
pub(crate) fn solve_lower_vec(l: &[f64], d: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; d];
    for i in 0..d {
        let mut rhs = b[i];
        let row = &l[i * d..i * d + i];
        for j in 0..i {
            rhs -= row[j] * x[j];
        }
        x[i] = rhs / l[i * d + i].max(1e-12);
    }
    x
}

/// Backward substitution solving `L^T x = b` for lower-triangular `L (d x d)`.
pub(crate) fn solve_upper_t_vec(l: &[f64], d: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; d];
    for i in (0..d).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..d {
            rhs -= l[j * d + i] * x[j];
        }
        x[i] = rhs / l[i * d + i].max(1e-12);
    }
    x
}

/// Solve `(L L^T) x = b`.
pub(crate) fn cholesky_solve_vec(l: &[f64], d: usize, b: &[f64]) -> Vec<f64> {
    let y = solve_lower_vec(l, d, b);
    solve_upper_t_vec(l, d, &y)
}

/// Solve `L X = B` where `L` is `d x d` lower-triangular and `B` is `d x k` row-major.
pub(crate) fn solve_lower_mat(l: &[f64], d: usize, b: &[f64], k: usize) -> Vec<f64> {
    let mut x = vec![0.0; d * k];
    for i in 0..d {
        let piv = l[i * d + i].max(1e-12);
        for c in 0..k {
            let mut rhs = b[i * k + c];
            for j in 0..i {
                rhs -= l[i * d + j] * x[j * k + c];
            }
            x[i * k + c] = rhs / piv;
        }
    }
    x
}

/// Invert lower-triangular `L (d x d)` -> `L^{-1} (d x d)` row-major.
pub(crate) fn invert_lower(l: &[f64], d: usize) -> Vec<f64> {
    let mut eye = vec![0.0; d * d];
    for i in 0..d {
        eye[i * d + i] = 1.0;
    }
    solve_lower_mat(l, d, &eye, d)
}

/// Symmetric eigendecomposition via `faer`: returns `(evals, evecs_col_major)` sorted ascending.
/// `evecs_row_major[i * d + k]` is component `i` of eigenvector `k`.
pub(crate) fn sym_eigh(a: &[f64], d: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if d == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut mat = Mat::<f64>::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            mat[(i, j)] = f64::midpoint(a[i * d + j], a[j * d + i]);
        }
    }
    let mut s = vec![0.0; d];
    let mut u = Mat::<f64>::zeros(d, d);
    let scratch = self_adjoint_evd_scratch::<f64>(
        d,
        ComputeEigenvectors::Yes,
        Par::Seq,
        faer::Spec::default(),
    );
    let mut mem = MemBuffer::new(scratch);
    let stack = MemStack::new(&mut mem);
    self_adjoint_evd(
        mat.as_ref(),
        faer::diag::DiagMut::from_slice_mut(&mut s),
        Some(u.as_mut()),
        Par::Seq,
        stack,
        faer::Spec::default(),
    )
    .map_err(|_| numerical("symmetric eigendecomposition failed"))?;
    let mut evecs = vec![0.0; d * d];
    for i in 0..d {
        for k in 0..d {
            evecs[i * d + k] = u[(i, k)];
        }
    }
    Ok((s, evecs))
}

/// Exact Gauss-Legendre nodes and weights on `[-1, 1]` via Golub-Welsch symmetric Jacobi matrix.
pub(crate) fn gauss_legendre(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(invalid("gauss_legendre order must be >= 1"));
    }
    if n == 1 {
        return Ok((vec![0.0], vec![2.0]));
    }
    let mut jac = vec![0.0; n * n];
    for k in 1..n {
        let kf = k as f64;
        let beta = kf / (4.0 * kf * kf - 1.0).sqrt();
        jac[(k - 1) * n + k] = beta;
        jac[k * n + (k - 1)] = beta;
    }
    let (nodes, evecs) = sym_eigh(&jac, n)?;
    let weights: Vec<f64> = (0..n).map(|k| 2.0 * evecs[k] * evecs[k]).collect();
    Ok((nodes, weights))
}

/// Exact 1D Student-t log-pdf.
#[inline]
pub(crate) fn student_t_logpdf(x: f64, df: f64, loc: f64, scale: f64) -> f64 {
    let s = scale.max(1e-15);
    let z = (x - loc) / s;
    let c = lgamma(f64::midpoint(df, 1.0)) - lgamma(0.5 * df) - 0.5 * (df * PI).ln() - s.ln();
    c - f64::midpoint(df, 1.0) * (z * z / df).ln_1p()
}

/// Exact 1D Normal log-pdf.
#[inline]
pub(crate) fn normal_logpdf(x: f64, loc: f64, scale: f64) -> f64 {
    let s = scale.max(1e-15);
    let z = (x - loc) / s;
    -0.5 * ((2.0 * PI).ln() + z * z) - s.ln()
}

/// Deterministic Marsaglia-Tsang Gamma(shape, 1) draw using `Substream`.
pub(crate) fn sample_gamma(shape: f64, rng: &mut Substream) -> f64 {
    if shape < 1.0 {
        let u = rng.uniform_f64().clamp(1e-15, 1.0 - 1e-15);
        return sample_gamma(shape + 1.0, rng) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = rng.uniform_f64().clamp(1e-15, 1.0 - 1e-15);
        if u < 1.0 - 0.0331 * x * x * x * x {
            return d * v3;
        }
        if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
}

/// Deterministic Chi-square(df) draw using `Substream`.
#[inline]
pub(crate) fn sample_chi2(df: f64, rng: &mut Substream) -> f64 {
    2.0 * sample_gamma(0.5 * df, rng)
}

/// Deterministic Student-t(df) draw using `Substream`.
#[inline]
pub(crate) fn sample_student_t(df: f64, rng: &mut Substream) -> f64 {
    let z = rng.normal_f64();
    let c2 = sample_chi2(df, rng).max(1e-12);
    z * (df / c2).sqrt()
}

/// Exact empirical quantile (linear interpolation, matching `NumPy` default).
pub(crate) fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let q_c = q.clamp(0.0, 1.0);
    let pos = q_c * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub(crate) fn quantile(xs: &[f64], q: f64) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(f64::total_cmp);
    quantile_sorted(&s, q)
}

/// Exact inverse standard normal CDF (Acklam rational approximation, accuracy `< 1.2e-9`).
pub(crate) fn probit(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    let p_c = p.clamp(1e-15, 1.0 - 1e-15);
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p_c < p_low {
        let q = (-2.0 * p_c.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p_c <= p_high {
        let q = p_c - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p_c).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Thin Householder QR factorization of row-major `a` (`rows x cols`), returning `(Q, R, k)`
/// with `k = rows.min(cols)`, `Q: (rows, k)` orthonormal (`Q^T Q = I_k`), and `R: (k, cols)`
/// upper triangular (`Q R = A` to machine precision, never squaring condition number!).
pub(crate) fn thin_qr(a: &[f64], rows: usize, cols: usize) -> Result<(Vec<f64>, Vec<f64>, usize)> {
    if a.len() != rows * cols {
        return Err(SbiError::DimensionMismatch {
            expected: rows * cols,
            actual: a.len(),
        });
    }
    let k_rank = rows.min(cols);
    let mut r_work = a.to_vec();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(k_rank);
    let mut betas: Vec<f64> = Vec::with_capacity(k_rank);

    for j in 0..k_rank {
        let len = rows - j;
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let x = r_work[(j + i) * cols + j];
            norm_sq += x * x;
        }
        let norm_x = norm_sq.sqrt();
        if norm_x == 0.0 || !norm_x.is_finite() {
            vs.push(vec![0.0; len]);
            betas.push(0.0);
            continue;
        }
        let mut v = vec![0.0; len];
        let x0 = r_work[j * cols + j];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        v[0] = x0 + sign * norm_x;
        let mut v_norm_sq = v[0] * v[0];
        for i in 1..len {
            let xi = r_work[(j + i) * cols + j];
            v[i] = xi;
            v_norm_sq += xi * xi;
        }
        let beta = if v_norm_sq > 0.0 {
            2.0 / v_norm_sq
        } else {
            0.0
        };
        if beta > 0.0 {
            for c in j..cols {
                let mut dot_vc = 0.0;
                for i in 0..len {
                    dot_vc += v[i] * r_work[(j + i) * cols + c];
                }
                let scale = beta * dot_vc;
                for i in 0..len {
                    r_work[(j + i) * cols + c] -= scale * v[i];
                }
            }
            for i in 1..len {
                r_work[(j + i) * cols + j] = 0.0;
            }
        }
        vs.push(v);
        betas.push(beta);
    }

    let mut r = vec![0.0; k_rank * cols];
    for i in 0..k_rank {
        r[i * cols..(i + 1) * cols].copy_from_slice(&r_work[i * cols..(i + 1) * cols]);
    }

    let mut q = vec![0.0; rows * k_rank];
    for j in 0..k_rank {
        q[j * k_rank + j] = 1.0;
    }
    for j in (0..k_rank).rev() {
        let beta = betas[j];
        if beta <= 0.0 {
            continue;
        }
        let v = &vs[j];
        let len = rows - j;
        for c in j..k_rank {
            let mut dot_vc = 0.0;
            for i in 0..len {
                dot_vc += v[i] * q[(j + i) * k_rank + c];
            }
            let scale = beta * dot_vc;
            for i in 0..len {
                q[(j + i) * k_rank + c] -= scale * v[i];
            }
        }
    }
    Ok((q, r, k_rank))
}

/// Re-orthogonalize a nearly orthogonal square `d x d` matrix in-place via sign-preserving Householder QR
/// so `||Q^T Q - I||_F < 1e-14` while preserving orientation and staying within float32 export precision.
pub(crate) fn orthogonalize_square_preserving_sign(q: &mut [f64], d: usize) -> Result<()> {
    let (mut q_orth, r, _) = thin_qr(q, d, d)?;
    for j in 0..d {
        if r[j * d + j] < 0.0 {
            for i in 0..d {
                q_orth[i * d + j] = -q_orth[i * d + j];
            }
        }
    }
    q.copy_from_slice(&q_orth);
    Ok(())
}

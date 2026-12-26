//! Nutpie geometric-mean mass matrix adaptation (Seyboldt 2024) and its low-rank +
//! diagonal Fisher-draw geometric-mean extension.
//!
//! # Why geometric-mean mass matrix adaptation?
//!
//! Standard Stan/NUTS adapts the diagonal inverse mass matrix using draw variance alone,
//! `M_i^{-1} = Var(theta_i)`. When a chain is partially trapped or truncated along a slow
//! coordinate, draw variance underestimates the true scale (`v = a * sigma^2` with `a < 1`),
//! while on heavy tails or stiff ridges gradient variance can be inflated (`g = b * sigma^{-2}`
//! with `b > 1`). Nutpie's geometric-mean estimator combines both draw and score variances:
//!
//! ```text
//! s_i = (Var(theta_i) / Var(d_i log_pi(theta)))^(1/4)
//! M_i^{-1} = s_i^2 = sqrt(Var(theta_i) / Var(d_i log_pi(theta)))
//! ```
//!
//! On any diagonal Gaussian `N(mu, diag(sigma_i^2))`, `Var(theta_i) = sigma_i^2` and
//! `Var(d_i log_pi) = sigma_i^{-2}`, so `sqrt(Var(theta_i) / Var(d_i log_pi)) = sigma_i^2`
//! exactly. Moreover, under multiplicative distortion `(a, b)` with `a <= 1 <= b`, the
//! geometric mean strictly minimizes the worst-case log-scale error `|ln(M_hat / sigma^2)|`
//! and the worst-case condition number among all estimators over `{v, g^{-1}}`.
//!
//! # Low-rank + diagonal extension (`LowRankDiagMetric`)
//!
//! For high-dimensional targets (GPs, hierarchical models, BNNs) where dense `O(d^2)`
//! Cholesky is prohibitive, [`LowRankDiagMetric`] whitens coordinates by the geometric-mean
//! diagonal `D` and extracts up to `r` orthonormal directions `u_m` via matrix-free
//! deflated power iteration, assigning each direction its exact geometric-mean eigenvalue
//! `lambda_m = sqrt((u_m^T Sigma_tilde u_m) / (u_m^T G_tilde u_m))`.
//!
//! All operations are deterministic, allocation-light, and WASM-clean (`--no-default-features`).

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::matmul::matmul;
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::{Accum, Auto, Conj, Mat, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};

/// Dimension threshold for exact BLAS-3 Gram + symmetric EVD vs. randomized block
/// subspace iteration in [`LowRankDiagMetric::from_draws_and_grads`].
const EXACT_EVD_MAX_DIM: usize = 256;

/// Divide-and-conquer recursion threshold for `faer::linalg::evd::self_adjoint_evd`.
const FAER_DC_THRESHOLD: usize = 32;

/// Deterministic seed for randomized block subspace iteration in `from_draws_and_grads`.
const SUBSPACE_ITER_SEED: u64 = 0x4D45_5452_4943_5152;

/// Compute weighted (or uniform) mean and variance per coordinate.
///
/// For unweighted samples (`weights = None`) with `n > 1`, uses the unbiased `n - 1`
/// denominator. For weighted samples with normalized weights `w`, uses the reliability-weight
/// denominator `1 - sum_k w_k^2` when strictly positive (otherwise unadjusted second moment).
pub fn weighted_mean_and_var(samples: &[&[f64]], weights: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let n = samples.len();
    let d = samples.first().map_or(0, |s| s.len());
    if n == 0 || d == 0 {
        return (vec![0.0; d], vec![0.0; d]);
    }
    let mut mean = vec![0.0; d];
    let mut var = vec![0.0; d];

    match weights {
        None => {
            let inv_n = 1.0 / n as f64;
            for s in samples {
                for j in 0..d {
                    mean[j] += s[j];
                }
            }
            for m in &mut mean {
                *m *= inv_n;
            }
            if n < 2 {
                return (mean, var);
            }
            let inv_nm1 = 1.0 / (n - 1) as f64;
            for s in samples {
                for j in 0..d {
                    let diff = s[j] - mean[j];
                    var[j] += diff * diff;
                }
            }
            for v in &mut var {
                *v *= inv_nm1;
            }
        }
        Some(w_raw) => {
            let w_sum: f64 = w_raw
                .iter()
                .copied()
                .filter(|x| x.is_finite() && *x > 0.0)
                .sum();
            if !(w_sum > 0.0) {
                return (mean, var);
            }
            let inv_w = 1.0 / w_sum;
            let mut w_sq_sum = 0.0;
            for (s, &wr) in samples.iter().zip(w_raw) {
                if !(wr.is_finite() && wr > 0.0) {
                    continue;
                }
                let wi = wr * inv_w;
                w_sq_sum += wi * wi;
                for j in 0..d {
                    mean[j] += wi * s[j];
                }
            }
            let denom = if 1.0 - w_sq_sum > f64::EPSILON {
                1.0 - w_sq_sum
            } else {
                1.0
            };
            for (s, &wr) in samples.iter().zip(w_raw) {
                if !(wr.is_finite() && wr > 0.0) {
                    continue;
                }
                let wi = wr * inv_w;
                for j in 0..d {
                    let diff = s[j] - mean[j];
                    var[j] += wi * diff * diff;
                }
            }
            for v in &mut var {
                *v /= denom;
            }
        }
    }
    (mean, var)
}

/// Standard Stan/NUTS draw-only diagonal inverse mass matrix `M_i^{-1} = Var(theta_i)`.
///
/// Coordinates with non-positive or non-finite variance fall back to `1.0`.
pub fn draw_only_diag_inv_mass(draws: &[&[f64]], weights: Option<&[f64]>) -> Vec<f64> {
    let (_, draw_var) = weighted_mean_and_var(draws, weights);
    draw_var
        .into_iter()
        .map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 })
        .collect()
}

/// Numerically stable geometric-mean ratio `sqrt(v / g)` computed in log-space as
/// `exp(0.5 * (ln v - ln g))` to prevent intermediate overflow/underflow for extreme
/// magnitudes (e.g. `v = 1e200, g = 1e-200`), with finite positive sanitization on all arms.
fn safe_geom_mean_ratio(v: f64, g: f64) -> f64 {
    let v_ok = v.is_finite() && v > 0.0;
    let g_ok = g.is_finite() && g > 0.0;
    let out = match (v_ok, g_ok) {
        (true, true) => (0.5 * (v.ln() - g.ln())).exp(),
        (true, false) => v,
        (false, true) => g.recip(),
        (false, false) => 1.0,
    };
    if out.is_finite() && out > 0.0 {
        out
    } else {
        1.0
    }
}

/// Nutpie geometric-mean diagonal inverse mass matrix (Seyboldt 2024):
/// `M_i^{-1} = sqrt(Var(theta_i) / Var(d_i log_pi(theta)))`.
///
/// Falls back cleanly when either variance is zero or non-finite:
/// - `v > 0` and `g > 0`: `exp(0.5 * (ln v - ln g))`
/// - `v > 0` only: `v`
/// - `g > 0` only (e.g. trapped coordinate): `1 / g`
/// - neither (or non-finite result): `1.0`
pub fn geometric_mean_diag_inv_mass(
    draws: &[&[f64]],
    grads: &[&[f64]],
    weights: Option<&[f64]>,
) -> Vec<f64> {
    let d = draws.first().map_or(0, |s| s.len());
    if draws.is_empty() || grads.len() != draws.len() || d == 0 {
        return draw_only_diag_inv_mass(draws, weights);
    }
    let (_, draw_var) = weighted_mean_and_var(draws, weights);
    let (_, grad_var) = weighted_mean_and_var(grads, weights);

    draw_var
        .into_iter()
        .zip(grad_var)
        .map(|(v, g)| safe_geom_mean_ratio(v, g))
        .collect()
}

/// Nutpie geometric-mean diagonal whitening scales:
/// `s_i = (Var(theta_i) / Var(d_i log_pi(theta)))^(1/4) = sqrt(M_i^{-1})`.
pub fn geometric_mean_diag_scales(
    draws: &[&[f64]],
    grads: &[&[f64]],
    weights: Option<&[f64]>,
) -> Vec<f64> {
    geometric_mean_diag_inv_mass(draws, grads, weights)
        .into_iter()
        .map(f64::sqrt)
        .collect()
}

/// Low-rank + diagonal Fisher-draw geometric-mean metric:
///
/// ```text
/// M^{-1} = D^{1/2} (I + sum_{m=1}^r (lambda_m - 1) u_m u_m^T) D^{1/2}
/// ```
///
/// where `D` is the Nutpie geometric-mean diagonal inverse mass, `{u_m}` are orthonormal
/// directions in `D`-whitened space, and `lambda_m = sqrt((u_m^T Sigma_w u_m) / (u_m^T G_w u_m))`
/// is the exact geometric-mean eigenvalue along `u_m`.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankDiagMetric {
    diag: Vec<f64>,
    sqrt_diag: Vec<f64>,
    inv_sqrt_diag: Vec<f64>,
    basis: Vec<Vec<f64>>,
    eigvals: Vec<f64>,
    sqrt_eigvals: Vec<f64>,
    inv_sqrt_eigvals: Vec<f64>,
}

impl LowRankDiagMetric {
    /// Construct a purely diagonal metric (`rank = 0`) from positive inverse-mass entries.
    pub fn diagonal(diag: Vec<f64>) -> Self {
        let clean: Vec<f64> = diag
            .into_iter()
            .map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 })
            .collect();
        let sqrt_diag: Vec<f64> = clean.iter().map(|&v| v.sqrt()).collect();
        let inv_sqrt_diag: Vec<f64> = sqrt_diag.iter().map(|&s| s.recip()).collect();
        Self {
            diag: clean,
            sqrt_diag,
            inv_sqrt_diag,
            basis: Vec::new(),
            eigvals: Vec::new(),
            sqrt_eigvals: Vec::new(),
            inv_sqrt_eigvals: Vec::new(),
        }
    }

    /// Construct from explicit diagonal `diag`, orthonormal whitened directions `basis`,
    /// and positive eigenvalues `eigvals`.
    pub fn from_parts(diag: Vec<f64>, basis: Vec<Vec<f64>>, eigvals: &[f64]) -> Self {
        let mut m = Self::diagonal(diag);
        let d = m.diag.len();
        let mut ortho_basis: Vec<Vec<f64>> = Vec::new();
        let mut clean_eigs: Vec<f64> = Vec::new();

        for (mut u, &lam) in basis.into_iter().zip(eigvals.iter()) {
            if u.len() != d || !lam.is_finite() || !(lam > 0.0) {
                continue;
            }
            if !u.iter().all(|x| x.is_finite()) {
                continue;
            }
            // Scale by max_abs before normalizing to avoid overflow/underflow on huge/tiny inputs.
            let max_abs = u.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if !(max_abs > 0.0) {
                continue;
            }
            for ui in &mut u {
                *ui /= max_abs;
            }
            let init_norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !(init_norm.is_finite() && init_norm > 0.0) {
                continue;
            }
            for ui in &mut u {
                *ui /= init_norm;
            }
            // Two-pass Modified Gram-Schmidt (DGKS) on unit-normalized inputs.
            for _ in 0..2 {
                for prev in &ortho_basis {
                    let dot: f64 = u.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for (ui, &pi) in u.iter_mut().zip(prev) {
                        *ui -= dot * pi;
                    }
                }
            }
            let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm.is_finite() && norm > f64::EPSILON.sqrt() {
                for ui in &mut u {
                    *ui /= norm;
                }
                ortho_basis.push(u);
                clean_eigs.push(lam);
            }
        }
        m.sqrt_eigvals = clean_eigs.iter().map(|&l| l.sqrt()).collect();
        m.inv_sqrt_eigvals = m.sqrt_eigvals.iter().map(|&s| s.recip()).collect();
        m.basis = ortho_basis;
        m.eigvals = clean_eigs;
        m
    }

    /// Construct from already-orthonormal whitened directions `basis` and positive
    /// eigenvalues `eigvals` (produced by symmetric EVD or thin QR).
    fn from_orthonormal_parts(diag: Vec<f64>, basis: Vec<Vec<f64>>, eigvals: Vec<f64>) -> Self {
        let mut m = Self::diagonal(diag);
        m.sqrt_eigvals = eigvals.iter().map(|&l| l.sqrt()).collect();
        m.inv_sqrt_eigvals = m.sqrt_eigvals.iter().map(|&s| s.recip()).collect();
        m.basis = basis;
        m.eigvals = eigvals;
        m
    }

    /// Fit a low-rank + diagonal Fisher-draw geometric-mean metric from draws and gradients
    /// using BLAS-3 `faer` (`Par::Seq`) exact symmetric EVD (for `d <= 256` or large rank)
    /// or deterministic Philox-seeded randomized block subspace iteration with thin QR
    /// (for `d > 256` and small `max_rank`).
    ///
    /// `max_rank` bounds the number of low-rank directions (e.g. `0` yields pure diagonal
    /// Nutpie adaptation; `r > 0` captures the top `r` correlated ridge/funnel directions).
    pub fn from_draws_and_grads(
        draws: &[&[f64]],
        grads: &[&[f64]],
        weights: Option<&[f64]>,
        max_rank: usize,
    ) -> Self {
        let d = draws.first().map_or(0, |s| s.len());
        let n = draws.len();
        if n == 0 || d == 0 || grads.len() != n {
            let diag = geometric_mean_diag_inv_mass(draws, grads, weights);
            return Self::diagonal(diag);
        }

        let (mean_x, draw_var) = weighted_mean_and_var(draws, weights);
        let (mean_g, grad_var) = weighted_mean_and_var(grads, weights);
        let diag: Vec<f64> = draw_var
            .into_iter()
            .zip(grad_var)
            .map(|(v, g)| safe_geom_mean_ratio(v, g))
            .collect();

        if max_rank == 0 || d < 2 || n < 2 {
            return Self::diagonal(diag);
        }

        // Normalized sample weights with reliability denominator -> row scale sqrt(w_i / denom).
        let mut row_scale = vec![0.0_f64; n];
        match weights {
            None => {
                let s = (1.0 / (n - 1) as f64).sqrt();
                row_scale.fill(s);
            }
            Some(wr) => {
                let w_sum: f64 = wr
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .sum();
                if !(w_sum > 0.0) {
                    return Self::diagonal(diag);
                }
                let inv_w = 1.0 / w_sum;
                let mut w_sq = 0.0;
                for &w in wr {
                    if w.is_finite() && w > 0.0 {
                        let wi = w * inv_w;
                        w_sq += wi * wi;
                    }
                }
                let denom = if 1.0 - w_sq > f64::EPSILON {
                    1.0 - w_sq
                } else {
                    1.0
                };
                let inv_denom = inv_w / denom;
                for (i, &w) in wr.iter().enumerate() {
                    if w.is_finite() && w > 0.0 {
                        row_scale[i] = (w * inv_denom).sqrt();
                    }
                }
            }
        }

        let sqrt_d: Vec<f64> = diag.iter().map(|&v| v.sqrt()).collect();
        let inv_sqrt_d: Vec<f64> = sqrt_d.iter().map(|&s| s.recip()).collect();

        // Contiguous column-major whitened centered matrices:
        //   X_w[(i, j)] = sqrt(w_i / denom) * (x_ij - mean_x_j) * D_j^{-1/2}
        //   G_w[(i, j)] = sqrt(w_i / denom) * (g_ij - mean_g_j) * D_j^{1/2}
        // so Sigma_w = X_w^T X_w and G_cov = G_w^T G_w.
        let mut x_w = Mat::<f64>::zeros(n, d);
        let mut g_w = Mat::<f64>::zeros(n, d);
        for j in 0..d {
            let mx = mean_x[j];
            let mg = mean_g[j];
            let isd = inv_sqrt_d[j];
            let sd = sqrt_d[j];
            let mut x_col = x_w.col_mut(j);
            let mut g_col = g_w.col_mut(j);
            for i in 0..n {
                let sc = row_scale[i];
                if sc == 0.0 {
                    continue;
                }
                let xv = (draws[i][j] - mx) * isd * sc;
                let gv = (grads[i][j] - mg) * sd * sc;
                if !xv.is_finite() || !gv.is_finite() {
                    return Self::diagonal(diag);
                }
                x_col[i] = xv;
                g_col[i] = gv;
            }
        }

        let rank_cap = max_rank.min(d).min(n - 1);
        let tol = f64::EPSILON.sqrt();

        // Compute top orthonormal basis U (d x r_keep) and draw eigenvalues v_m = u_m^T Sigma_w u_m.
        let (u_mat, v_eigs) = if d <= EXACT_EVD_MAX_DIM || rank_cap >= d / 4 {
            match exact_top_eigenspace(&x_w, rank_cap, tol) {
                Some(pair) => pair,
                None => return Self::diagonal(diag),
            }
        } else {
            match randomized_top_eigenspace(&x_w, rank_cap, tol) {
                Some(pair) => pair,
                None => return Self::diagonal(diag),
            }
        };

        let r_keep = v_eigs.len();
        if r_keep == 0 {
            return Self::diagonal(diag);
        }

        // Compute directional score variances g_m = ||G_w u_m||_2^2 via one BLAS-3 GEMM.
        let mut g_u = Mat::<f64>::zeros(n, r_keep);
        matmul(
            g_u.as_mut(),
            Accum::Replace,
            g_w.as_ref(),
            u_mat.as_ref(),
            1.0,
            Par::Seq,
        );

        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(r_keep);
        let mut eigvals: Vec<f64> = Vec::with_capacity(r_keep);
        for m in 0..r_keep {
            let vm = v_eigs[m];
            let gu_col = g_u.col(m);
            let mut gm = 0.0_f64;
            for i in 0..n {
                let v = gu_col[i];
                gm += v * v;
            }
            let lam = safe_geom_mean_ratio(vm, gm);
            if lam.is_finite() && lam > 0.0 && (lam - 1.0).abs() > tol {
                let u_col = u_mat.col(m);
                let mut u_vec = Vec::with_capacity(d);
                for i in 0..d {
                    u_vec.push(u_col[i]);
                }
                basis.push(u_vec);
                eigvals.push(lam);
            }
        }

        Self::from_orthonormal_parts(diag, basis, eigvals)
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.diag.len()
    }

    /// Number of low-rank directions.
    pub fn rank(&self) -> usize {
        self.basis.len()
    }

    /// Diagonal inverse mass `D`.
    pub fn diag(&self) -> &[f64] {
        &self.diag
    }

    /// Orthonormal whitened basis `{u_m}`.
    pub fn basis(&self) -> &[Vec<f64>] {
        &self.basis
    }

    /// Geometric-mean eigenvalues `{lambda_m}`.
    pub fn eigvals(&self) -> &[f64] {
        &self.eigvals
    }

    /// Marginal diagonal of `M^{-1} = D^{1/2} (I + sum_m (lambda_m - 1) u_m u_m^T) D^{1/2}`.
    pub fn diag_variances(&self) -> Vec<f64> {
        let d = self.diag.len();
        let mut out = self.diag.clone();
        for (u, &lam) in self.basis.iter().zip(&self.eigvals) {
            let delta = lam - 1.0;
            for j in 0..d {
                out[j] += self.diag[j] * delta * u[j] * u[j];
            }
        }
        out
    }

    /// Velocity `out = M^{-1} p` in `O(r * d)`.
    pub fn velocity_into(&self, p: &[f64], out: &mut [f64]) {
        let d = self.diag.len();
        // z = D^{1/2} p
        for j in 0..d {
            out[j] = self.sqrt_diag[j] * p[j];
        }
        // z <- (I + sum_m (lambda_m - 1) u_m u_m^T) z
        for (u, &lam) in self.basis.iter().zip(&self.eigvals) {
            let delta = lam - 1.0;
            let dot: f64 = u.iter().zip(&out[..d]).map(|(a, b)| a * b).sum();
            let scale = delta * dot;
            for j in 0..d {
                out[j] += scale * u[j];
            }
        }
        // out = D^{1/2} z
        for j in 0..d {
            out[j] *= self.sqrt_diag[j];
        }
    }

    /// Kinetic energy `0.5 * p^T M^{-1} p` in `O(r * d)`.
    pub fn kinetic(&self, p: &[f64]) -> f64 {
        let d = self.diag.len();
        let mut z_norm2 = 0.0;
        let mut z = vec![0.0; d];
        for j in 0..d {
            let zj = self.sqrt_diag[j] * p[j];
            z[j] = zj;
            z_norm2 += zj * zj;
        }
        let mut extra = 0.0;
        for (u, &lam) in self.basis.iter().zip(&self.eigvals) {
            let dot: f64 = u.iter().zip(&z).map(|(a, b)| a * b).sum();
            extra += (lam - 1.0) * dot * dot;
        }
        f64::midpoint(z_norm2, extra)
    }

    /// Squared norm `x^T M x` in metric units (`M = (M^{-1})^{-1}`) in `O(r * d)`.
    pub fn mass_norm2(&self, x: &[f64]) -> f64 {
        let d = self.diag.len();
        let mut w_norm2 = 0.0;
        let mut w = vec![0.0; d];
        for j in 0..d {
            let wj = self.inv_sqrt_diag[j] * x[j];
            w[j] = wj;
            w_norm2 += wj * wj;
        }
        let mut extra = 0.0;
        for (u, &lam) in self.basis.iter().zip(&self.eigvals) {
            let dot: f64 = u.iter().zip(&w).map(|(a, b)| a * b).sum();
            extra += (lam.recip() - 1.0) * dot * dot;
        }
        w_norm2 + extra
    }

    /// Sample momentum `p ~ N(0, M)` in `O(r * d)`.
    pub fn sample_momentum(&self, rng: &mut Substream) -> Vec<f64> {
        let d = self.diag.len();
        let mut z = vec![0.0; d];
        rng.fill_normal_f64(&mut z);
        // w = (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T) z, so Cov(w) = I + sum_m (lambda_m^{-1} - 1) u_m u_m^T
        let mut w = z.clone();
        for (u, &inv_s) in self.basis.iter().zip(&self.inv_sqrt_eigvals) {
            let delta = inv_s - 1.0;
            let dot: f64 = u.iter().zip(&z).map(|(a, b)| a * b).sum();
            let scale = delta * dot;
            for j in 0..d {
                w[j] += scale * u[j];
            }
        }
        // p = D^{-1/2} w => Cov(p) = M.
        for j in 0..d {
            w[j] *= self.inv_sqrt_diag[j];
        }
        w
    }

    /// Forward whitening `M^{-1/2} z` (symmetric square root of `M^{-1}` in `D`-whitened coords: `D^{1/2} S_lr`).
    pub fn mul_sqrt_inv_mass(&self, z: &[f64]) -> Vec<f64> {
        let d = self.diag.len();
        let mut out = z[..d].to_vec();
        for (u, &s) in self.basis.iter().zip(&self.sqrt_eigvals) {
            let delta = s - 1.0;
            let dot: f64 = u.iter().zip(&z[..d]).map(|(a, b)| a * b).sum();
            let scale = delta * dot;
            for j in 0..d {
                out[j] += scale * u[j];
            }
        }
        for j in 0..d {
            out[j] *= self.sqrt_diag[j];
        }
        out
    }

    /// Inverse whitening `M^{1/2} x` (`S_lr^{-1} D^{-1/2} x`).
    pub fn solve_sqrt_inv_mass(&self, x: &[f64]) -> Vec<f64> {
        let d = self.diag.len();
        let w: Vec<f64> = x[..d]
            .iter()
            .zip(&self.inv_sqrt_diag)
            .map(|(a, b)| a * b)
            .collect();
        let mut out = w.clone();
        for (u, &inv_s) in self.basis.iter().zip(&self.inv_sqrt_eigvals) {
            let delta = inv_s - 1.0;
            let dot: f64 = u.iter().zip(&w).map(|(a, b)| a * b).sum();
            let scale = delta * dot;
            for j in 0..d {
                out[j] += scale * u[j];
            }
        }
        out
    }
}

/// Symmetric eigendecomposition of a `k x k` symmetric `Mat<f64>` using `faer` (`Par::Seq`).
/// Returns `(eigenvalues, eigenvectors)` with eigenvector `m` in column `m`.
fn sym_evd_seq(sym_mat: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let k = sym_mat.nrows();
    if k == 0 {
        return Some((Vec::new(), Mat::zeros(0, 0)));
    }
    let mut lower = Mat::<f64>::zeros(k, k);
    for j in 0..k {
        for i in j..k {
            let v = f64::midpoint(sym_mat[(i, j)], sym_mat[(j, i)]);
            if !v.is_finite() {
                return None;
            }
            lower[(i, j)] = v;
        }
    }
    let mut params = <SelfAdjointEvdParams as Auto<f64>>::auto();
    params.recursion_threshold = FAER_DC_THRESHOLD;
    let spec: Spec<SelfAdjointEvdParams, f64> = params.into();
    let mut s = Diag::<f64>::zeros(k);
    let mut u = Mat::<f64>::zeros(k, k);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        k,
        ComputeEigenvectors::Yes,
        Par::Seq,
        spec,
    ));
    self_adjoint_evd(
        lower.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        spec,
    )
    .ok()?;
    let s_col = s.column_vector();
    let mut vals = Vec::with_capacity(k);
    for m in 0..k {
        let v = s_col[m];
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
    }
    for j in 0..k {
        let col = u.col(j);
        for i in 0..k {
            if !col[i].is_finite() {
                return None;
            }
        }
    }
    Some((vals, u))
}

/// Exact top-`rank_cap` eigenspace of `Sigma_w = X_w^T X_w` via `Par::Seq` GEMM + `self_adjoint_evd`.
fn exact_top_eigenspace(x_w: &Mat<f64>, rank_cap: usize, tol: f64) -> Option<(Mat<f64>, Vec<f64>)> {
    let d = x_w.ncols();
    let mut sigma = Mat::<f64>::zeros(d, d);
    matmul(
        sigma.as_mut(),
        Accum::Replace,
        x_w.as_ref().transpose(),
        x_w.as_ref(),
        1.0,
        Par::Seq,
    );
    let (vals, evecs) = sym_evd_seq(&sigma)?;
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]).then_with(|| a.cmp(&b)));

    let kept: Vec<usize> = order
        .into_iter()
        .filter(|&idx| vals[idx] > tol)
        .take(rank_cap)
        .collect();
    let r = kept.len();
    let mut u_out = Mat::<f64>::zeros(d, r);
    let mut v_eigs = Vec::with_capacity(r);
    for (col_idx, &src) in kept.iter().enumerate() {
        let src_col = evecs.col(src);
        let mut dst_col = u_out.col_mut(col_idx);
        for i in 0..d {
            dst_col[i] = src_col[i];
        }
        v_eigs.push(vals[src]);
    }
    Some((u_out, v_eigs))
}

/// Deterministic Philox-seeded randomized block subspace iteration (`Par::Seq` GEMM + thin QR)
/// for the top-`rank_cap` eigenspace of `Sigma_w = X_w^T X_w` when `d > 256` and `rank_cap < d / 4`.
fn randomized_top_eigenspace(
    x_w: &Mat<f64>,
    rank_cap: usize,
    tol: f64,
) -> Option<(Mat<f64>, Vec<f64>)> {
    let n = x_w.nrows();
    let d = x_w.ncols();
    let ell = (rank_cap + 12).min(d);
    if ell == 0 {
        return Some((Mat::zeros(d, 0), Vec::new()));
    }

    let mut rng = Substream::new(
        SUBSPACE_ITER_SEED,
        PhaseDomain::Pilot,
        u32::try_from(d).unwrap_or(u32::MAX),
        rank_cap as u64,
    );
    let mut q = Mat::<f64>::zeros(d, ell);
    for j in 0..ell {
        let mut col = q.col_mut(j);
        for i in 0..d {
            col[i] = rng.normal_f64();
        }
    }

    let block_size = recommended_block_size::<f64>(d, ell).max(1);
    let mut q_coeff = Mat::<f64>::zeros(block_size, ell);
    let qr_req = qr_in_place_scratch::<f64>(d, ell, block_size, Par::Seq, Spec::default());
    let app_req =
        apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(d, block_size, ell);
    let mut mem = MemBuffer::new(qr_req.or(app_req));

    let mut z = Mat::<f64>::zeros(n, ell);
    let mut y = Mat::<f64>::zeros(d, ell);

    // 4 subspace iterations of Y = (X_w^T X_w) Q with thin-QR orthonormalization.
    let mut eff_rank = ell;
    for _ in 0..4 {
        matmul(
            z.as_mut(),
            Accum::Replace,
            x_w.as_ref(),
            q.as_ref(),
            1.0,
            Par::Seq,
        );
        matmul(
            y.as_mut(),
            Accum::Replace,
            x_w.as_ref().transpose(),
            z.as_ref(),
            1.0,
            Par::Seq,
        );
        let info = qr_in_place(
            y.as_mut(),
            q_coeff.as_mut(),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        );
        if info.rank == 0 {
            return Some((Mat::zeros(d, 0), Vec::new()));
        }
        eff_rank = info.rank.min(ell);
        q.fill(0.0);
        for j in 0..ell {
            q[(j, j)] = 1.0;
        }
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            y.as_ref(),
            q_coeff.as_ref(),
            Conj::No,
            q.as_mut(),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        for j in 0..eff_rank {
            let col = q.col(j);
            for i in 0..d {
                if !col[i].is_finite() {
                    return None;
                }
            }
        }
    }

    let q_sub = q.as_ref().subcols(0, eff_rank);
    let mut z_sub = Mat::<f64>::zeros(n, eff_rank);
    matmul(
        z_sub.as_mut(),
        Accum::Replace,
        x_w.as_ref(),
        q_sub,
        1.0,
        Par::Seq,
    );
    let mut b_mat = Mat::<f64>::zeros(eff_rank, eff_rank);
    matmul(
        b_mat.as_mut(),
        Accum::Replace,
        z_sub.as_ref().transpose(),
        z_sub.as_ref(),
        1.0,
        Par::Seq,
    );

    let (vals_b, evecs_b) = sym_evd_seq(&b_mat)?;
    let mut order: Vec<usize> = (0..eff_rank).collect();
    order.sort_by(|&a, &b| vals_b[b].total_cmp(&vals_b[a]).then_with(|| a.cmp(&b)));
    let kept: Vec<usize> = order
        .into_iter()
        .filter(|&idx| vals_b[idx] > tol)
        .take(rank_cap)
        .collect();
    let r = kept.len();
    if r == 0 {
        return Some((Mat::zeros(d, 0), Vec::new()));
    }

    let mut v_top = Mat::<f64>::zeros(eff_rank, r);
    let mut v_eigs = Vec::with_capacity(r);
    for (col_idx, &src) in kept.iter().enumerate() {
        let src_col = evecs_b.col(src);
        let mut dst_col = v_top.col_mut(col_idx);
        for i in 0..eff_rank {
            dst_col[i] = src_col[i];
        }
        v_eigs.push(vals_b[src]);
    }
    let mut u_out = Mat::<f64>::zeros(d, r);
    matmul(
        u_out.as_mut(),
        Accum::Replace,
        q_sub,
        v_top.as_ref(),
        1.0,
        Par::Seq,
    );
    Some((u_out, v_eigs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_recovery_on_ill_conditioned_diagonal_gaussian() {
        // Diagonal Gaussian with kappa = 10^4 (sigma_0 = 100, sigma_1 = 1, ...).
        let sigmas = [100.0_f64, 1.0, 0.1, 10.0];
        let d = sigmas.len();
        let mut rng = crate::sampling::stream(
            0xABCD_0001,
            numenomics_core::rng::PhaseDomain::Pilot,
            0,
            crate::sampling::StreamTag::Proposal,
            0,
        );
        let n = 4000;
        let mut draws = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        for _ in 0..n {
            let mut z = vec![0.0; d];
            rng.fill_normal_f64(&mut z);
            let x: Vec<f64> = z.iter().zip(&sigmas).map(|(zi, s)| zi * s).collect();
            let g: Vec<f64> = x.iter().zip(&sigmas).map(|(xi, s)| -xi / (s * s)).collect();
            draws.push(x);
            grads.push(g);
        }
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();
        let gm = geometric_mean_diag_inv_mass(&d_refs, &g_refs, None);
        for (i, (&got, &s)) in gm.iter().zip(&sigmas).enumerate() {
            let true_var = s * s;
            let rel = (got - true_var).abs() / true_var;
            assert!(
                rel < 0.08,
                "coord {i}: got {got}, expected {true_var} (rel={rel})"
            );
        }
    }

    #[test]
    fn scale_equivariance_holds_algebraically() {
        let draws_a = [vec![1.0, -2.0], vec![3.0, 4.0], vec![-1.0, 0.0]];
        let grads_a = [vec![-0.5, 1.0], vec![-1.5, -2.0], vec![0.5, 0.0]];
        let c = [3.5_f64, 0.25_f64];
        let draws_b: Vec<Vec<f64>> = draws_a
            .iter()
            .map(|x| vec![x[0] * c[0], x[1] * c[1]])
            .collect();
        let grads_b: Vec<Vec<f64>> = grads_a
            .iter()
            .map(|g| vec![g[0] / c[0], g[1] / c[1]])
            .collect();

        let da: Vec<&[f64]> = draws_a.iter().map(Vec::as_slice).collect();
        let ga: Vec<&[f64]> = grads_a.iter().map(Vec::as_slice).collect();
        let db: Vec<&[f64]> = draws_b.iter().map(Vec::as_slice).collect();
        let gb: Vec<&[f64]> = grads_b.iter().map(Vec::as_slice).collect();

        let ma = geometric_mean_diag_inv_mass(&da, &ga, None);
        let mb = geometric_mean_diag_inv_mass(&db, &gb, None);
        for i in 0..2 {
            let expected = ma[i] * c[i] * c[i];
            assert!((mb[i] - expected).abs() < 1e-12 * expected);
        }
    }

    #[test]
    fn minimax_log_error_beats_draw_only_under_trapping() {
        // Case 1: Trapped slow coordinate with a = 0.04 (|ln a| = ln 25 ~ 3.219) and
        // gradient variance inflated by b = 4.0 (|ln b| = ln 4 ~ 1.386).
        // Geometric mean gives sqrt(0.04 / 4.0) = 0.1 * sigma^2, whose log-error
        // (1/2)|ln(a/b)| = ln 10 ~ 2.303 is strictly less than max(|ln a|, |ln b|) = ln 25.
        let sigma = 10.0_f64;
        let base_z = [-1.5, -0.5, 0.5, 1.5, -1.0, 1.0, -0.2, 0.2];
        let draws: Vec<Vec<f64>> = base_z.iter().map(|&z| vec![z * sigma * 0.2]).collect();
        let grads: Vec<Vec<f64>> = base_z.iter().map(|&z| vec![-z / sigma * 2.0]).collect();
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();

        let gm = geometric_mean_diag_inv_mass(&d_refs, &g_refs, None)[0];
        let draw_only = draw_only_diag_inv_mass(&d_refs, None)[0];
        let true_var = sigma * sigma;

        let gm_err = (gm / true_var).ln().abs();
        let draw_err = (draw_only / true_var).ln().abs();
        assert!(
            gm_err < draw_err,
            "expected gm_err ({gm_err}) < draw_err ({draw_err})"
        );

        // Case 2: Opposite distortions a = 0.01, b = 0.01 (both v and g^{-1} bracket sigma^2).
        // Geometric mean recovers sigma^2 with zero error!
        let draws2: Vec<Vec<f64>> = base_z.iter().map(|&z| vec![z * sigma * 0.1]).collect();
        let grads2: Vec<Vec<f64>> = base_z.iter().map(|&z| vec![-z / sigma * 0.1]).collect();
        let d2_refs: Vec<&[f64]> = draws2.iter().map(Vec::as_slice).collect();
        let g2_refs: Vec<&[f64]> = grads2.iter().map(Vec::as_slice).collect();
        let gm2 = geometric_mean_diag_inv_mass(&d2_refs, &g2_refs, None)[0];
        assert!((gm2 / true_var).ln().abs() < 1e-12);
    }

    #[test]
    fn low_rank_diag_metric_recovers_correlated_ridge_and_invariants() {
        // 8D correlated Gaussian with a strong rank-1 ridge along (1,1,0,...,0)/sqrt(2).
        let d = 8;
        let n = 1500;
        let mut rng = crate::sampling::stream(
            0xCAFE_0002,
            numenomics_core::rng::PhaseDomain::Pilot,
            0,
            crate::sampling::StreamTag::Proposal,
            0,
        );
        let u0 = [
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        // Covariance = I + (100 - 1) u0 u0^T => ridge std = 10, orthogonal std = 1.
        let lam_true = 100.0_f64;
        let mut draws = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        for _ in 0..n {
            let mut z = vec![0.0; d];
            rng.fill_normal_f64(&mut z);
            let dot: f64 = z.iter().zip(&u0).map(|(a, b)| a * b).sum();
            let x: Vec<f64> = (0..d)
                .map(|j| z[j] + (lam_true.sqrt() - 1.0) * dot * u0[j])
                .collect();
            // Sigma^{-1} x = (I + (1/100 - 1) u0 u0^T) x
            let xdot: f64 = x.iter().zip(&u0).map(|(a, b)| a * b).sum();
            let g: Vec<f64> = (0..d)
                .map(|j| -(x[j] + (lam_true.recip() - 1.0) * xdot * u0[j]))
                .collect();
            draws.push(x);
            grads.push(g);
        }
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();
        let m = LowRankDiagMetric::from_draws_and_grads(&d_refs, &g_refs, None, 2);
        assert!(m.rank() >= 1);

        // Verify M^{-1} M = I via velocity_into & mass_norm2.
        let p = vec![1.2, -0.7, 0.3, 0.5, -0.2, 0.9, -1.1, 0.4];
        let mut v = vec![0.0; d];
        m.velocity_into(&p, &mut v);
        let ke = m.kinetic(&p);
        let pv_half: f64 = 0.5 * p.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>();
        assert!((ke - pv_half).abs() < 1e-12);

        // M^{-1} p = v => v^T M v = p^T v = 2 * kinetic(p).
        let norm2 = m.mass_norm2(&v);
        assert!((norm2 - 2.0 * ke).abs() < 1e-10);

        // Whitening round-trip: M^{1/2} M^{-1/2} z == z.
        let w = m.mul_sqrt_inv_mass(&p);
        let rt = m.solve_sqrt_inv_mass(&w);
        for (a, b) in p.iter().zip(&rt) {
            assert!((a - b).abs() < 1e-11);
        }
    }

    #[test]
    fn safe_geom_mean_ratio_avoids_extreme_overflow_and_sanitizes() {
        // v = 1e200, g = 1e-200: naive (v / g).sqrt() overflows to +inf; log-space gives 1e200.
        let r = safe_geom_mean_ratio(1e200, 1e-200);
        assert!(r.is_finite() && r > 0.0, "got {r}");
        assert!(((r.ln() - 1e200_f64.ln()).abs()) < 1e-10, "got {r}");

        // Underflow-safe reciprocal when v = 0 and g = 1e-320 (g.recip() overflows to +inf).
        let r_sub = safe_geom_mean_ratio(0.0, 1e-320);
        assert_eq!(r_sub, 1.0);

        // End-to-end geometric_mean_diag_inv_mass with extreme scale separation (1e100 vs 1e-100).
        let d0 = vec![-1e100, 0.0];
        let d1 = vec![1e100, 0.0];
        let g0 = vec![-1e-100, -1e-160];
        let g1 = vec![1e-100, 1e-160];
        let inv_m = geometric_mean_diag_inv_mass(&[&d0, &d1], &[&g0, &g1], None);
        assert!(inv_m[0].is_finite() && inv_m[0] > 0.0, "got {}", inv_m[0]);
        assert!(
            (inv_m[0].ln() - 1e200_f64.ln()).abs() < 1e-10,
            "expected ~1e200, got {}",
            inv_m[0]
        );
        // g_var[1] = 2e-320 -> recip overflows -> sanitized to 1.0.
        assert!(inv_m[1].is_finite() && inv_m[1] > 0.0, "got {}", inv_m[1]);
    }

    #[test]
    fn from_parts_rejects_scaled_parallel_directions_via_two_pass_mgs() {
        let m = LowRankDiagMetric::from_parts(
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0], vec![1e10, 1e10]],
            &[4.0, 9.0],
        );
        assert_eq!(
            m.rank(),
            1,
            "parallel scaled direction [1e10, 1e10] must be rejected"
        );
        assert_eq!(m.eigvals(), &[4.0]);

        // Also verify huge-magnitude inputs don't overflow during normalization.
        let m_big = LowRankDiagMetric::from_parts(
            vec![1.0, 1.0],
            vec![vec![1e200, 1e200], vec![1e200, -1e200]],
            &[2.0, 5.0],
        );
        assert_eq!(m_big.rank(), 2);
        let dot: f64 = m_big.basis()[0]
            .iter()
            .zip(&m_big.basis()[1])
            .map(|(a, b)| a * b)
            .sum();
        assert!(dot.abs() < 1e-14, "basis not orthogonal: dot={dot}");
    }
}

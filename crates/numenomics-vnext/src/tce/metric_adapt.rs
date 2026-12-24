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

use numenomics_core::rng::Substream;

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

    /// Fit a low-rank + diagonal Fisher-draw geometric-mean metric from draws and gradients
    /// using matrix-free deflated power iteration (`O(max_rank * n * d)`).
    ///
    /// `max_rank` bounds the number of low-rank directions (e.g. `0` yields pure diagonal
    /// Nutpie adaptation; `r > 0` captures the top `r` correlated ridge/funnel directions).
    pub fn from_draws_and_grads(
        draws: &[&[f64]],
        grads: &[&[f64]],
        weights: Option<&[f64]>,
        max_rank: usize,
    ) -> Self {
        let diag = geometric_mean_diag_inv_mass(draws, grads, weights);
        let d = diag.len();
        let n = draws.len();
        if max_rank == 0 || d < 2 || n < 2 || grads.len() != n {
            return Self::diagonal(diag);
        }

        let (mean_x, _) = weighted_mean_and_var(draws, weights);
        let (mean_g, _) = weighted_mean_and_var(grads, weights);

        // Normalized sample weights with reliability denominator.
        let mut w_norm = vec![0.0; n];
        let denom = match weights {
            None => {
                let inv_n = 1.0 / n as f64;
                w_norm.fill(inv_n);
                (n - 1) as f64 / n as f64
            }
            Some(wr) => {
                let s: f64 = wr
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .sum();
                if !(s > 0.0) {
                    return Self::diagonal(diag);
                }
                let mut w_sq = 0.0;
                for (i, &w) in wr.iter().enumerate() {
                    if w.is_finite() && w > 0.0 {
                        let wi = w / s;
                        w_norm[i] = wi;
                        w_sq += wi * wi;
                    }
                }
                if 1.0 - w_sq > f64::EPSILON {
                    1.0 - w_sq
                } else {
                    1.0
                }
            }
        };

        let sqrt_d: Vec<f64> = diag.iter().map(|&v| v.sqrt()).collect();
        let inv_sqrt_d: Vec<f64> = sqrt_d.iter().map(|&s| s.recip()).collect();

        // Whitened centered draws: x_w = D^{-1/2} (x - mean_x)
        // Whitened centered grads: g_w = D^{1/2} (g - mean_g)
        let x_w: Vec<Vec<f64>> = draws
            .iter()
            .map(|s| (0..d).map(|j| (s[j] - mean_x[j]) * inv_sqrt_d[j]).collect())
            .collect();
        let g_w: Vec<Vec<f64>> = grads
            .iter()
            .map(|s| (0..d).map(|j| (s[j] - mean_g[j]) * sqrt_d[j]).collect())
            .collect();

        let matvec_cov = |samples: &[Vec<f64>], v: &[f64], out: &mut [f64]| {
            out.fill(0.0);
            for (s, &wi) in samples.iter().zip(&w_norm) {
                if wi == 0.0 {
                    continue;
                }
                let dot: f64 = s.iter().zip(v).map(|(a, b)| a * b).sum();
                let scale = (wi / denom) * dot;
                for (oi, &si) in out.iter_mut().zip(s) {
                    *oi += scale * si;
                }
            }
        };

        let rank_cap = max_rank.min(d).min(n - 1);
        let n_iter = d.clamp(16, 64);
        let tol = f64::EPSILON.sqrt();

        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rank_cap);
        let mut eigvals: Vec<f64> = Vec::with_capacity(rank_cap);
        let mut tmp = vec![0.0; d];

        for m in 0..rank_cap {
            // Deterministic initial vector orthogonalized against prior basis directions.
            let mut v = vec![0.0; d];
            for j in 0..d {
                v[j] = if (j + m) % 2 == 0 { 1.0 } else { -1.0 } / (d as f64).sqrt();
            }
            for prev in &basis {
                let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev) {
                    *vi -= dot * pi;
                }
            }
            let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if v_norm > tol {
                for vi in &mut v {
                    *vi /= v_norm;
                }
            } else {
                // Fallback to coordinate vector not yet spanned.
                v.fill(0.0);
                v[m % d] = 1.0;
                for prev in &basis {
                    let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for (vi, &pi) in v.iter_mut().zip(prev) {
                        *vi -= dot * pi;
                    }
                }
                let n2 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if !(n2 > tol) {
                    break;
                }
                for vi in &mut v {
                    *vi /= n2;
                }
            }

            let mut prev_rayleigh = f64::NAN;
            for _ in 0..n_iter {
                matvec_cov(&x_w, &v, &mut tmp);
                for prev in &basis {
                    let dot: f64 = tmp.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for (ti, &pi) in tmp.iter_mut().zip(prev) {
                        *ti -= dot * pi;
                    }
                }
                let norm = tmp.iter().map(|x| x * x).sum::<f64>().sqrt();
                if !(norm > tol) {
                    break;
                }
                let rayleigh: f64 = tmp.iter().zip(&v).map(|(a, b)| a * b).sum();
                for (vi, &ti) in v.iter_mut().zip(&tmp) {
                    *vi = ti / norm;
                }
                if prev_rayleigh.is_finite()
                    && (rayleigh - prev_rayleigh).abs() <= tol * rayleigh.abs().max(1.0)
                {
                    break;
                }
                prev_rayleigh = rayleigh;
            }

            // Re-orthogonalize against previous basis vectors for numerical exactness.
            for prev in &basis {
                let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev) {
                    *vi -= dot * pi;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !(norm > tol) {
                break;
            }
            for vi in &mut v {
                *vi /= norm;
            }

            // Directional draw variance v_m = u^T Sigma_w u and score variance g_m = u^T G_w u.
            matvec_cov(&x_w, &v, &mut tmp);
            let vm: f64 = v.iter().zip(&tmp).map(|(a, b)| a * b).sum();
            matvec_cov(&g_w, &v, &mut tmp);
            let gm: f64 = v.iter().zip(&tmp).map(|(a, b)| a * b).sum();

            let lam = safe_geom_mean_ratio(vm, gm);
            if lam.is_finite() && lam > 0.0 && (lam - 1.0).abs() > tol {
                basis.push(v);
                eigvals.push(lam);
            }
        }

        Self::from_parts(diag, basis, &eigvals)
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

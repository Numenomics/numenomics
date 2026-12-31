//! Exact uncollapsed-GP marginal collapse and certified conditional back-sampling
//! (`UncollapsedGpCollapse.lean`).
//!
//! For an uncollapsed Gaussian process latent block:
//! - Prior: `z_gp ~ N(0, I_N)`
//! - Latent GP: `f = alpha(u) * (cholesky_decompose(R(u)) * z_gp)`
//! - Likelihood: `y | z_gp, u ~ N(mu(u) + f, sigma(u)^2 I_N)` with `r_0(u) = y - mu(u)`
//!
//! this module:
//! 1. Evaluates the exact marginal log-density `log p_marg(u)` and exact reverse-mode
//!    gradient `∇_u log p_marg(u)` using ONE `N x N` Cholesky factorization of
//!    `C(u) = alpha(u)^2 R(u) + sigma(u)^2 I_N` (no `cholesky_decompose(R)` during sampling).
//! 2. Certifies the marginalization + conditional lift against the full uncollapsed `inner`
//!    target via 4 joint-identity probes (`(u_1, m_z(u_1))`, `(u_1, z_1)`, `(u_2, m_z(u_2))`,
//!    `(u_2, z_2)`), checking constant offset `Δ(u, z)`, exact `∇_z = -P(u)(z - m_z(u))`,
//!    and exact mode-point `∇_u = ∇_u log p_marg + 0.5 ∇_u log det P(u)` to `< 1e-9`.
//! 3. Back-samples `z_gp | y, u ~ N(m_z(u), P(u)^{-1})` via the unconditionally SPD
//!    precision `P = I + sigma^{-2} A^T A` (`P ⪰ I`), solving
//!    `z_gp = L_P^{-T} (L_P^{-1} (sigma^{-2} A^T r_0) + eps)` for `eps ~ N(0, I_N)`.

use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::Substream;
use numenomics_core::simd;
use numenomics_core::vmath;
use numenomics_ir::linalg::cholesky_f64;
use numenomics_ir::model_graph::UncollapsedGpSpec;
use numenomics_ir::{CompiledDensity, DensityScratch, TapeScratch};

use crate::linalg;
use crate::target::Target;
use numenomics_core::special::HALF_LN_2PI;

/// Minimum matrix dimension for dispatching Cholesky / inverse / SYRK to `faer` (`Par::Seq`).
/// Below this threshold (and on `wasm32`), direct SIMD/scalar kernels avoid `faer` setup overhead.
#[cfg(not(target_arch = "wasm32"))]
const FAER_GP_MIN_DIM: usize = 32;

/// Number of `inner.log_density_grad` probe calls spent by [`GpCollapsedTarget::certify_against_inner`].
pub const GP_CERTIFY_PROBE_EVALS: u64 = 4;

/// Strict relative tolerance for runtime joint-identity & gradient certification probes.
const CERT_REL_TOL: f64 = 1e-9;

/// Thread-local zero-allocation scratch buffers for [`GpCollapsedTarget`].
struct GpScratch {
    tape: TapeScratch,
    density: DensityScratch,
    r0: Vec<f64>,
    exp_args: Vec<f64>,
    exp_vals: Vec<f64>,
    exp_mat: Vec<f64>,
    c_chol: Vec<f64>,
    c_inv: Vec<f64>,
    li_buf: Vec<f64>,
    beta: Vec<f64>,
    grad_u: Vec<f64>,
    grad_prior: Vec<f64>,
}

impl GpScratch {
    fn new() -> Self {
        Self {
            tape: TapeScratch::default(),
            density: DensityScratch::default(),
            r0: Vec::new(),
            exp_args: Vec::new(),
            exp_vals: Vec::new(),
            exp_mat: Vec::new(),
            c_chol: Vec::new(),
            c_inv: Vec::new(),
            li_buf: Vec::new(),
            beta: Vec::new(),
            grad_u: Vec::new(),
            grad_prior: Vec::new(),
        }
    }

    #[inline]
    fn ensure_dims(&mut self, n: usize, c: usize, n_uniq: usize) {
        if self.r0.len() < n {
            self.r0.resize(n, 0.0);
            self.beta.resize(n, 0.0);
        }
        if self.exp_args.len() < n_uniq {
            self.exp_args.resize(n_uniq, 0.0);
            self.exp_vals.resize(n_uniq, 0.0);
        }
        let nn = n * n;
        if self.exp_mat.len() < nn {
            self.exp_mat.resize(nn, 0.0);
            self.c_chol.resize(nn, 0.0);
            self.c_inv.resize(nn, 0.0);
            self.li_buf.resize(nn, 0.0);
        }
        if self.grad_u.len() < c {
            self.grad_u.resize(c, 0.0);
            self.grad_prior.resize(c, 0.0);
        }
    }
}

thread_local! {
    static GP_TLS: RefCell<GpScratch> = RefCell::new(GpScratch::new());
}

/// Full symmetric inverse `C^{-1} = L^{-T} L^{-1}` (row-major `n x n`, both triangles) from
/// lower Cholesky factor `L`, using `faer` with `Par::Seq` for `n >= 32` on native targets.
/// `li_buf` is caller-owned scratch of length at least `n * n` (zero heap allocations).
fn chol_inverse_sym(l: &[f64], n: usize, li_buf: &mut [f64], out: &mut [f64]) {
    #[cfg(not(target_arch = "wasm32"))]
    if n >= FAER_GP_MIN_DIM {
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::cholesky::llt::inverse::{inverse, inverse_scratch};
        use faer::{MatMut, MatRef, Par};
        let req = inverse_scratch::<f64>(n, Par::Seq);
        let mut mem = MemBuffer::new(req);
        inverse(
            MatMut::from_row_major_slice_mut(&mut out[..n * n], n, n),
            MatRef::from_row_major_slice(&l[..n * n], n, n),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        for i in 0..n {
            for j in 0..i {
                out[j * n + i] = out[i * n + j];
            }
        }
        return;
    }
    // Lower-triangular inverse columns stored as rows: `li[j * n + i] = (L^{-1})_{ij}` for `i >= j`.
    let li = &mut li_buf[..n * n];
    for j in 0..n {
        li[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let s = simd::dot(&l[i * n + j..i * n + i], &li[j * n + j..j * n + i]);
            li[j * n + i] = -s / l[i * n + i];
        }
    }
    for i in 0..n {
        for j in 0..=i {
            let s = simd::dot(&li[i * n + i..i * n + n], &li[j * n + i..j * n + n]);
            out[i * n + j] = s;
            out[j * n + i] = s;
        }
    }
}

/// Form `P = I + inv_sigma2 * A^T A` (row-major `n x n` symmetric SPD, `P ⪰ I`) into `p`
/// where `a_lower` is row-major lower-triangular `n x n`. Uses `faer` GEMM (`Par::Seq`) for
/// `n >= 32` on native targets and a lower-triangular scalar loop otherwise.
fn form_cond_precision_into(a_lower: &[f64], n: usize, inv_sigma2: f64, p: &mut [f64]) {
    #[cfg(not(target_arch = "wasm32"))]
    if n >= FAER_GP_MIN_DIM {
        use faer::{Accum, MatMut, MatRef, Par};
        let a_ref = MatRef::from_row_major_slice(&a_lower[..n * n], n, n);
        let p_mut = MatMut::from_row_major_slice_mut(&mut p[..n * n], n, n);
        faer::linalg::matmul::matmul(
            p_mut,
            Accum::Replace,
            a_ref.transpose(),
            a_ref,
            inv_sigma2,
            Par::Seq,
        );
        for i in 0..n {
            p[i * n + i] += 1.0;
            for j in 0..i {
                let sym = 0.5 * (p[i * n + j] + p[j * n + i]);
                p[i * n + j] = sym;
                p[j * n + i] = sym;
            }
        }
        return;
    }
    for i in 0..n {
        for j in 0..=i {
            // `A` is lower triangular: `A[k, i] != 0` requires `k >= i >= j`.
            let mut s = 0.0_f64;
            for k in i..n {
                s += a_lower[k * n + i] * a_lower[k * n + j];
            }
            let val = inv_sigma2 * s + if i == j { 1.0 } else { 0.0 };
            p[i * n + j] = val;
            p[j * n + i] = val;
        }
    }
}

fn form_cond_precision(a_lower: &[f64], n: usize, inv_sigma2: f64) -> Vec<f64> {
    let mut p = vec![0.0_f64; n * n];
    form_cond_precision_into(a_lower, n, inv_sigma2, &mut p);
    p
}

/// Conditional Gaussian state `(P, L_P, m_z, half_log_det_p)` of `z_gp | y, u`.
struct CondGaussianState {
    p_mat: Vec<f64>,
    l_p: Vec<f64>,
    m_z: Vec<f64>,
    half_log_det_p: f64,
}

/// Marginalized [`Target`] integrating out an uncollapsed GP latent vector `z_gp ~ N(0, I_N)`
/// analytically and lifting draws back via `P = I + sigma^{-2} A^T A` Cholesky back-sampling.
pub struct GpCollapsedTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    spec: UncollapsedGpSpec,
    core_prior: CompiledDensity,
    total_dim: usize,
    /// Bitwise-deduplicated off-diagonal squared distances for batched SIMD `vmath::exp`.
    unique_sq: Vec<f64>,
    /// Packed lower-triangle `(i > j)` index into `unique_sq`.
    pair_unique_idx: Vec<usize>,
    /// Certified additive offset `log p_inner(u, z) - (log p_marg(u) + log N(z | m_z, P^{-1}))`.
    offset: f64,
    recovery_failures: AtomicU64,
}

impl<T: Target + ?Sized> core::fmt::Debug for GpCollapsedTarget<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpCollapsedTarget")
            .field("core_dim", &self.spec.core_coords.len())
            .field("n_obs", &self.spec.n_obs)
            .field("includes_normal_norm", &self.spec.includes_normal_norm)
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> GpCollapsedTarget<'a, T> {
    /// Construct a [`GpCollapsedTarget`] from a recognized [`UncollapsedGpSpec`], validating
    /// dimensions, partition integrity, and core-prior compilation.
    #[must_use]
    pub fn from_model_spec(
        inner: &'a T,
        total_dim: usize,
        spec: &UncollapsedGpSpec,
    ) -> Option<Self> {
        let n = spec.n_obs;
        let c = spec.core_coords.len();
        if !(4..=512).contains(&n)
            || c == 0
            || spec.elim_coords.len() != n
            || n.checked_add(c)? != total_dim
            || spec.sq_dist.len() != n.checked_mul(n)?
            || spec.diag_jitter.len() != n
            || spec.residual_offset_exprs.len() != n
            || spec.sq_dist.iter().any(|x| !x.is_finite() || *x < 0.0)
            || spec.diag_jitter.iter().any(|x| !x.is_finite() || *x < 0.0)
        {
            return None;
        }
        let mut seen = vec![false; total_dim];
        for &idx in spec.elim_coords.iter().chain(spec.core_coords.iter()) {
            if idx >= total_dim || seen[idx] {
                return None;
            }
            seen[idx] = true;
        }
        if seen.iter().any(|&s| !s) {
            return None;
        }
        let core_prior = CompiledDensity::compile(&spec.core_prior_graph).ok()?;
        if core_prior.dim() != c {
            return None;
        }
        // Deduplicate exact bitwise-equal off-diagonal squared distances so batched SIMD
        // `vmath::exp` evaluates each unique distance once (e.g. 23 instead of 276 on a 1D grid).
        let mut unique_sq: Vec<f64> = Vec::new();
        let mut bit_to_idx: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::new();
        let mut pair_unique_idx = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in 0..i {
                let d = spec.sq_dist[i * n + j];
                let idx = *bit_to_idx.entry(d.to_bits()).or_insert_with(|| {
                    let id = unique_sq.len();
                    unique_sq.push(d);
                    id
                });
                pair_unique_idx.push(idx);
            }
        }
        Some(Self {
            inner,
            spec: spec.clone(),
            core_prior,
            total_dim,
            unique_sq,
            pair_unique_idx,
            offset: 0.0,
            recovery_failures: AtomicU64::new(0),
        })
    }

    /// Access the underlying [`UncollapsedGpSpec`].
    #[must_use]
    pub const fn spec(&self) -> &UncollapsedGpSpec {
        &self.spec
    }

    /// Number of numerical failures recorded during evaluation.
    #[must_use]
    pub fn recovery_failures(&self) -> u64 {
        self.recovery_failures.load(Ordering::Relaxed)
    }

    /// Assemble full coordinate vector `x` placing `u_core` at `core_coords` and `z_gp` at `elim_coords`.
    fn assemble(&self, u_core: &[f64], z_gp: &[f64], out: &mut [f64]) {
        for (&idx, &val) in self.spec.core_coords.iter().zip(u_core.iter()) {
            out[idx] = val;
        }
        for (&idx, &val) in self.spec.elim_coords.iter().zip(z_gp.iter()) {
            out[idx] = val;
        }
    }

    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut GpScratch) -> R) -> R {
        let n = self.spec.n_obs;
        let c = self.spec.core_coords.len();
        let n_uniq = self.unique_sq.len();
        GP_TLS.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.ensure_dims(n, c, n_uniq);
                f(&mut sc)
            } else {
                let mut sc = GpScratch::new();
                sc.ensure_dims(n, c, n_uniq);
                f(&mut sc)
            }
        })
    }

    /// Evaluate scalar kernel / noise / residual parameters at `u_core`.
    #[inline]
    fn eval_params(
        &self,
        u: &[f64],
        r0_out: &mut [f64],
        tape: &mut TapeScratch,
    ) -> Option<(f64, f64, f64, f64)> {
        let r_scale = self.spec.r_scale_expr.eval_val(u, tape);
        let r_rate = self.spec.r_rate_expr.eval_val(u, tape);
        let alpha = self.spec.alpha_expr.eval_val(u, tape);
        let sigma2 = self.spec.sigma2_expr.eval_val(u, tape);
        if !r_scale.is_finite()
            || !(r_scale > 0.0)
            || !r_rate.is_finite()
            || !alpha.is_finite()
            || !sigma2.is_finite()
            || !(sigma2 > 0.0)
        {
            return None;
        }
        for (i, expr) in self.spec.residual_offset_exprs.iter().enumerate() {
            let v = expr.eval_val(u, tape);
            if !v.is_finite() {
                return None;
            }
            r0_out[i] = v;
        }
        Some((r_scale, r_rate, alpha, sigma2))
    }

    /// Core marginal evaluation returning `(lp_marg, opt_grad_half_log_det_p)` and writing
    /// `grad_u = ∇_u log p_marg(u)` when `want_grad == true`.
    #[allow(clippy::cast_precision_loss)]
    fn eval_marginal_impl(
        &self,
        u: &[f64],
        grad_out: Option<&mut [f64]>,
        grad_half_log_det_p_out: Option<&mut [f64]>,
    ) -> f64 {
        let n = self.spec.n_obs;
        let c = self.spec.core_coords.len();
        if u.len() != c || !simd::all_finite(u) {
            if let Some(g) = grad_out {
                g.fill(0.0);
            }
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let want_grad = grad_out.is_some();
            let lp_prior = if want_grad {
                self.core_prior
                    .log_density_grad(u, &mut sc.grad_prior[..c], &mut sc.density)
            } else {
                self.core_prior.log_density(u, &mut sc.density)
            };
            if !lp_prior.is_finite() {
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }
            let Some((r_scale, r_rate, alpha, sigma2)) =
                self.eval_params(u, &mut sc.r0[..n], &mut sc.tape)
            else {
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            };
            let alpha2 = alpha * alpha;
            let k_scale = alpha2 * r_scale;
            let sq = &self.spec.sq_dist;
            let jit = &self.spec.diag_jitter;
            let n_uniq = self.unique_sq.len();
            for (dst, &d) in sc.exp_args[..n_uniq].iter_mut().zip(&self.unique_sq) {
                *dst = r_rate * d;
            }
            vmath::exp(&sc.exp_args[..n_uniq], &mut sc.exp_vals[..n_uniq]);
            let mut pair = 0_usize;
            for i in 0..n {
                sc.exp_mat[i * n + i] = 1.0;
                let c_ii = alpha2 * (r_scale + jit[i]) + sigma2;
                if !c_ii.is_finite() || !(c_ii > 0.0) {
                    if let Some(g) = grad_out {
                        g.fill(0.0);
                    }
                    return f64::NEG_INFINITY;
                }
                sc.c_chol[i * n + i] = c_ii;
                for j in 0..i {
                    let e_ij = sc.exp_vals[self.pair_unique_idx[pair]];
                    pair += 1;
                    let k_ij = k_scale * e_ij;
                    if !k_ij.is_finite() {
                        if let Some(g) = grad_out {
                            g.fill(0.0);
                        }
                        return f64::NEG_INFINITY;
                    }
                    sc.exp_mat[i * n + j] = e_ij;
                    sc.c_chol[i * n + j] = k_ij;
                    sc.c_chol[j * n + i] = k_ij;
                }
            }
            if cholesky_f64(&mut sc.c_chol[..n * n], n).is_err() {
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }
            sc.beta[..n].copy_from_slice(&sc.r0[..n]);
            linalg::solve_lower(&sc.c_chol[..n * n], n, &mut sc.beta[..n]);
            let quad = simd::dot(&sc.beta[..n], &sc.beta[..n]);
            let mut half_log_det_c = 0.0_f64;
            for i in 0..n {
                half_log_det_c += sc.c_chol[i * n + i].ln();
            }
            let nf = n as f64;
            let lp = if self.spec.includes_normal_norm {
                lp_prior - nf * HALF_LN_2PI - half_log_det_c - 0.5 * quad + self.offset
            } else {
                lp_prior + 0.5 * nf * sigma2.ln() - half_log_det_c - 0.5 * quad + self.offset
            };
            if !lp.is_finite() {
                if let Some(g) = grad_out {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }
            if let Some(g_out) = grad_out {
                // `beta = C^{-1} r_0`.
                linalg::solve_upper_t(&sc.c_chol[..n * n], n, &mut sc.beta[..n]);
                chol_inverse_sym(
                    &sc.c_chol[..n * n],
                    n,
                    &mut sc.li_buf[..n * n],
                    &mut sc.c_inv[..n * n],
                );

                let mut sum_w_diag = 0.0_f64;
                let mut sum_w_r = 0.0_f64;
                let mut sum_w_e = 0.0_f64;
                let mut sum_w_ed = 0.0_f64;

                let mut sum_ci_diag = 0.0_f64;
                let mut sum_ci_r = 0.0_f64;
                let mut sum_ci_e = 0.0_f64;
                let mut sum_ci_ed = 0.0_f64;
                let want_det_p_grad = grad_half_log_det_p_out.is_some();

                for i in 0..n {
                    let bi = sc.beta[i];
                    let ci_ii = sc.c_inv[i * n + i];
                    let w_ii = 0.5 * (bi * bi - ci_ii);
                    sum_w_diag += w_ii;
                    sum_w_r += w_ii * (r_scale + jit[i]);
                    sum_w_e += w_ii;
                    if want_det_p_grad {
                        let h_ii = 0.5 * ci_ii;
                        sum_ci_diag += h_ii;
                        sum_ci_r += h_ii * (r_scale + jit[i]);
                        sum_ci_e += h_ii;
                    }
                    for j in 0..i {
                        let ci_ij = sc.c_inv[i * n + j];
                        let w_ij = bi * sc.beta[j] - ci_ij;
                        let e_ij = sc.exp_mat[i * n + j];
                        sum_w_r += w_ij * (r_scale * e_ij);
                        sum_w_e += w_ij * e_ij;
                        sum_w_ed += w_ij * e_ij * sq[i * n + j];
                        if want_det_p_grad {
                            sum_ci_r += ci_ij * (r_scale * e_ij);
                            sum_ci_e += ci_ij * e_ij;
                            sum_ci_ed += ci_ij * e_ij * sq[i * n + j];
                        }
                    }
                }

                let grad_u = &mut sc.grad_u[..c];
                grad_u.copy_from_slice(&sc.grad_prior[..c]);
                let d_sigma2 = if self.spec.includes_normal_norm {
                    sum_w_diag
                } else {
                    sum_w_diag + 0.5 * nf / sigma2
                };
                let d_alpha = 2.0 * alpha * sum_w_r;
                let d_r_scale = alpha2 * sum_w_e;
                let d_r_rate = alpha2 * r_scale * sum_w_ed;

                let _ = self.spec.sigma2_expr.eval_val_and_accum_grad(
                    u,
                    d_sigma2,
                    grad_u,
                    &mut sc.tape,
                );
                let _ =
                    self.spec
                        .alpha_expr
                        .eval_val_and_accum_grad(u, d_alpha, grad_u, &mut sc.tape);
                let _ = self.spec.r_scale_expr.eval_val_and_accum_grad(
                    u,
                    d_r_scale,
                    grad_u,
                    &mut sc.tape,
                );
                let _ = self.spec.r_rate_expr.eval_val_and_accum_grad(
                    u,
                    d_r_rate,
                    grad_u,
                    &mut sc.tape,
                );
                for (i, expr) in self.spec.residual_offset_exprs.iter().enumerate() {
                    let _ = expr.eval_val_and_accum_grad(u, -sc.beta[i], grad_u, &mut sc.tape);
                }
                if !simd::all_finite(grad_u) {
                    g_out.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                g_out.copy_from_slice(grad_u);

                if let Some(g_det_p) = grad_half_log_det_p_out {
                    g_det_p.fill(0.0);
                    let _ = self.spec.sigma2_expr.eval_val_and_accum_grad(
                        u,
                        sum_ci_diag - 0.5 * nf / sigma2,
                        g_det_p,
                        &mut sc.tape,
                    );
                    let _ = self.spec.alpha_expr.eval_val_and_accum_grad(
                        u,
                        2.0 * alpha * sum_ci_r,
                        g_det_p,
                        &mut sc.tape,
                    );
                    let _ = self.spec.r_scale_expr.eval_val_and_accum_grad(
                        u,
                        alpha2 * sum_ci_e,
                        g_det_p,
                        &mut sc.tape,
                    );
                    let _ = self.spec.r_rate_expr.eval_val_and_accum_grad(
                        u,
                        alpha2 * r_scale * sum_ci_ed,
                        g_det_p,
                        &mut sc.tape,
                    );
                }
            }
            lp
        })
    }

    /// Factor `R(u) = L_R L_R^T`, form `A = alpha * L_R` and `P = I + sigma^{-2} A^T A` (`P ⪰ I`),
    /// factor `P = L_P L_P^T`, and compute `m_z = L_P^{-T} L_P^{-1} (sigma^{-2} A^T r_0)`.
    fn compute_cond_state(&self, u_core: &[f64]) -> Option<CondGaussianState> {
        let n = self.spec.n_obs;
        let c = self.spec.core_coords.len();
        if u_core.len() != c || !simd::all_finite(u_core) {
            return None;
        }
        let mut tape = TapeScratch::default();
        let mut r0 = vec![0.0_f64; n];
        let (r_scale, r_rate, alpha, sigma2) = self.eval_params(u_core, &mut r0, &mut tape)?;
        let inv_sigma2 = 1.0 / sigma2;
        if !inv_sigma2.is_finite() {
            return None;
        }
        // Build `R(u)` using batched SIMD `vmath::exp` over unique distances and factor `L_R = chol(R)`.
        let jit = &self.spec.diag_jitter;
        let n_uniq = self.unique_sq.len();
        let mut exp_args = vec![0.0_f64; n_uniq];
        let mut exp_vals = vec![0.0_f64; n_uniq];
        for (dst, &d) in exp_args.iter_mut().zip(&self.unique_sq) {
            *dst = r_rate * d;
        }
        vmath::exp(&exp_args, &mut exp_vals);
        let mut l_r = vec![0.0_f64; n * n];
        let mut pair = 0_usize;
        for i in 0..n {
            l_r[i * n + i] = r_scale + jit[i];
            for j in 0..i {
                let v = r_scale * exp_vals[self.pair_unique_idx[pair]];
                pair += 1;
                l_r[i * n + j] = v;
                l_r[j * n + i] = v;
            }
        }
        if cholesky_f64(&mut l_r, n).is_err() {
            return None;
        }
        // Form lower-triangular `A = alpha * L_R`.
        let mut a_lower = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                a_lower[i * n + j] = alpha * l_r[i * n + j];
            }
        }
        // Form `P = I + sigma^{-2} A^T A` (`P ⪰ I`, unconditionally SPD).
        let p_mat = form_cond_precision(&a_lower, n, inv_sigma2);
        let mut l_p = p_mat.clone();
        if cholesky_f64(&mut l_p, n).is_err() {
            return None;
        }
        let mut half_log_det_p = 0.0_f64;
        for i in 0..n {
            half_log_det_p += l_p[i * n + i].ln();
        }
        // `b = sigma^{-2} A^T r_0` (`A` is lower triangular).
        let mut m_z = vec![0.0_f64; n];
        for j in 0..n {
            let mut s = 0.0_f64;
            for i in j..n {
                s += a_lower[i * n + j] * r0[i];
            }
            m_z[j] = inv_sigma2 * s;
        }
        linalg::solve_lower(&l_p, n, &mut m_z);
        linalg::solve_upper_t(&l_p, n, &mut m_z);
        if !half_log_det_p.is_finite() || !simd::all_finite(&m_z) {
            return None;
        }
        Some(CondGaussianState {
            p_mat,
            l_p,
            m_z,
            half_log_det_p,
        })
    }

    /// Runtime 4-probe joint-identity & gradient certifier against `self.inner`:
    ///
    /// Probes two distinct core states `u_1, u_2` at both their conditional mode `m_z(u_k)`
    /// and a spread off-mode vector `z_k`:
    /// 1. `Δ(u, z) = log p_inner(u, z) - [log p_marg(u) + log N(z | m_z(u), P(u)^{-1})]` is
    ///    constant across all 4 probes to `< 1e-9` relative tolerance.
    /// 2. `∇_z log p_inner(u, z) = -P(u) (z - m_z(u))` at every probe (`< 1e-9`).
    /// 3. `∇_u log p_inner(u_k, m_z(u_k)) = ∇_u log p_marg(u_k) + 0.5 ∇_u log det P(u_k)`
    ///    at both mode probes (`< 1e-9`).
    ///
    /// On success, calibrates `self.offset` to the exact certified constant and returns
    /// `(true, 4)`. Any mismatch rejects cleanly and returns `(false, evals_used)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn certify_against_inner(&mut self) -> (bool, u64) {
        self.offset = 0.0;
        let c = self.spec.core_coords.len();
        let n = self.spec.n_obs;
        let d = self.total_dim;

        let u_probes = [
            (0..c)
                .map(|j| 0.13 * (((j % 5) as f64) - 2.0) + 0.05)
                .collect::<Vec<_>>(),
            (0..c)
                .map(|j| -0.14 * (((j % 7) as f64) - 3.0) - 0.07)
                .collect::<Vec<_>>(),
        ];
        let z_probes = [
            (0..n)
                .map(|i| {
                    0.65 * ((i as f64) * 1.13 + 0.37).sin()
                        + 0.25 * if i % 2 == 0 { 1.0 } else { -1.0 }
                })
                .collect::<Vec<_>>(),
            (0..n)
                .map(|i| {
                    -0.71 * ((i as f64) * 0.89 + 1.11).cos()
                        - 0.19 * if i % 3 == 0 { 1.0 } else { -1.0 }
                })
                .collect::<Vec<_>>(),
        ];

        let mut x = vec![0.0_f64; d];
        let mut g_in = vec![0.0_f64; d];
        let mut grad_marg = vec![0.0_f64; c];
        let mut grad_half_det_p = vec![0.0_f64; c];
        let mut deltas = [0.0_f64; 4];
        let mut max_lp_abs = 1.0_f64;
        let mut evals = 0_u64;

        for k in 0..2 {
            let u = &u_probes[k];
            let lp_marg =
                self.eval_marginal_impl(u, Some(&mut grad_marg), Some(&mut grad_half_det_p));
            if !lp_marg.is_finite()
                || !simd::all_finite(&grad_marg)
                || !simd::all_finite(&grad_half_det_p)
            {
                return (false, evals);
            }
            let Some(cond) = self.compute_cond_state(u) else {
                return (false, evals);
            };
            let nf = n as f64;
            let p_inf = (0..n).fold(0.0_f64, |m, r| {
                let row_sum: f64 = (0..n).map(|j| cond.p_mat[r * n + j].abs()).sum();
                m.max(row_sum)
            });
            let mz_inf = cond.m_z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

            // Probe A: mode `(u_k, m_z(u_k))` certifies `Δ`, `∇_z == 0`, and exact `∇_u`.
            self.assemble(u, &cond.m_z, &mut x);
            let lp_mode = self.inner.log_density_grad(&x, &mut g_in);
            evals += 1;
            if !lp_mode.is_finite() || !simd::all_finite(&g_in) {
                return (false, evals);
            }
            max_lp_abs = max_lp_abs.max(lp_mode.abs());
            let lp_cond_mode = -nf * HALF_LN_2PI + cond.half_log_det_p;
            deltas[2 * k] = lp_mode - (lp_marg + lp_cond_mode);

            let mode_z_scale = 1.0 + p_inf * mz_inf;
            for &idx in &self.spec.elim_coords {
                if g_in[idx].abs() > CERT_REL_TOL * mode_z_scale {
                    return (false, evals);
                }
            }
            for (j, &idx) in self.spec.core_coords.iter().enumerate() {
                let expected = grad_marg[j] + grad_half_det_p[j];
                let scale = 1.0 + g_in[idx].abs().max(expected.abs());
                if (g_in[idx] - expected).abs() > CERT_REL_TOL * scale {
                    return (false, evals);
                }
            }

            // Probe B: off-mode `(u_k, z_k)` certifies `Δ` and `∇_z == -P (z_k - m_z)`.
            let z = &z_probes[k];
            self.assemble(u, z, &mut x);
            let lp_probe = self.inner.log_density_grad(&x, &mut g_in);
            evals += 1;
            if !lp_probe.is_finite() || !simd::all_finite(&g_in) {
                return (false, evals);
            }
            max_lp_abs = max_lp_abs.max(lp_probe.abs());
            let diff: Vec<f64> = (0..n).map(|i| z[i] - cond.m_z[i]).collect();
            let p_diff = linalg::matvec(&cond.p_mat, n, n, &diff);
            let quad = simd::dot(&diff, &p_diff);
            let lp_cond_probe = -nf * HALF_LN_2PI + cond.half_log_det_p - 0.5 * quad;
            deltas[2 * k + 1] = lp_probe - (lp_marg + lp_cond_probe);

            let z_norm = diff.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (i, &idx) in self.spec.elim_coords.iter().enumerate() {
                let expected = -p_diff[i];
                let scale = 1.0 + g_in[idx].abs().max(expected.abs()).max(p_inf * z_norm);
                if (g_in[idx] - expected).abs() > CERT_REL_TOL * scale {
                    return (false, evals);
                }
            }
        }

        let d_min = deltas.iter().copied().fold(f64::INFINITY, f64::min);
        let d_max = deltas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !d_min.is_finite() || !d_max.is_finite() || (d_max - d_min) > CERT_REL_TOL * max_lp_abs {
            return (false, evals);
        }
        self.offset = 0.25 * deltas.iter().sum::<f64>();
        (true, evals)
    }

    /// Exact conditional Gaussian back-sampler drawing `z_gp | y, u_core` via
    /// `z_gp = L_P^{-T} (L_P^{-1} (sigma^{-2} A^T r_0) + eps)` with `P = I + sigma^{-2} A^T A`
    /// (zero internal matrix heap allocations via thread-local scratch).
    #[must_use]
    pub fn lift_draw(&self, u_core: &[f64], rng: &mut Substream) -> Option<Vec<f64>> {
        let n = self.spec.n_obs;
        let c = self.spec.core_coords.len();
        if u_core.len() != c || !simd::all_finite(u_core) {
            return None;
        }
        self.with_scratch(|sc| {
            let (r_scale, r_rate, alpha, sigma2) =
                self.eval_params(u_core, &mut sc.r0[..n], &mut sc.tape)?;
            let inv_sigma2 = 1.0 / sigma2;
            if !inv_sigma2.is_finite() {
                return None;
            }
            let n_uniq = self.unique_sq.len();
            for (dst, &d) in sc.exp_args[..n_uniq].iter_mut().zip(&self.unique_sq) {
                *dst = r_rate * d;
            }
            vmath::exp(&sc.exp_args[..n_uniq], &mut sc.exp_vals[..n_uniq]);
            let jit = &self.spec.diag_jitter;
            let mut pair = 0_usize;
            for i in 0..n {
                sc.c_chol[i * n + i] = r_scale + jit[i];
                for j in 0..i {
                    let v = r_scale * sc.exp_vals[self.pair_unique_idx[pair]];
                    pair += 1;
                    sc.c_chol[i * n + j] = v;
                    sc.c_chol[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut sc.c_chol[..n * n], n).is_err() {
                return None;
            }
            // Scale lower-triangular `L_R` in place to `A = alpha * L_R`.
            for i in 0..n {
                for j in 0..=i {
                    sc.c_chol[i * n + j] *= alpha;
                }
            }
            // `sc.c_inv` holds `P = I + sigma^{-2} A^T A`, factored in place to `L_P`.
            form_cond_precision_into(&sc.c_chol[..n * n], n, inv_sigma2, &mut sc.c_inv[..n * n]);
            if cholesky_f64(&mut sc.c_inv[..n * n], n).is_err() {
                return None;
            }
            // `b = sigma^{-2} A^T r_0`, solve `w = L_P^{-1} b`, add `eps ~ N(0, I)`, solve `L_P^{-T} w`.
            for j in 0..n {
                let mut s = 0.0_f64;
                for i in j..n {
                    s += sc.c_chol[i * n + j] * sc.r0[i];
                }
                sc.beta[j] = inv_sigma2 * s;
            }
            linalg::solve_lower(&sc.c_inv[..n * n], n, &mut sc.beta[..n]);
            for i in 0..n {
                sc.beta[i] += rng.normal_f64();
            }
            linalg::solve_upper_t(&sc.c_inv[..n * n], n, &mut sc.beta[..n]);
            if !simd::all_finite(&sc.beta[..n]) {
                return None;
            }
            let mut full = vec![0.0_f64; self.total_dim];
            self.assemble(u_core, &sc.beta[..n], &mut full);
            Some(full)
        })
    }

    /// Exact conditional moments `(E[u_full | u_core], Cov(z_gp | u_core))` for
    /// Rao-Blackwellized [`crate::cascade::engine::OutputContract::IntegralEstimate`].
    #[must_use]
    pub fn conditional_full_moments(&self, u_core: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.spec.n_obs;
        let cond = self.compute_cond_state(u_core)?;
        let mut cov_z = vec![0.0_f64; n * n];
        let mut li_buf = vec![0.0_f64; n * n];
        chol_inverse_sym(&cond.l_p, n, &mut li_buf, &mut cov_z);
        if !simd::all_finite(&cov_z) {
            return None;
        }
        let mut mean_full = vec![0.0_f64; self.total_dim];
        self.assemble(u_core, &cond.m_z, &mut mean_full);
        Some((mean_full, cov_z))
    }
}

impl<T: Target + ?Sized> Target for GpCollapsedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.spec.core_coords.len()
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        self.eval_marginal_impl(u, None, None)
    }

    fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
        self.eval_marginal_impl(u, Some(grad), None)
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        let parent_names = self.inner.param_names();
        self.spec
            .core_coords
            .iter()
            .map(|&idx| parent_names[idx].clone())
            .collect()
    }
}

/// Returns `true` iff `mg` is already collapsed (contains a `GaussianMarginal` factor) or
/// carries a conjugate Gaussian [`UncollapsedGpSpec`] owned by [`GpCollapsedTarget`].
///
/// Used by fail-closed structural detection for `ESS + ASIS` (`whitebox::select_ess_asis_gp`)
/// so `ESS + ASIS` never hijacks a Gaussian GP already handled by exact marginal collapse.
#[must_use]
pub fn is_gp_collapsed_model(mg: &numenomics_ir::ModelGraph) -> bool {
    mg.uncollapsed_gp.is_some()
        || mg
            .graph
            .factors()
            .iter()
            .any(|f| matches!(f.kind, numenomics_ir::FactorKind::GaussianMarginal(_)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade::engine::{CascadeConfig, run_cascade_with_model};
    use numenomics_core::special::softplus;
    use numenomics_ir::ModelGraph;

    /// Synthetic uncollapsed GP target matching `gp_funnel27` (with optional adversarial
    /// perturbation added to test runtime certification rejection).
    struct SyntheticUncollapsedGp {
        n: usize,
        sq_dist: Vec<f64>,
        y_obs: Vec<f64>,
        jitter: f64,
        quartic_perturb: f64,
        logistic_link: bool,
    }

    impl SyntheticUncollapsedGp {
        fn new(n: usize, quartic_perturb: f64, logistic_link: bool) -> Self {
            let xs: Vec<f64> = (0..n)
                .map(|i| -3.0 + 6.0 * (i as f64) / ((n - 1) as f64))
                .collect();
            let mut sq_dist = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    let d = xs[i] - xs[j];
                    sq_dist[i * n + j] = d * d;
                }
            }
            let y_obs: Vec<f64> = xs
                .iter()
                .enumerate()
                .map(|(i, &x)| x.sin() + 0.25 * ((i as f64) * 1.7).cos())
                .collect();
            Self {
                n,
                sq_dist,
                y_obs,
                jitter: 1e-6,
                quartic_perturb,
                logistic_link,
            }
        }

        fn mir_and_data(&self) -> (String, String) {
            let n = self.n;
            let d = 3 + n;
            let sq_rows: Vec<String> = (0..n)
                .map(|i| {
                    let row: Vec<String> = (0..n)
                        .map(|j| format!("{:.16}", self.sq_dist[i * n + j]))
                        .collect();
                    format!("[{}]", row.join(","))
                })
                .collect();
            let y_vals: Vec<String> = self.y_obs.iter().map(|v| format!("{v:.16}")).collect();
            let data = format!(
                r#"{{"D":{d},"N":{n},"y_obs":[{}],"sq_dist":[{}]}}"#,
                y_vals.join(","),
                sq_rows.join(",")
            );
            let mir = r"
            ((input_vars
              ((D <opaque> SInt)
               (N <opaque> SInt)
               (y_obs <opaque> (SVector AoS (Var N)))
               (sq_dist <opaque> (SMatrix AoS (Var N) (Var N)))))
             (prepare_data
              ((Decl (decl_adtype DataOnly) (decl_id D) (decl_type (Sized SInt)) (initialize Default))
               (Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
               (Decl (decl_adtype DataOnly) (decl_id y_obs) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
               (Decl (decl_adtype DataOnly) (decl_id sq_dist) (decl_type (Sized (SMatrix AoS (Var N) (Var N)))) (initialize Default))))
             (log_prob
              ((Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))
               (Decl (decl_adtype AutoDiffable) (decl_id log_alpha) (decl_type (Sized SReal))
                (initialize (Assign (Indexed (Var u) ((Single (Lit Int 1)))))))
               (Decl (decl_adtype AutoDiffable) (decl_id log_ell) (decl_type (Sized SReal))
                (initialize (Assign (Indexed (Var u) ((Single (Lit Int 2)))))))
               (Decl (decl_adtype AutoDiffable) (decl_id log_sigma) (decl_type (Sized SReal))
                (initialize (Assign (Indexed (Var u) ((Single (Lit Int 3)))))))
               (Decl (decl_adtype AutoDiffable) (decl_id z_gp) (decl_type (Sized (SVector AoS (Var N))))
                (initialize (Assign (Indexed (Var u) ((Between (Lit Int 4) (Var D)))))))
               (Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized SReal))
                (initialize (Assign (FunApp (StanLib exp) ((Var log_alpha))))))
               (Decl (decl_adtype AutoDiffable) (decl_id sigma) (decl_type (Sized SReal))
                (initialize (Assign (FunApp (StanLib exp) ((Var log_sigma))))))
               (Decl (decl_adtype AutoDiffable) (decl_id inv_ell2) (decl_type (Sized SReal))
                (initialize (Assign (FunApp (StanLib exp) ((FunApp (StanLib Times__) ((Lit Real -2.0) (Var log_ell))))))))
               (Decl (decl_adtype AutoDiffable) (decl_id inv_s2) (decl_type (Sized SReal))
                (initialize (Assign (FunApp (StanLib exp) ((FunApp (StanLib Times__) ((Lit Real -2.0) (Var log_sigma))))))))
               (Decl (decl_adtype AutoDiffable) (decl_id R) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
                (initialize (Assign (FunApp (StanLib exp)
                 ((FunApp (StanLib Times__)
                   ((FunApp (StanLib Times__) ((Lit Real -0.5) (Var sq_dist)))
                    (Var inv_ell2))))))))
               (For (loopvar i) (lower (Lit Int 1)) (upper (Var N))
                (body (Assignment ((LVariable R) ((Single (Var i)) (Single (Var i)))) UReal
                       (FunApp (StanLib Plus__)
                        ((Indexed (Var R) ((Single (Var i)) (Single (Var i))))
                         (Lit Real 1e-6))))))
               (Decl (decl_adtype AutoDiffable) (decl_id L_R) (decl_type (Sized (SMatrix AoS (Var N) (Var N)))) (initialize Default))
               (Assignment ((LVariable L_R) ()) UMatrix (FunApp (StanLib cholesky_decompose) ((Var R))))
               (Decl (decl_adtype AutoDiffable) (decl_id f) (decl_type (Sized (SVector AoS (Var N))))
                (initialize (Assign (FunApp (StanLib Times__) ((Var alpha) (FunApp (StanLib Times__) ((Var L_R) (Var z_gp))))))))
               (Decl (decl_adtype AutoDiffable) (decl_id r) (decl_type (Sized (SVector AoS (Var N))))
                (initialize (Assign (FunApp (StanLib Minus__) ((Var y_obs) (Var f))))))
               (TargetPE
                (FunApp (StanLib Plus__)
                 ((FunApp (StanLib Plus__)
                   ((FunApp (StanLib Plus__)
                     ((FunApp (StanLib Plus__)
                       ((FunApp (StanLib normal_lpdf) ((Var alpha) (Lit Real 0.0) (Lit Real 2.0)))
                        (Var log_alpha)))
                      (FunApp (StanLib normal_lpdf) ((Var log_ell) (Lit Real 0.0) (Lit Real 0.7)))))
                    (FunApp (StanLib Plus__)
                     ((FunApp (StanLib normal_lpdf) ((Var sigma) (Lit Real 0.0) (Lit Real 1.0)))
                      (Var log_sigma)))))
                  (FunApp (StanLib Minus__)
                   ((FunApp (StanLib Minus__)
                     ((FunApp (StanLib std_normal_lpdf) ((Var z_gp)))
                      (FunApp (StanLib Times__)
                       ((FunApp (StanLib Times__) ((Lit Real 0.5) (FunApp (StanLib dot_self) ((Var r)))))
                        (Var inv_s2)))))
                    (FunApp (StanLib Times__) ((Promotion (Var N)) (Var log_sigma)))))))
                ScalarTarget)))
             (output_vars
              ((u <opaque> ((out_unconstrained_st (SVector AoS (Var D)))
                   (out_constrained_st (SVector AoS (Var D)))
                   (out_block Parameters)
                   (out_trans Identity))))))
            ";
            (mir.to_owned(), data)
        }

        fn eval_exact_lp(&self, x: &[f64]) -> f64 {
            let n = self.n;
            let (log_alpha, log_ell, log_sigma) = (x[0], x[1], x[2]);
            let z_gp = &x[3..3 + n];
            let alpha = log_alpha.exp();
            let sigma = log_sigma.exp();
            let inv_ell2 = (-2.0 * log_ell).exp();
            let inv_s2 = (-2.0 * log_sigma).exp();
            let mut l_r = vec![0.0_f64; n * n];
            for i in 0..n {
                l_r[i * n + i] = 1.0 + self.jitter;
                for j in 0..i {
                    let v = (-0.5 * self.sq_dist[i * n + j] * inv_ell2).exp();
                    l_r[i * n + j] = v;
                    l_r[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut l_r, n).is_err() {
                return f64::NEG_INFINITY;
            }
            let f = linalg::mul_lower(&l_r, n, z_gp)
                .into_iter()
                .map(|v| alpha * v)
                .collect::<Vec<_>>();
            let mut lp = -0.5 * (alpha / 2.0).powi(2) - 2.0_f64.ln() - HALF_LN_2PI + log_alpha
                - 0.5 * (log_ell / 0.7).powi(2)
                - 0.7_f64.ln()
                - HALF_LN_2PI
                - 0.5 * sigma * sigma
                - HALF_LN_2PI
                + log_sigma;
            for &zi in z_gp {
                lp += -0.5 * zi * zi - HALF_LN_2PI;
            }
            if self.logistic_link {
                for i in 0..n {
                    let yi = if self.y_obs[i] > 0.0 { 1.0 } else { 0.0 };
                    let fi = f[i];
                    lp += yi * fi - softplus(fi);
                }
            } else {
                let mut rss = 0.0_f64;
                for i in 0..n {
                    let ri = self.y_obs[i] - f[i];
                    rss += ri * ri;
                }
                lp += -0.5 * rss * inv_s2 - (n as f64) * log_sigma;
            }
            if self.quartic_perturb != 0.0 {
                lp -= self.quartic_perturb * z_gp[0].powi(4);
            }
            lp
        }
    }

    impl Target for SyntheticUncollapsedGp {
        fn dim(&self) -> usize {
            3 + self.n
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            self.eval_exact_lp(x)
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let lp = self.eval_exact_lp(x);
            if !lp.is_finite() {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            // Central-difference gradient (accurate to ~1e-11 for test oracle).
            let mut xp = x.to_vec();
            for j in 0..x.len() {
                let h = 1e-6 * (1.0 + x[j].abs());
                let x0 = xp[j];
                xp[j] = x0 + h;
                let fp = self.eval_exact_lp(&xp);
                xp[j] = x0 - h;
                let fm = self.eval_exact_lp(&xp);
                xp[j] = x0;
                grad[j] = (fp - fm) / (2.0 * h);
            }
            lp
        }

        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    #[test]
    fn marginal_gradient_and_joint_identity_exact_parity() {
        let model = SyntheticUncollapsedGp::new(12, 0.0, false);
        let (mir, data) = model.mir_and_data();
        let mg = ModelGraph::from_stan_mir(&mir, None, &data).expect("MIR lift");
        let spec = mg
            .uncollapsed_gp
            .as_ref()
            .expect("UncollapsedGpSpec must be recognized");
        assert_eq!(spec.n_obs, 12);
        assert_eq!(spec.core_coords, vec![0, 1, 2]);
        assert_eq!(spec.elim_coords.len(), 12);

        // Certify against the exact CompiledDensity (analytic reverse-mode gradients to ~1e-13).
        let compiled = mg.compile_density().expect("compiled density");
        struct CompiledAdapter(CompiledDensity);
        impl Target for CompiledAdapter {
            fn dim(&self) -> usize {
                self.0.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.0.log_density(x, &mut DensityScratch::default())
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                self.0
                    .log_density_grad(x, grad, &mut DensityScratch::default())
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Unknown
            }
        }
        let inner = CompiledAdapter(compiled);
        let mut gp = GpCollapsedTarget::from_model_spec(&inner, mg.dim, spec).expect("gp target");
        let (ok, probe_evals) = gp.certify_against_inner();
        assert!(ok, "exact uncollapsed GP must pass runtime certification");
        assert_eq!(probe_evals, GP_CERTIFY_PROBE_EVALS);

        // Verify analytical marginal gradient vs 4th-order Richardson FD to < 1e-11.
        let u = [0.23, -0.17, -0.41];
        let mut g = [0.0_f64; 3];
        let lp0 = gp.log_density_grad(&u, &mut g);
        assert!(lp0.is_finite());
        for j in 0..3 {
            let h = 1e-4;
            let mut up = u;
            let mut um = u;
            up[j] += h;
            um[j] -= h;
            let d1 = (gp.log_density(&up) - gp.log_density(&um)) / (2.0 * h);
            let mut up2 = u;
            let mut um2 = u;
            up2[j] += 0.5 * h;
            um2[j] -= 0.5 * h;
            let d2 = (gp.log_density(&up2) - gp.log_density(&um2)) / h;
            let rich = (4.0 * d2 - d1) / 3.0;
            assert!(
                (g[j] - rich).abs() < 1e-11 * (1.0 + rich.abs()),
                "marginal grad[{j}] mismatch: analytic={} fd={}",
                g[j],
                rich
            );
        }

        // Verify joint-identity `lp_inner(u, z) == lp_marg(u) + lp_cond(z | u)` across random `(u, z)` to < 1e-11.
        let cond = gp.compute_cond_state(&u).expect("cond state");
        let z: Vec<f64> = (0..12)
            .map(|i| 0.5 * ((i as f64) * 0.77 + 0.2).sin())
            .collect();
        let mut x = vec![0.0_f64; mg.dim];
        gp.assemble(&u, &z, &mut x);
        let lp_in = inner.log_density(&x);
        let diff: Vec<f64> = (0..12).map(|i| z[i] - cond.m_z[i]).collect();
        let p_diff = linalg::matvec(&cond.p_mat, 12, 12, &diff);
        let lp_cond = -(12.0 * HALF_LN_2PI) + cond.half_log_det_p - 0.5 * simd::dot(&diff, &p_diff);
        assert!(
            (lp_in - (lp0 + lp_cond)).abs() < 1e-11,
            "joint identity mismatch: inner={lp_in} vs marg+cond={}",
            lp0 + lp_cond
        );
    }

    #[test]
    fn adversarial_non_gaussian_perturbation_and_logistic_link_rejected() {
        let clean = SyntheticUncollapsedGp::new(8, 0.0, false);
        let (mir, data) = clean.mir_and_data();
        let mg = ModelGraph::from_stan_mir(&mir, None, &data).expect("MIR lift");
        let spec = mg.uncollapsed_gp.as_ref().expect("gp spec");

        // 1. Extra quartic term `0.1 * z_gp[0]^4`: certifier MUST reject!
        let quartic = SyntheticUncollapsedGp::new(8, 0.1, false);
        let mut gp_q = GpCollapsedTarget::from_model_spec(&quartic, mg.dim, spec).expect("gp");
        let (ok_q, _) = gp_q.certify_against_inner();
        assert!(!ok_q, "quartic z_gp^4 perturbation must be rejected");

        // 2. Logistic link instead of Gaussian observation model: certifier MUST reject!
        let logistic = SyntheticUncollapsedGp::new(8, 0.0, true);
        let mut gp_l = GpCollapsedTarget::from_model_spec(&logistic, mg.dim, spec).expect("gp");
        let (ok_l, _) = gp_l.certify_against_inner();
        assert!(!ok_l, "logistic link target must be rejected");

        // 3. Full Cascade run on the quartic-perturbed target with forged ModelGraph must
        //    reject collapse and fall back cleanly to uncollapsed sampling without panicking.
        let cfg = CascadeConfig {
            max_evals: 600,
            n_chains: 2,
            draws_per_chain: 20,
            seed: 7,
            parallel_chains: false,
            enable_compiled_density: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&quartic, Some(&mg), &cfg);
        assert_eq!(out.diagnostics.whitebox_schur_eliminated, 0);
        assert!(out.diagnostics.total_evals <= cfg.max_evals as u64);
    }

    #[test]
    fn gp_collapse_strictly_obeys_max_evals_budget_including_back_sampling() {
        let model = SyntheticUncollapsedGp::new(8, 0.0, false);
        let (mir, data) = model.mir_and_data();
        let mg = ModelGraph::from_stan_mir(&mir, None, &data).expect("MIR lift");

        let cfg = CascadeConfig {
            max_evals: 1500,
            n_chains: 2,
            draws_per_chain: 40,
            seed: 11,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&model, Some(&mg), &cfg);
        assert!(
            !out.abstained,
            "run should succeed: {:?}",
            out.abstain_reason
        );
        assert_eq!(out.diagnostics.whitebox_schur_eliminated, 8);
        assert!(
            out.diagnostics.total_evals <= cfg.max_evals as u64,
            "total_evals={} exceeded max_evals={}",
            out.diagnostics.total_evals,
            cfg.max_evals
        );
        assert_eq!(out.n_chains(), 2);
        assert!(
            out.draws_per_chain() >= 2 && out.draws_per_chain() <= 40,
            "draws_per_chain={} out of expected range",
            out.draws_per_chain()
        );
        assert_eq!(out.chains[0][0].len(), 11);

        // Uncapped run returns all 40 requested draws per chain.
        let cfg_full = CascadeConfig {
            max_evals: 0,
            ..cfg
        };
        let out_full = run_cascade_with_model(&model, Some(&mg), &cfg_full);
        assert!(!out_full.abstained);
        assert_eq!(out_full.diagnostics.whitebox_schur_eliminated, 8);
        assert_eq!(out_full.draws_per_chain(), 40);

        // Kill switch (`enable_whitebox_schur = false`) must cleanly disable GP collapse.
        let cfg_off = CascadeConfig {
            enable_whitebox_schur: false,
            max_evals: 400,
            n_chains: 2,
            draws_per_chain: 10,
            seed: 11,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out_off = run_cascade_with_model(&model, Some(&mg), &cfg_off);
        assert_eq!(out_off.diagnostics.whitebox_schur_eliminated, 0);
    }

    #[test]
    fn faer_large_n_cholesky_inverse_and_syrk_parity() {
        // Exercises `n >= FAER_GP_MIN_DIM` (`faer::Par::Seq` Cholesky, inverse, and SYRK)
        // on native targets and the scalar fallback on `wasm32`.
        let model = SyntheticUncollapsedGp::new(36, 0.0, false);
        let (mir, data) = model.mir_and_data();
        let mg = ModelGraph::from_stan_mir(&mir, None, &data).expect("MIR lift");
        let spec = mg.uncollapsed_gp.as_ref().expect("gp spec");
        let compiled = mg.compile_density().expect("compiled density");
        struct CompiledAdapter(CompiledDensity);
        impl Target for CompiledAdapter {
            fn dim(&self) -> usize {
                self.0.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.0.log_density(x, &mut DensityScratch::default())
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                self.0
                    .log_density_grad(x, grad, &mut DensityScratch::default())
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Unknown
            }
        }
        let inner = CompiledAdapter(compiled);
        let mut gp = GpCollapsedTarget::from_model_spec(&inner, mg.dim, spec).expect("gp target");
        let (ok, _) = gp.certify_against_inner();
        assert!(ok, "N=36 faer path must certify against CompiledDensity");

        let mut rng = crate::sampling::stream(
            42,
            numenomics_core::rng::PhaseDomain::Production,
            0,
            crate::sampling::StreamTag::BackSample,
            0,
        );
        let draw = gp
            .lift_draw(&[0.1, -0.2, -0.3], &mut rng)
            .expect("N=36 back-sample");
        assert_eq!(draw.len(), 39);
        assert!(simd::all_finite(&draw));
    }

    #[test]
    fn gp_exp_quad_cov_full_normal_with_constrained_hyperparams_certifies() {
        let n = 8_usize;
        let xs: Vec<f64> = (0..n).map(|i| -2.0 + 4.0 * (i as f64) / 7.0).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| 0.5 + x.cos()).collect();
        let x_json: Vec<String> = xs.iter().map(|v| format!("{v:.16}")).collect();
        let y_json: Vec<String> = ys.iter().map(|v| format!("{v:.16}")).collect();
        let data = format!(
            r#"{{"N":{n},"x":[{}],"y":[{}]}}"#,
            x_json.join(","),
            y_json.join(",")
        );
        let mir = r"
        ((input_vars
          ((N <opaque> SInt)
           (x <opaque> (SArray SReal (Var N)))
           (y <opaque> (SVector AoS (Var N)))))
         (prepare_data
          ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id x) (decl_type (Sized (SArray SReal (Var N)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))))
         (log_prob
          ((Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id rho) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id sigma) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id mu) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id eta) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id K) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
            (initialize (Assign (FunApp (StanLib Plus__)
             ((FunApp (StanLib gp_exp_quad_cov) ((Var x) (Var alpha) (Var rho)))
              (FunApp (StanLib diag_matrix) ((FunApp (StanLib rep_vector) ((Lit Real 1e-6) (Var N))))))))))
           (Decl (decl_adtype AutoDiffable) (decl_id L_K) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
            (initialize (Assign (FunApp (StanLib cholesky_decompose) ((Var K))))))
           (Decl (decl_adtype AutoDiffable) (decl_id f) (decl_type (Sized (SVector AoS (Var N))))
            (initialize (Assign (FunApp (StanLib Plus__)
             ((Var mu) (FunApp (StanLib Times__) ((Var L_K) (Var eta))))))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var alpha) (Lit Real 0.0) (Lit Real 2.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var rho) (Lit Real 0.0) (Lit Real 2.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var sigma) (Lit Real 0.0) (Lit Real 1.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var mu) (Lit Real 0.0) (Lit Real 2.0))))
           (TargetPE (FunApp (StanLib std_normal_lpdf) ((Var eta))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var y) (Var f) (Var sigma))))))
         (output_vars
          ((alpha <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
           (rho <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
           (sigma <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
           (mu <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity)))
           (eta <opaque> ((out_unconstrained_st (SVector AoS (Var N))) (out_constrained_st (SVector AoS (Var N))) (out_block Parameters) (out_trans Identity))))))
        ";
        let mg = ModelGraph::from_stan_mir(mir, None, &data).expect("MIR lift");
        let spec = mg
            .uncollapsed_gp
            .as_ref()
            .expect("gp_exp_quad_cov + normal_lpdf must be recognized");
        assert!(spec.includes_normal_norm);
        assert_eq!(spec.n_obs, n);
        assert_eq!(spec.core_coords, vec![0, 1, 2, 3]);

        let compiled = mg.compile_density().expect("compiled density");
        struct CompiledAdapter(CompiledDensity);
        impl Target for CompiledAdapter {
            fn dim(&self) -> usize {
                self.0.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.0.log_density(x, &mut DensityScratch::default())
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                self.0
                    .log_density_grad(x, grad, &mut DensityScratch::default())
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Unknown
            }
        }
        let inner = CompiledAdapter(compiled);
        let mut gp = GpCollapsedTarget::from_model_spec(&inner, mg.dim, spec).expect("gp target");
        let (ok, _) = gp.certify_against_inner();
        assert!(
            ok,
            "gp_exp_quad_cov with constrained hyperparams + mean offset must certify"
        );
    }

    #[test]
    fn gp_cholesky_tail_small_coord_gradient_bug_is_rejected_by_certification() {
        // Ill-conditioned GP/Cholesky model where an extreme probe reaches `|lp| > 5e11` and
        // `|g_sigma| ~ 1.4e12` while `|g_rho| ~ 400`. An injected `0.01` error on `g_rho` MUST
        // be rejected by certification (huge `g_sigma` must never mask a small-coordinate bug).
        let n = 8_usize;
        let xs: Vec<f64> = (0..n).map(|i| 1e-8 * (i as f64)).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| 10_000.0 * (0.5 + x.cos())).collect();
        let x_json: Vec<String> = xs.iter().map(|v| format!("{v:.16}")).collect();
        let y_json: Vec<String> = ys.iter().map(|v| format!("{v:.16}")).collect();
        let data = format!(
            r#"{{"N":{n},"x":[{}],"y":[{}]}}"#,
            x_json.join(","),
            y_json.join(",")
        );
        let mir = r"
        ((input_vars
          ((N <opaque> SInt)
           (x <opaque> (SArray SReal (Var N)))
           (y <opaque> (SVector AoS (Var N)))))
         (prepare_data
          ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id x) (decl_type (Sized (SArray SReal (Var N)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))))
         (log_prob
          ((Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id rho) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id sigma) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id mu) (decl_type (Sized SReal)) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id eta) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
           (Decl (decl_adtype AutoDiffable) (decl_id K) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
            (initialize (Assign (FunApp (StanLib Plus__)
             ((FunApp (StanLib gp_exp_quad_cov) ((Var x) (Var alpha) (Var rho)))
              (FunApp (StanLib diag_matrix) ((FunApp (StanLib rep_vector) ((Lit Real 1e-10) (Var N))))))))))
           (Decl (decl_adtype AutoDiffable) (decl_id L_K) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
            (initialize (Assign (FunApp (StanLib cholesky_decompose) ((Var K))))))
           (Decl (decl_adtype AutoDiffable) (decl_id f) (decl_type (Sized (SVector AoS (Var N))))
            (initialize (Assign (FunApp (StanLib Plus__)
             ((Var mu) (FunApp (StanLib Times__) ((Var L_K) (Var eta))))))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var alpha) (Lit Real 0.0) (Lit Real 2.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var rho) (Lit Real 0.0) (Lit Real 2.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var sigma) (Lit Real 0.0) (Lit Real 1.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var mu) (Lit Real 0.0) (Lit Real 2.0))))
           (TargetPE (FunApp (StanLib std_normal_lpdf) ((Var eta))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var y) (Var f) (Var sigma))))))
         (output_vars
          ((alpha <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
           (rho <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
           (sigma <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
           (mu <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity)))
           (eta <opaque> ((out_unconstrained_st (SVector AoS (Var N))) (out_constrained_st (SVector AoS (Var N))) (out_block Parameters) (out_trans Identity))))))
        ";
        let mg = ModelGraph::from_stan_mir(mir, None, &data).expect("MIR lift");
        let compiled = mg.compile_density().expect("compiled density");

        struct PerturbedGpOracle(CompiledDensity);
        impl Target for PerturbedGpOracle {
            fn dim(&self) -> usize {
                self.0.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.0.log_density(x, &mut DensityScratch::default())
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let lp = self
                    .0
                    .log_density_grad(x, grad, &mut DensityScratch::default());
                if lp.abs() > 5e11 {
                    grad[1] += 0.01;
                }
                lp
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Unknown
            }
        }

        let inner = PerturbedGpOracle(compiled.clone());
        let mut target =
            crate::cascade::engine::compiled_target::CompiledTarget::new(&inner, compiled);
        let err = target
            .certify(6)
            .expect_err("0.01 gradient bug on small g_rho coord must fail certification");
        assert!(err.contains("gradient differs"), "{err}");
    }
}

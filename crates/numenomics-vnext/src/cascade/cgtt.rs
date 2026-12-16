//! **M1a** — multi-driver, rotation-equivariant, two-branch Conditional Gaussian Triangular
//! Transport (CGTT), matching `pudding/lean/Cascade/MultiDriverCgtt.lean`.
//!
//! The map acts on a latent `(a, eps) in R^r x R^m` (`m = d - r`) and an orthogonal ambient
//! frame `W = [W_a, W_b] in O(d)` with a transverse rotation `Q in O(m)`:
//!
//! ```text
//! y_j = m_j(a) + d_j(a) eps_j,   b = Q y,   z = W_a a + W_b b,
//! log|det dz/d(a, eps)| = -1/2 sum_j ell_j(a)
//! ```
//!
//! with affine branch scores `u_j = alpha_j + beta_j . a`, `v_j = gamma_j + delta_j . a`
//! (both clamped to `[-80, 80]`, derivative zeroed when clamped), log-precision
//! `ell_j = logaddexp(u_j, v_j)` (`twoBranchLogPrec`), gate `s_j = sigmoid(v_j - u_j)`,
//! mean `m_j = m0_j + s_j (c_j - m0_j)` and scale `d_j = exp(-ell_j / 2)`.
//! Discovery may additionally shear each fiber by `b_j . a`. This triangular
//! translation has unit Jacobian determinant and leaves the drivers unchanged.
//!
//! The forward map, its inverse, and the exact pulled-back gradient are each one pass
//! (`O(d (r + m))` with the frame product `W_b Q` cached); the inverse needs no Newton
//! iteration because the map is block-triangular (`cgtt_left_inverse`, `cgtt_right_inverse`).

use core::f64::consts::LN_2;

use numenomics_core::oracle::NormalizationProvenance;

use crate::error::VNextError;
use crate::target::Target;

/// Clamp applied to both affine branch scores `u_j`, `v_j`.
pub const SCORE_CLAMP: f64 = 80.0;

/// Orthonormality tolerance accepted by [`MultiDriverCgtt::new`].
const ORTHO_TOL: f64 = 1e-8;

/// Parameters of one transverse child `j` (one coordinate of the fiber `y`).
#[derive(Clone, Debug, PartialEq)]
pub struct CgttChild {
    /// Intercept of branch `u`.
    pub alpha: f64,
    /// Driver slope of branch `u` (length `r`).
    pub beta: Vec<f64>,
    /// Intercept of branch `v`.
    pub gamma: f64,
    /// Driver slope of branch `v` (length `r`).
    pub delta: Vec<f64>,
    /// Conditional mean reached when branch `v` dominates (`s_j -> 1`).
    pub c: f64,
    /// Conditional mean reached when branch `u` dominates (`s_j -> 0`).
    pub m0: f64,
}

impl CgttChild {
    /// Child with unit scale and zero mean for every driver value (`ell_j == 0`).
    pub fn unit(r: usize) -> Self {
        Self {
            alpha: -LN_2,
            beta: vec![0.0; r],
            gamma: -LN_2,
            delta: vec![0.0; r],
            c: 0.0,
            m0: 0.0,
        }
    }

    /// Child with constant log-precision `ell` and constant mean `mean`.
    pub fn constant(r: usize, ell: f64, mean: f64) -> Self {
        Self {
            alpha: ell - LN_2,
            beta: vec![0.0; r],
            gamma: ell - LN_2,
            delta: vec![0.0; r],
            c: mean,
            m0: mean,
        }
    }
}

/// Per-child quantities at a driver value `a`.
#[derive(Clone, Copy, Debug)]
struct ChildEval {
    /// `ell_j(a)`.
    ell: f64,
    /// `s_j(a)`.
    s: f64,
    /// `m_j(a)`.
    mean: f64,
    /// `d_j(a) = exp(-ell_j / 2)`.
    scale: f64,
    /// `du/da` is live (score not clamped).
    du_live: bool,
    /// `dv/da` is live.
    dv_live: bool,
}

/// Clamp a branch score; reports whether the derivative survives.
#[inline]
fn clamp_score(x: f64) -> (f64, bool) {
    if x > SCORE_CLAMP {
        (SCORE_CLAMP, false)
    } else if x < -SCORE_CLAMP {
        (-SCORE_CLAMP, false)
    } else {
        (x, true)
    }
}

/// `ln(e^u + e^v)`, exact (`u + ln 2`) on ties.
#[inline]
pub fn logaddexp(u: f64, v: f64) -> f64 {
    if u == v {
        return u + LN_2;
    }
    let m = u.max(v);
    m + (-(u - v).abs()).exp().ln_1p()
}

/// Logistic sigmoid, stable for both signs.
#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Multi-driver two-branch CGTT bijection `R^d -> R^d` (`MultiDriverCgtt.lean`).
#[derive(Clone, Debug)]
pub struct MultiDriverCgtt {
    d: usize,
    r: usize,
    /// `W_a`, row-major `d x r`.
    w_a: Vec<f64>,
    /// `W_b`, row-major `d x m`.
    w_b: Vec<f64>,
    /// `Q`, row-major `m x m`.
    q: Vec<f64>,
    /// Cached transverse frame `F = W_b Q`, row-major `d x m`.
    f: Vec<f64>,
    children: Vec<CgttChild>,
    mean_slopes: Vec<f64>,
    identity: bool,
}

fn check_orthonormal_cols(
    mat: &[f64],
    rows: usize,
    cols: usize,
    what: &str,
) -> Result<(), VNextError> {
    for k in 0..cols {
        for l in k..cols {
            let dot: f64 = (0..rows)
                .map(|i| mat[i * cols + k] * mat[i * cols + l])
                .sum();
            let want = if k == l { 1.0 } else { 0.0 };
            if !((dot - want).abs() <= ORTHO_TOL) {
                return Err(VNextError::InvalidInput(format!(
                    "{what} columns are not orthonormal (<col {k}, col {l}> = {dot})"
                )));
            }
        }
    }
    Ok(())
}

impl MultiDriverCgtt {
    /// Build from the frame `W_a` (`d x r`, row-major), `W_b` (`d x m`, row-major), the
    /// transverse rotation `Q` (`m x m`, row-major) and one [`CgttChild`] per fiber coordinate.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] on inconsistent shapes, non-finite parameters, or a frame
    /// that is not orthogonal (`W_a^T W_a = I_r`, `W_b^T W_b = I_m`, `W_a^T W_b = 0`,
    /// `Q^T Q = I_m`, to `1e-8`).
    pub fn new(
        d: usize,
        r: usize,
        w_a: Vec<f64>,
        w_b: Vec<f64>,
        q: Vec<f64>,
        children: Vec<CgttChild>,
    ) -> Result<Self, VNextError> {
        if r > d {
            return Err(VNextError::InvalidInput(format!(
                "driver rank {r} > dimension {d}"
            )));
        }
        let m = d - r;
        if w_a.len() != d * r || w_b.len() != d * m || q.len() != m * m || children.len() != m {
            return Err(VNextError::InvalidInput("CGTT frame / child shapes".into()));
        }
        if children
            .iter()
            .any(|c| c.beta.len() != r || c.delta.len() != r)
        {
            return Err(VNextError::InvalidInput(
                "CGTT child slope length != r".into(),
            ));
        }
        let finite = w_a.iter().chain(&w_b).chain(&q).all(|v| v.is_finite())
            && children.iter().all(|c| {
                c.alpha.is_finite()
                    && c.gamma.is_finite()
                    && c.c.is_finite()
                    && c.m0.is_finite()
                    && c.beta.iter().chain(&c.delta).all(|v| v.is_finite())
            });
        if !finite {
            return Err(VNextError::InvalidInput(
                "CGTT parameters must be finite".into(),
            ));
        }
        check_orthonormal_cols(&w_a, d, r, "W_a")?;
        check_orthonormal_cols(&w_b, d, m, "W_b")?;
        check_orthonormal_cols(&q, m, m, "Q")?;
        for k in 0..r {
            for j in 0..m {
                let dot: f64 = (0..d).map(|i| w_a[i * r + k] * w_b[i * m + j]).sum();
                if !(dot.abs() <= ORTHO_TOL) {
                    return Err(VNextError::InvalidInput(format!(
                        "W_a column {k} is not orthogonal to W_b column {j} ({dot})"
                    )));
                }
            }
        }
        let mut f = vec![0.0; d * m];
        for i in 0..d {
            for j in 0..m {
                f[i * m + j] = (0..m).map(|l| w_b[i * m + l] * q[l * m + j]).sum();
            }
        }
        Ok(Self {
            d,
            r,
            w_a,
            w_b,
            q,
            f,
            children,
            mean_slopes: vec![0.0; m * r],
            identity: false,
        })
    }

    /// Exact identity map on `R^d` (`r = 0`, `W_b = Q = I`, unit children):
    /// `z = eps` and `log_abs_det = 0` bit-for-bit.
    pub fn identity(d: usize) -> Self {
        let mut eye = vec![0.0; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        Self {
            d,
            r: 0,
            w_a: Vec::new(),
            w_b: eye.clone(),
            q: eye.clone(),
            f: eye,
            children: (0..d).map(|_| CgttChild::unit(0)).collect(),
            mean_slopes: Vec::new(),
            identity: true,
        }
    }

    /// Ambient dimension `d`.
    pub const fn dim(&self) -> usize {
        self.d
    }

    /// Driver rank `r`.
    pub const fn rank(&self) -> usize {
        self.r
    }

    /// `true` for [`Self::identity`].
    pub const fn is_identity(&self) -> bool {
        self.identity
    }

    /// `W_a` (`d x r`, row-major).
    pub fn w_a(&self) -> &[f64] {
        &self.w_a
    }

    /// `W_b` (`d x m`, row-major).
    pub fn w_b(&self) -> &[f64] {
        &self.w_b
    }

    /// `Q` (`m x m`, row-major).
    pub fn q(&self) -> &[f64] {
        &self.q
    }

    /// Cached transverse frame `F = W_b Q` (`d x m`, row-major).
    pub fn transverse_frame(&self) -> &[f64] {
        &self.f
    }

    /// Transverse children.
    pub fn children(&self) -> &[CgttChild] {
        &self.children
    }

    /// Additional affine slopes of the conditional means, one row per child.
    pub fn mean_slopes(&self) -> &[f64] {
        &self.mean_slopes
    }

    pub(super) fn with_mean_slopes(mut self, slopes: Vec<f64>) -> Self {
        debug_assert_eq!(slopes.len(), (self.d - self.r) * self.r);
        self.mean_slopes = slopes;
        self
    }

    /// Driver projector `P = W_a W_a^T` (`d x d`, row-major).
    pub fn driver_projector(&self) -> Vec<f64> {
        let (d, r) = (self.d, self.r);
        let mut p = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                p[i * d + j] = (0..r)
                    .map(|k| self.w_a[i * r + k] * self.w_a[j * r + k])
                    .sum();
            }
        }
        p
    }

    fn eval_child(&self, j: usize, a: &[f64]) -> ChildEval {
        let c = &self.children[j];
        let u_raw = c.alpha + c.beta.iter().zip(a).map(|(b, x)| b * x).sum::<f64>();
        let v_raw = c.gamma + c.delta.iter().zip(a).map(|(b, x)| b * x).sum::<f64>();
        let (u, du_live) = clamp_score(u_raw);
        let (v, dv_live) = clamp_score(v_raw);
        let ell = logaddexp(u, v);
        let s = sigmoid(v - u);
        ChildEval {
            ell,
            s,
            mean: c.m0
                + s * (c.c - c.m0)
                + self.mean_slopes[j * self.r..(j + 1) * self.r]
                    .iter()
                    .zip(a)
                    .map(|(b, x)| b * x)
                    .sum::<f64>(),
            scale: (-0.5 * ell).exp(),
            du_live,
            dv_live,
        }
    }

    pub(super) fn child_mean_log_precision(&self, j: usize, a: &[f64]) -> (f64, f64) {
        let child = self.eval_child(j, a);
        (child.mean, child.ell)
    }

    /// `log|det dz/d(a, eps)| = -1/2 sum_j ell_j(a)` at driver value `a`.
    pub fn log_abs_det(&self, a: &[f64]) -> f64 {
        if self.identity {
            return 0.0;
        }
        -0.5 * (0..self.d - self.r)
            .map(|j| self.eval_child(j, a).ell)
            .sum::<f64>()
    }

    /// One-pass forward map `(a, eps) -> (z, log_abs_det)`.
    pub fn forward(&self, a: &[f64], eps: &[f64]) -> (Vec<f64>, f64) {
        let (d, r) = (self.d, self.r);
        let m = d - r;
        assert_eq!(a.len(), r, "driver length");
        assert_eq!(eps.len(), m, "fiber length");
        if self.identity {
            return (eps.to_vec(), 0.0);
        }
        let mut y = vec![0.0; m];
        let mut ell_sum = 0.0;
        for j in 0..m {
            let e = self.eval_child(j, a);
            y[j] = e.mean + e.scale * eps[j];
            ell_sum += e.ell;
        }
        let mut z = vec![0.0; d];
        for i in 0..d {
            let mut acc = 0.0;
            for k in 0..r {
                acc += self.w_a[i * r + k] * a[k];
            }
            for j in 0..m {
                acc += self.f[i * m + j] * y[j];
            }
            z[i] = acc;
        }
        (z, -0.5 * ell_sum)
    }

    /// Forward map on the stacked latent `x = [a; eps]`.
    pub fn forward_latent(&self, x: &[f64]) -> (Vec<f64>, f64) {
        self.forward(&x[..self.r], &x[self.r..])
    }

    /// One-pass, zero-Newton inverse `z -> (a, eps)`.
    pub fn inverse(&self, z: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (d, r) = (self.d, self.r);
        let m = d - r;
        assert_eq!(z.len(), d, "ambient length");
        if self.identity {
            return (Vec::new(), z.to_vec());
        }
        let a: Vec<f64> = (0..r)
            .map(|k| (0..d).map(|i| self.w_a[i * r + k] * z[i]).sum())
            .collect();
        let eps = (0..m)
            .map(|j| {
                let y: f64 = (0..d).map(|i| self.f[i * m + j] * z[i]).sum();
                let e = self.eval_child(j, &a);
                (y - e.mean) * (0.5 * e.ell).exp()
            })
            .collect();
        (a, eps)
    }

    /// Inverse map returning the stacked latent `[a; eps]`.
    pub fn inverse_latent(&self, z: &[f64]) -> Vec<f64> {
        let (mut a, eps) = self.inverse(z);
        a.extend(eps);
        a
    }

    /// Exact pulled-back gradient of `log pi_tilde(a, eps) = log pi_z(z) + log_abs_det(a)`
    /// given `g_z = grad log pi_z(z)` at `z = forward(a, eps)`; returns `[grad_a; grad_eps]`.
    pub fn pullback_grad(&self, a: &[f64], eps: &[f64], g_z: &[f64]) -> Vec<f64> {
        let (d, r) = (self.d, self.r);
        let m = d - r;
        if self.identity {
            return g_z.to_vec();
        }
        // g_a_z = W_a^T g_z, h = Q^T W_b^T g_z = F^T g_z.
        let mut out = vec![0.0; d];
        for k in 0..r {
            out[k] = (0..d).map(|i| self.w_a[i * r + k] * g_z[i]).sum();
        }
        for j in 0..m {
            let h: f64 = (0..d).map(|i| self.f[i * m + j] * g_z[i]).sum();
            let e = self.eval_child(j, a);
            out[r + j] = e.scale * h;
            if r == 0 {
                continue;
            }
            let c = &self.children[j];
            let ds = e.s * (1.0 - e.s);
            let mean_coef = h * (c.c - c.m0) * ds;
            let ell_coef = -0.5 * (1.0 + h * e.scale * eps[j]);
            for k in 0..r {
                let du = if e.du_live { c.beta[k] } else { 0.0 };
                let dv = if e.dv_live { c.delta[k] } else { 0.0 };
                out[k] += h * self.mean_slopes[j * r + k]
                    + mean_coef * (dv - du)
                    + ell_coef * ((1.0 - e.s) * du + e.s * dv);
            }
        }
        out
    }

    /// Pulled-back gradient on the stacked latent `x = [a; eps]`.
    pub fn pullback_grad_latent(&self, x: &[f64], g_z: &[f64]) -> Vec<f64> {
        self.pullback_grad(&x[..self.r], &x[self.r..], g_z)
    }
}

/// `log pi_tilde(x) = log pi(T(x)) + log|det dT/dx|` on the CGTT latent `x = [a; eps]`.
pub struct CgttTarget<'a> {
    base: &'a dyn Target,
    map: &'a MultiDriverCgtt,
}

impl core::fmt::Debug for CgttTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CgttTarget")
            .field("dim", &self.map.dim())
            .field("rank", &self.map.rank())
            .finish_non_exhaustive()
    }
}

impl<'a> CgttTarget<'a> {
    /// Pull `base` back through `map`.
    ///
    /// # Errors
    /// [`VNextError::InvalidInput`] when the dimensions differ.
    pub fn new(base: &'a dyn Target, map: &'a MultiDriverCgtt) -> Result<Self, VNextError> {
        if base.dim() != map.dim() {
            return Err(VNextError::InvalidInput(format!(
                "target dimension {} != CGTT dimension {}",
                base.dim(),
                map.dim()
            )));
        }
        Ok(Self { base, map })
    }

    /// The bijection.
    pub const fn map(&self) -> &MultiDriverCgtt {
        self.map
    }
}

impl Target for CgttTarget<'_> {
    fn dim(&self) -> usize {
        self.map.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let (z, lad) = self.map.forward_latent(x);
        let lp = self.base.log_density(&z);
        if lp.is_finite() {
            lp + lad
        } else {
            f64::NEG_INFINITY
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let (z, lad) = self.map.forward_latent(x);
        let mut g_z = vec![0.0; z.len()];
        let lp = self.base.log_density_grad(&z, &mut g_z);
        if !lp.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        grad.copy_from_slice(&self.map.pullback_grad_latent(x, &g_z));
        lp + lad
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.base.normalization()
    }
}

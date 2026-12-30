//! Volume-preserving strictly-lower-triangular quadratic+linear ridge shear transport
//! (`QuadraticShearTransport`) with antithetic-parity subspace discovery and zero-eval
//! Gaussian pre-screening.
//!
//! ### Mathematical form
//! Given an expansion center `center ∈ R^d`, an orthonormal ridge-aligned basis
//! `Q = [q_0, ..., q_{r-1}]` (`r <= d`, `Q^T Q = I_r`), strictly lower-triangular
//! quadratic+linear terms `(child, parent, quad, lin)` with `parent < child < r`, and
//! strictly lower-triangular cross-product terms `(child, p, q, coeff)` with
//! `0 <= p < q < child < r`:
//!
//! ```text
//! v = Q^T (z - center)                                               ∈ R^r
//! delta_c(v) = Σ_{(c, p, quad, lin)} (quad * v_p^2 + lin * v_p)      (p < c)
//!            + Σ_{(c, p, q, coeff)}  coeff * v_p * v_q               (p < q < c)
//! x = T(z) = z + Q * delta(v)                                        ∈ R^d
//! ```
//!
//! Because `Q^T Q = I_r` and `D_v delta(v)` is strictly lower-triangular,
//! `det DT(z) = det(I_d + Q D_v delta(v) Q^T) = det(I_r + D_v delta(v)) = 1` everywhere,
//! so `log|det DT(z)| == 0` identically, `T^{-1}` is solved in closed form by forward
//! substitution, and `T` preserves Lebesgue measure on `R^d`.
//!
//! ### Formal verification (`Numenomics/pudding#183`)
//! Machine-checked in Lean 4 in **`Numenomics/pudding#183`**
//! (`lean/src/Cascade/Transforms/ShearTransport.lean`, namespace
//! `Cascade.Transforms.ShearTransport`):
//! - `TriangularQuadLinearShear.det_fderiv_apply`: `(fderiv ℝ sh.apply z).det = 1`
//! - `TriangularQuadLinearShear.log_abs_det_fderiv_apply`: `Real.log |(fderiv ℝ sh.apply z).det| = 0`
//! - `TriangularQuadLinearShear.apply_inverse` / `TriangularQuadLinearShear.inverse_apply`
//! - `TriangularQuadLinearShear.measurePreserving_apply` / `TriangularQuadLinearShear.measurePreserving_inverse`
//! - `QuadraticShear.log_abs_det_fderiv` / `QuadraticShear.measurePreserving_apply`
//! - `bridge_in_frozen_transport_triShear_comp_run` / `bridge_in_frozen_transport_run_comp_triShear`
//! - `bridge_in_frozen_transport_shear_comp_run` / `bridge_in_frozen_transport_comp_shear`
//!
//! **Scope note:** `ShearTransport.lean` formally proves the standard-coordinate triangular
//! quad-linear core (`TriangularQuadLinearShear`), the origin-centered orthonormal-frame
//! diagonal-quadratic `Cascade.QuadraticShear`, and their compositions with `GroupWhitening`
//! (`run ∘ sh` and `sh ∘ run`). [`QuadraticShearTransport`] extends that core directly with a
//! translation center `center` (Lebesgue measure preserving), orthonormal frame conjugation `Q`
//! (`Q^T Q = I_r`, preserving `det(I_d + Q D_v delta(v) Q^T) = det(I_r + D_v delta(v)) = 1`),
//! and strictly lower-triangular cross-product terms (`0 <= p < q < child < r`, keeping the
//! shear correction `∂δ/∂v` strictly lower-triangular so the full map Jacobian
//! `I_d + Q (∂δ/∂v) Q^T` has determinant `det(I_r + ∂δ/∂v) = 1`). When `center = 0`,
//! `Q = I_d`, and `cross_terms` is empty, it reduces literally to `TriangularQuadLinearShear`.
//!
//! ### Black-box discovery & conservative stop rule
//! 1. **Zero-eval Gaussian pre-screen**: ordinary least squares of warmup gradients `G` on
//!    warmup positions `X` rejects any affine-score (Gaussian) target in **zero** extra target
//!    evaluations.
//! 2. **Antithetic-parity predictor/child separation**: probing `center ± w` and `center ± 2w`
//!    extracts the exact degree-3 odd score component
//!    `g_cubic(w) = (g(+2w) - g(-2w) - 2(g(+w) - g(-w))) / 12`, which cancels any local
//!    Hessian identically, vanishes identically in quadratic-ridge child coordinates `C`, and
//!    spans the predictor subspace `P` (whereas non-polynomial funnels and Student-t targets
//!    produce full-rank `k_P == d` and reject immediately).
//! 3. **Hessian-normalized exact coefficients**: solving `(-H_{CC})^{-1} H_{CP}` and
//!    `0.5 (-H_{CC})^{-1} ∂²g_C/∂v_p²` (plus cross terms `∂²g_C/(∂v_p ∂v_q)`) recovers exact
//!    global quadratic+linear shear coefficients at any expansion center `center`, for any
//!    anisotropy, stiffness, or orthogonal rotation.
//! 4. **Zero-extra-eval held-out validation gate**: because `log|det DT| == 0`, exact
//!    pulled-back `(z_i, g_{z,i})` are computed at all warmup draws with zero extra target
//!    evaluations, and the shear is accepted ONLY when held-out score nonlinearity drops by at
//!    least 35% (and roundtrip/VJP self-checks pass to machine precision).

use core::cell::RefCell;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::{self, dot};
use numenomics_ir::linalg::cholesky_f64;
use serde::{Deserialize, Serialize};

use crate::linalg;

/// Stack buffer capacity for allocation-free hot-path evaluation (`r <= 64`).
const SHEAR_STACK_CAP: usize = 64;

/// Default maximum ambient dimension for black-box quadratic shear discovery.
pub const MAX_QUADRATIC_SHEAR_DIM: usize = 48;

/// Maximum accepted input Gram error `‖Q^T Q - I‖_∞` before two-pass Modified Gram-Schmidt
/// re-orthonormalization in [`QuadraticShearTransport::from_basis`].
const INPUT_GRAM_MAX_ERR: f64 = 1e-5;

/// Strict post-orthonormalization Gram tolerance `‖Q^T Q - I‖_∞` enforced by
/// [`QuadraticShearTransport::validate`].
const STRICT_GRAM_MAX_ERR: f64 = 1e-12;

#[derive(Default)]
struct ShearScratch {
    v: Vec<f64>,
    aux: Vec<f64>,
    adj: Vec<f64>,
}

impl ShearScratch {
    /// Ensure all three thread-local scratch buffers have length at least `r`.
    #[inline]
    fn ensure_len(&mut self, r: usize) {
        if self.v.len() < r {
            self.v.resize(r, 0.0);
        }
        if self.aux.len() < r {
            self.aux.resize(r, 0.0);
        }
        if self.adj.len() < r {
            self.adj.resize(r, 0.0);
        }
    }
}

thread_local! {
    static SHEAR_SCRATCH: RefCell<ShearScratch> = RefCell::new(ShearScratch::default());
}

/// One strictly-lower-triangular quadratic+linear term corresponding to `QuadLinearTerm`
/// in **`Numenomics/pudding#183`** (`ShearTransport.lean`), contributing
/// `quad * v_parent^2 + lin * v_parent` to basis coordinate `child` (`parent < child`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuadLinearTerm {
    /// Target child basis index (`parent < child < r`).
    pub child: usize,
    /// Driving parent basis index (`parent < child`).
    pub parent: usize,
    /// Quadratic coefficient `a` multiplying `v_parent^2`.
    pub quad: f64,
    /// Linear coefficient `b` multiplying `v_parent`.
    pub lin: f64,
}

/// One strictly-lower-triangular cross-product term contributing `coeff * v_p * v_q` to
/// basis coordinate `child` (`0 <= p < q < child < r`), providing rotation invariance across
/// multi-predictor curved ridges (matching `numenomics_algo::transform::QuadraticShear`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuadCrossTerm {
    /// Target child basis index (`q < child < r`).
    pub child: usize,
    /// First predictor basis index (`p < q`).
    pub p: usize,
    /// Second predictor basis index (`p < q < child`).
    pub q: usize,
    /// Cross-product coefficient multiplying `v_p * v_q`.
    pub coeff: f64,
}

/// Conservative admission and discovery tuning for [`QuadraticShearTransport`].
#[derive(Clone, Debug, PartialEq)]
pub struct QuadraticShearConfig {
    /// Maximum target dimension for black-box discovery.
    pub max_dim: usize,
    /// Maximum predictor subspace dimension for probing cross-terms `v_p * v_q`.
    pub max_cross_predictors: usize,
    /// Minimum warmup Frobenius score nonlinearity (or `>= 2x` per-coordinate RMS nonlinearity)
    /// required to proceed past the zero-eval Gaussian pre-screen.
    pub min_warmup_frob_nonlinearity: f64,
    /// Minimum per-coordinate RMS score nonlinearity required to proceed past the zero-eval
    /// Gaussian pre-screen (detects curved ridges even alongside stiff Gaussian spectators).
    pub min_warmup_coord_nonlinearity: f64,
    /// Relative eigenvalue threshold `eig > rel_tol * lam_max` for predictor subspace `P`.
    pub odd_eig_rel_tol: f64,
    /// Relative singular-value threshold for keeping active curved child directions.
    pub child_sv_rel_tol: f64,
    /// Maximum allowed ratio `rho_after / rho_before` on held-out warmup Frobenius nonlinearity
    /// (default `0.65` => must reduce score nonlinearity by at least `35%`).
    pub max_rho_frob_ratio: f64,
    /// Maximum allowed ratio `rho_coord_after / rho_coord_before` on held-out per-coordinate
    /// RMS score nonlinearity.
    pub max_rho_coord_ratio: f64,
    /// Maximum relative roundtrip error allowed in the numerical self-check.
    pub max_roundtrip_rel_err: f64,
    /// Maximum relative VJP finite-difference error allowed in the numerical self-check.
    pub max_vjp_rel_err: f64,
    /// Deterministic Philox root seed for antithetic probe rays.
    pub seed: u64,
}

impl Default for QuadraticShearConfig {
    fn default() -> Self {
        Self {
            max_dim: MAX_QUADRATIC_SHEAR_DIM,
            max_cross_predictors: 12,
            min_warmup_frob_nonlinearity: 0.05,
            min_warmup_coord_nonlinearity: 0.12,
            odd_eig_rel_tol: 1e-6,
            child_sv_rel_tol: 1e-5,
            max_rho_frob_ratio: 0.65,
            max_rho_coord_ratio: 0.70,
            max_roundtrip_rel_err: 1e-9,
            max_vjp_rel_err: 1e-5,
            seed: 0x5153_4852, // "QSHR"
        }
    }
}

/// Diagnostics recorded during [`QuadraticShearTransport::discover_and_fit`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QuadraticShearDiagnostics {
    /// True iff all structural, numerical, and held-out nonlinearity gates passed.
    pub active: bool,
    /// Human-readable rejection reason (`None` when `active == true`).
    pub reject_reason: Option<String>,
    /// Ambient target dimension `d`.
    pub dim: usize,
    /// Total metered target gradient evaluations consumed (`0` when rejected by pre-screen).
    pub probes_used: usize,
    /// Discovered predictor subspace dimension `k_P`.
    pub n_predictors: usize,
    /// Discovered active curved child subspace dimension `r_C`.
    pub n_curved_children: usize,
    /// Number of strictly lower-triangular quadratic+linear terms retained.
    pub n_quad_lin_terms: usize,
    /// Number of strictly lower-triangular cross-product terms retained.
    pub n_cross_terms: usize,
    /// Held-out warmup Frobenius score nonlinearity before shear.
    pub rho_frob_before: f64,
    /// Held-out warmup Frobenius score nonlinearity after shear.
    pub rho_frob_after: f64,
    /// Held-out warmup per-coordinate RMS score nonlinearity before shear.
    pub rho_coord_before: f64,
    /// Held-out warmup per-coordinate RMS score nonlinearity after shear.
    pub rho_coord_after: f64,
    /// Worst relative inverse roundtrip error observed in the numerical self-check.
    pub max_roundtrip_err: f64,
    /// Worst relative VJP finite-difference error observed in the numerical self-check.
    pub max_vjp_err: f64,
}

/// Volume-preserving (`log|det DT(z)| == 0`) strictly lower-triangular quadratic+linear shear
/// transport `T: R^d -> R^d`, backed by **`Numenomics/pudding#183`** (`ShearTransport.lean`).
#[derive(Clone, Debug, PartialEq)]
pub struct QuadraticShearTransport {
    dim: usize,
    /// Reference expansion center `center ∈ R^d` (`T(center) = center`).
    center: Vec<f64>,
    /// Orthonormal basis columns `Q` (`r <= dim` unit orthogonal vectors in `R^d`).
    basis: Vec<Vec<f64>>,
    /// Strictly lower-triangular quadratic+linear terms sorted by `(child, parent)`.
    quad_lin_terms: Vec<QuadLinearTerm>,
    /// Strictly lower-triangular cross-product terms sorted by `(child, p, q)`.
    cross_terms: Vec<QuadCrossTerm>,
    /// Diagnostics captured during discovery/fitting.
    diagnostics: QuadraticShearDiagnostics,
}

/// Conservative upper bound on gradient evaluations that [`QuadraticShearTransport::discover_and_fit`]
/// may consume for dimension `d` (used for budget affordability gating).
#[must_use]
pub fn estimated_probe_evals(dim: usize) -> u64 {
    let n_rays = (dim + 4).clamp(6, 20);
    let max_cross_k = (dim / 2).min(12);
    let cross_evals = max_cross_k * max_cross_k.saturating_sub(1);
    (1 + 4 * n_rays + 2 * dim + cross_evals) as u64
}

impl QuadraticShearTransport {
    /// Construct a standard-basis strictly-lower-triangular quadratic+linear shear matching
    /// `TriangularQuadLinearShear` in **`Numenomics/pudding#183`** (`ShearTransport.lean`):
    ///
    /// `x_j = z_j + Σ_{t ∈ terms, t.child = j} (t.quad * z_{t.parent}^2 + t.lin * z_{t.parent})`
    ///
    /// # Errors
    /// Returns an error string if any term violates `parent < child < dim` or contains non-finite
    /// coefficients.
    pub fn from_triangular_quad_linear(
        dim: usize,
        terms: Vec<QuadLinearTerm>,
    ) -> Result<Self, String> {
        let mut basis = Vec::with_capacity(dim);
        for j in 0..dim {
            let mut e = vec![0.0_f64; dim];
            e[j] = 1.0;
            basis.push(e);
        }
        Self::from_basis(dim, vec![0.0; dim], basis, terms, Vec::new())
    }

    /// Construct a general orthonormal-frame strictly-lower-triangular quadratic+linear shear
    /// centered at `center`.
    ///
    /// Input frames within `‖Q^T Q - I‖_∞ <= 1e-5` are re-orthonormalized via two-pass Modified
    /// Gram-Schmidt so the stored frame satisfies `‖Q^T Q - I‖_∞ <= 1e-12`, and the
    /// rounding-floored Gram error times worst-case chained DAG linear amplification satisfies
    /// `(gram_err + d * ε_mach) * total_linear_amp <= 1e-6`, preventing near-orthogonal frames
    /// or floating-point dot-product cancellation from creating singular maps under large or
    /// chained linear shear terms.
    ///
    /// # Errors
    /// Returns an error string if dimensions mismatch, `basis` is not nearly orthonormal
    /// (`> 1e-5`) or cannot be orthonormalized to `1e-12`, any term violates strict
    /// lower-triangularity (`parent < child < r` or `p < q < child < r`), or any entry is
    /// non-finite.
    pub fn from_basis(
        dim: usize,
        center: Vec<f64>,
        mut basis: Vec<Vec<f64>>,
        mut quad_lin_terms: Vec<QuadLinearTerm>,
        mut cross_terms: Vec<QuadCrossTerm>,
    ) -> Result<Self, String> {
        let r = basis.len();
        if r > dim {
            return Err(format!("quadratic shear basis rank {r} exceeds dim {dim}"));
        }
        for (col, q) in basis.iter().enumerate() {
            if q.len() != dim {
                return Err(format!(
                    "quadratic shear basis column {col} len {} != dim {dim}",
                    q.len()
                ));
            }
            if !simd::all_finite(q) {
                return Err(format!(
                    "quadratic shear basis column {col} contains non-finite entry"
                ));
            }
        }
        // Reject grossly non-orthonormal or linearly dependent inputs rather than silently
        // rotating them, then re-orthonormalize accepted frames via two-pass Modified Gram-Schmidt.
        for i in 0..r {
            for j in i..r {
                let g = dot(&basis[i], &basis[j]);
                let expected = if i == j { 1.0 } else { 0.0 };
                if !g.is_finite() || (g - expected).abs() > INPUT_GRAM_MAX_ERR {
                    return Err(format!(
                        "quadratic shear input basis not orthonormal at ({i}, {j}): dot={g}"
                    ));
                }
            }
        }
        reorthonormalize_mgs2(&mut basis)?;

        quad_lin_terms.sort_by_key(|t| (t.child, t.parent));
        cross_terms.sort_by_key(|t| (t.child, t.p, t.q));
        let shear = Self {
            dim,
            center,
            basis,
            quad_lin_terms,
            cross_terms,
            diagnostics: QuadraticShearDiagnostics {
                active: true,
                dim,
                ..Default::default()
            },
        };
        shear.validate()?;
        Ok(shear)
    }

    /// Convert a legacy [`numenomics_algo::transform::QuadraticShear`] into a
    /// [`QuadraticShearTransport`] (centered at the origin, zero linear terms).
    ///
    /// # Errors
    /// Returns an error string if the input shear fails invariant validation.
    pub fn from_algo_shear(
        algo: &numenomics_algo::transform::QuadraticShear,
    ) -> Result<Self, String> {
        algo.validate()?;
        let dim = algo.dim;
        let r = algo.basis.len();
        let mut full_basis = Vec::with_capacity(r);
        for q in &algo.basis {
            let mut col = vec![0.0_f64; dim];
            for (&idx, &v) in algo.free_indices.iter().zip(q.iter()) {
                col[idx] = v;
            }
            full_basis.push(col);
        }
        let mut quad_lin_terms = Vec::new();
        let mut cross_terms = Vec::new();
        for &(c, p, q, coeff) in &algo.coeffs {
            if p == q {
                quad_lin_terms.push(QuadLinearTerm {
                    child: c,
                    parent: p,
                    quad: coeff,
                    lin: 0.0,
                });
            } else {
                cross_terms.push(QuadCrossTerm {
                    child: c,
                    p,
                    q,
                    coeff,
                });
            }
        }
        let mut out =
            Self::from_basis(dim, vec![0.0; dim], full_basis, quad_lin_terms, cross_terms)?;
        out.diagnostics.rho_frob_before = algo.rho_before;
        out.diagnostics.rho_frob_after = algo.rho_after;
        out.diagnostics.n_quad_lin_terms = out.quad_lin_terms.len();
        out.diagnostics.n_cross_terms = out.cross_terms.len();
        Ok(out)
    }

    /// Coordinate dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns `true` iff no non-zero shear terms are active.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.quad_lin_terms.is_empty() && self.cross_terms.is_empty()
    }

    /// Borrow the orthonormal ridge-aligned basis columns `Q`.
    #[inline]
    #[must_use]
    pub fn basis(&self) -> &[Vec<f64>] {
        &self.basis
    }

    /// Borrow the expansion center `center`.
    #[inline]
    #[must_use]
    pub fn center(&self) -> &[f64] {
        &self.center
    }

    /// Borrow the strictly lower-triangular quadratic+linear terms.
    #[inline]
    #[must_use]
    pub fn quad_lin_terms(&self) -> &[QuadLinearTerm] {
        &self.quad_lin_terms
    }

    /// Borrow the strictly lower-triangular cross-product terms.
    #[inline]
    #[must_use]
    pub fn cross_terms(&self) -> &[QuadCrossTerm] {
        &self.cross_terms
    }

    /// Borrow discovery and validation diagnostics.
    #[inline]
    #[must_use]
    pub const fn diagnostics(&self) -> &QuadraticShearDiagnostics {
        &self.diagnostics
    }

    /// Validate all structural invariants (`Q^T Q = I_r`, strict lower-triangularity,
    /// finiteness, dimension agreement).
    ///
    /// # Errors
    /// Returns a descriptive error string on the first violated invariant.
    pub fn validate(&self) -> Result<(), String> {
        let d = self.dim;
        if self.center.len() != d {
            return Err(format!(
                "quadratic shear center len {} != dim {d}",
                self.center.len()
            ));
        }
        if !simd::all_finite(&self.center) {
            return Err("quadratic shear center contains non-finite entry".to_owned());
        }
        let r = self.basis.len();
        if r > d {
            return Err(format!("quadratic shear basis rank {r} exceeds dim {d}"));
        }
        for (col, q) in self.basis.iter().enumerate() {
            if q.len() != d {
                return Err(format!(
                    "quadratic shear basis column {col} len {} != dim {d}",
                    q.len()
                ));
            }
            if !simd::all_finite(q) {
                return Err(format!(
                    "quadratic shear basis column {col} contains non-finite entry"
                ));
            }
        }
        let mut max_gram_err = 0.0_f64;
        for i in 0..r {
            for j in i..r {
                let g = dot(&self.basis[i], &self.basis[j]);
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (g - expected).abs();
                if !g.is_finite() || err > STRICT_GRAM_MAX_ERR {
                    return Err(format!(
                        "quadratic shear basis not orthonormal at ({i}, {j}): dot={g} (err={err:.2e} > {STRICT_GRAM_MAX_ERR:.0e})"
                    ));
                }
                max_gram_err = max_gram_err.max(err);
            }
        }
        let mut by_child: Vec<Vec<(usize, f64)>> = vec![Vec::new(); r];
        for t in &self.quad_lin_terms {
            if t.child >= r {
                return Err(format!(
                    "quadratic shear quad_lin child {} out of bounds for rank {r}",
                    t.child
                ));
            }
            if t.parent >= t.child {
                return Err(format!(
                    "quadratic shear quad_lin term ({}, {}) violates parent < child",
                    t.child, t.parent
                ));
            }
            if !t.quad.is_finite() || !t.lin.is_finite() {
                return Err(format!(
                    "quadratic shear quad_lin term ({}, {}) has non-finite coeff",
                    t.child, t.parent
                ));
            }
            if t.lin != 0.0 {
                by_child[t.child].push((t.parent, t.lin.abs()));
            }
        }
        // Forward-DP worst-case chained linear amplification across the DAG `0..r`, paired with
        // a floating-point dot-product rounding floor `(d as f64) * f64::EPSILON`, so cancellation
        // in `q_i · q_j` combined with multi-hop linear chains cannot yield a singular map.
        let mut amp = vec![1.0_f64; r];
        let mut total_linear_amp = 0.0_f64;
        for c in 0..r {
            for &(p, abs_lin) in &by_child[c] {
                amp[c] += abs_lin * amp[p];
            }
            if !amp[c].is_finite() {
                return Err(format!(
                    "quadratic shear chained linear amplification overflowed at basis coord {c}"
                ));
            }
            total_linear_amp += amp[c] - 1.0;
        }
        let gram_err_bound = max_gram_err + (d as f64) * f64::EPSILON;
        if !total_linear_amp.is_finite() || gram_err_bound * total_linear_amp > 1e-6 {
            return Err(format!(
                "quadratic shear gram error bound {gram_err_bound:.2e} * chained linear amplification {total_linear_amp:.2e} exceeds 1e-6"
            ));
        }
        for t in &self.cross_terms {
            if t.child >= r {
                return Err(format!(
                    "quadratic shear cross child {} out of bounds for rank {r}",
                    t.child
                ));
            }
            if t.p >= t.q || t.q >= t.child {
                return Err(format!(
                    "quadratic shear cross term ({}, {}, {}) violates p < q < child",
                    t.child, t.p, t.q
                ));
            }
            if !t.coeff.is_finite() {
                return Err(format!(
                    "quadratic shear cross term ({}, {}, {}) has non-finite coeff",
                    t.child, t.p, t.q
                ));
            }
        }
        Ok(())
    }

    /// Forward map `z -> x = T(z)` written into `x_out`, returning exact `log|det DT(z)| = 0.0`
    /// (`Numenomics/pudding#183`: `TriangularQuadLinearShear.log_abs_det_fderiv_apply = 0`).
    ///
    /// Zero heap allocations when `basis.len() <= 64`.
    pub fn forward_into(&self, z: &[f64], x_out: &mut [f64]) -> f64 {
        x_out.copy_from_slice(z);
        if self.is_identity() {
            return 0.0;
        }
        let r = self.basis.len();
        let mut eval_with = |v: &mut [f64], delta: &mut [f64]| {
            delta.fill(0.0);
            for (col, q) in self.basis.iter().enumerate() {
                let mut acc = 0.0;
                for ((&qi, &zi), &ci) in q.iter().zip(z.iter()).zip(self.center.iter()) {
                    acc += qi * (zi - ci);
                }
                v[col] = acc;
            }
            for t in &self.quad_lin_terms {
                let vp = v[t.parent];
                delta[t.child] += t.quad * vp * vp + t.lin * vp;
            }
            for t in &self.cross_terms {
                delta[t.child] += t.coeff * v[t.p] * v[t.q];
            }
            for (col, q) in self.basis.iter().enumerate() {
                let dc = delta[col];
                if dc != 0.0 {
                    simd::axpy(x_out, dc, q);
                }
            }
        };
        if r <= SHEAR_STACK_CAP {
            let mut v = [0.0_f64; SHEAR_STACK_CAP];
            let mut delta = [0.0_f64; SHEAR_STACK_CAP];
            eval_with(&mut v[..r], &mut delta[..r]);
        } else {
            SHEAR_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure_len(r);
                let ShearScratch { v, aux, .. } = &mut *sc;
                eval_with(&mut v[..r], &mut aux[..r]);
            });
        }
        0.0
    }

    /// Forward map `z -> x = T(z)` (`log|det DT(z)| == 0`).
    #[must_use]
    pub fn forward(&self, z: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0_f64; self.dim];
        let _ = self.forward_into(z, &mut x);
        x
    }

    /// Exact forward-substitution inverse `x -> z = T^{-1}(x)` written into `z_out`
    /// (`Numenomics/pudding#183`: `TriangularQuadLinearShear.inverse_apply` & `apply_inverse`).
    ///
    /// Zero heap allocations when `basis.len() <= 64`.
    pub fn inverse_into(&self, x: &[f64], z_out: &mut [f64]) {
        z_out.copy_from_slice(x);
        if self.is_identity() {
            return;
        }
        let r = self.basis.len();
        let mut eval_with = |y: &mut [f64], v: &mut [f64]| {
            for (col, q) in self.basis.iter().enumerate() {
                let mut acc = 0.0;
                for ((&qi, &xi), &ci) in q.iter().zip(x.iter()).zip(self.center.iter()) {
                    acc += qi * (xi - ci);
                }
                y[col] = acc;
            }
            v.copy_from_slice(y);
            let mut ql_idx = 0;
            let mut cr_idx = 0;
            for c in 0..r {
                let mut s = 0.0;
                while ql_idx < self.quad_lin_terms.len() && self.quad_lin_terms[ql_idx].child == c {
                    let t = self.quad_lin_terms[ql_idx];
                    let vp = v[t.parent];
                    s += t.quad * vp * vp + t.lin * vp;
                    ql_idx += 1;
                }
                while cr_idx < self.cross_terms.len() && self.cross_terms[cr_idx].child == c {
                    let t = self.cross_terms[cr_idx];
                    s += t.coeff * v[t.p] * v[t.q];
                    cr_idx += 1;
                }
                v[c] = y[c] - s;
            }
            for (col, q) in self.basis.iter().enumerate() {
                let diff = v[col] - y[col];
                if diff != 0.0 {
                    simd::axpy(z_out, diff, q);
                }
            }
        };
        if r <= SHEAR_STACK_CAP {
            let mut y = [0.0_f64; SHEAR_STACK_CAP];
            let mut v = [0.0_f64; SHEAR_STACK_CAP];
            eval_with(&mut y[..r], &mut v[..r]);
        } else {
            SHEAR_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure_len(r);
                let ShearScratch { v, aux, .. } = &mut *sc;
                eval_with(&mut aux[..r], &mut v[..r]);
            });
        }
    }

    /// Exact forward-substitution inverse `x -> z = T^{-1}(x)`
    /// (`Numenomics/pudding#183`: `TriangularQuadLinearShear.inverse_apply` & `apply_inverse`).
    #[must_use]
    pub fn inverse(&self, x: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0_f64; self.dim];
        self.inverse_into(x, &mut z);
        z
    }

    /// Exact reverse-mode pullback gradient `grad_x -> grad_z = (DT(z))^T grad_x`.
    ///
    /// Because `log|det DT(z)| == 0` identically (`Numenomics/pudding#183`:
    /// `log_abs_det_fderiv_apply`), `grad_z log|det DT(z)| == 0` and the pullback gradient
    /// equals the pure VJP `(DT(z))^T grad_x`. Zero heap allocations when `basis.len() <= 64`.
    pub fn pullback_grad_into(&self, z: &[f64], grad_x: &[f64], grad_z_out: &mut [f64]) {
        grad_z_out.copy_from_slice(grad_x);
        if self.is_identity() {
            return;
        }
        let r = self.basis.len();
        let mut eval_with = |v: &mut [f64], g_y: &mut [f64], adj_v: &mut [f64]| {
            adj_v.fill(0.0);
            for (col, q) in self.basis.iter().enumerate() {
                let mut av = 0.0;
                let mut ag = 0.0;
                for (((&qi, &zi), &ci), &gi) in q
                    .iter()
                    .zip(z.iter())
                    .zip(self.center.iter())
                    .zip(grad_x.iter())
                {
                    av += qi * (zi - ci);
                    ag += qi * gi;
                }
                v[col] = av;
                g_y[col] = ag;
            }
            for t in &self.quad_lin_terms {
                adj_v[t.parent] += g_y[t.child] * (2.0 * t.quad * v[t.parent] + t.lin);
            }
            for t in &self.cross_terms {
                let gc = t.coeff * g_y[t.child];
                adj_v[t.p] += gc * v[t.q];
                adj_v[t.q] += gc * v[t.p];
            }
            for (col, q) in self.basis.iter().enumerate() {
                let a = adj_v[col];
                if a != 0.0 {
                    simd::axpy(grad_z_out, a, q);
                }
            }
        };
        if r <= SHEAR_STACK_CAP {
            let mut v = [0.0_f64; SHEAR_STACK_CAP];
            let mut g_y = [0.0_f64; SHEAR_STACK_CAP];
            let mut adj_v = [0.0_f64; SHEAR_STACK_CAP];
            eval_with(&mut v[..r], &mut g_y[..r], &mut adj_v[..r]);
        } else {
            SHEAR_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.ensure_len(r);
                let ShearScratch { v, aux, adj } = &mut *sc;
                eval_with(&mut v[..r], &mut aux[..r], &mut adj[..r]);
            });
        }
    }

    /// Discover and fit a black-box [`QuadraticShearTransport`] from warmup `(positions, grads)`
    /// and a metered gradient oracle using default conservative admission thresholds.
    pub fn discover_and_fit(
        warmup_positions: &[Vec<f64>],
        warmup_grads: &[Vec<f64>],
        eval: &mut dyn FnMut(&[f64]) -> Option<(f64, Vec<f64>)>,
    ) -> (Option<Self>, QuadraticShearDiagnostics) {
        Self::discover_and_fit_with_config(
            warmup_positions,
            warmup_grads,
            &QuadraticShearConfig::default(),
            eval,
        )
    }

    /// Discover and fit a black-box [`QuadraticShearTransport`] with explicit configuration.
    ///
    /// Guarantees:
    /// - **Zero extra target evals on Gaussians**: warmup OLS pre-screen rejects affine-score
    ///   targets before touching `eval`.
    /// - **Zero false activation on funnels / heavy tails**: antithetic degree-3 parity rank
    ///   check (`1 <= k_P < d`), SPD child Hessian Cholesky, and held-out warmup score-linearity
    ///   gate (`>= 35%` reduction) reject non-ridge geometries conservatively.
    pub fn discover_and_fit_with_config(
        warmup_positions: &[Vec<f64>],
        warmup_grads: &[Vec<f64>],
        cfg: &QuadraticShearConfig,
        eval: &mut dyn FnMut(&[f64]) -> Option<(f64, Vec<f64>)>,
    ) -> (Option<Self>, QuadraticShearDiagnostics) {
        let mut diag = QuadraticShearDiagnostics::default();
        fn reject(
            diag: &mut QuadraticShearDiagnostics,
            reason: impl Into<String>,
        ) -> (Option<QuadraticShearTransport>, QuadraticShearDiagnostics) {
            diag.active = false;
            diag.reject_reason = Some(reason.into());
            (None, diag.clone())
        }

        let Some(first) = warmup_positions.first() else {
            return reject(&mut diag, "no warmup positions supplied");
        };
        let d = first.len();
        diag.dim = d;
        if d < 2 || d > cfg.max_dim {
            return reject(&mut diag, format!("dim {d} outside [2, {}]", cfg.max_dim));
        }
        if warmup_positions.len() != warmup_grads.len() {
            return reject(&mut diag, "warmup positions/grads length mismatch");
        }

        // Filter to finite (x, g) pairs.
        let mut xs: Vec<&[f64]> = Vec::with_capacity(warmup_positions.len());
        let mut gs: Vec<&[f64]> = Vec::with_capacity(warmup_grads.len());
        for (x, g) in warmup_positions.iter().zip(warmup_grads.iter()) {
            if x.len() == d && g.len() == d && simd::all_finite(x) && simd::all_finite(g) {
                xs.push(x.as_slice());
                gs.push(g.as_slice());
            }
        }
        let min_draws = (2 * d + 8).max(16);
        if xs.len() < min_draws {
            return reject(
                &mut diag,
                format!("fewer than {min_draws} finite warmup draws for dim {d}"),
            );
        }

        // Step 0: ZERO-EVAL held-out affine-score pre-screen on warmup draws.
        // On any Gaussian target (isotropic, correlated, rotated, or ill-conditioned), the score
        // is affine to machine precision so both metrics are ~1e-12 and we exit with 0 probes.
        let Some((rho_frob_before, rho_coord_before)) = heldout_score_nonlinearity(&xs, &gs, d)
        else {
            return reject(&mut diag, "warmup score nonlinearity check failed");
        };
        diag.rho_frob_before = rho_frob_before;
        diag.rho_coord_before = rho_coord_before;
        if rho_frob_before < cfg.min_warmup_frob_nonlinearity
            && rho_coord_before < cfg.min_warmup_coord_nonlinearity
        {
            return reject(
                &mut diag,
                format!(
                    "zero-eval pre-screen: affine score (frob={rho_frob_before:.4}, coord={rho_coord_before:.4})"
                ),
            );
        }

        // Compute warmup mean and per-coordinate scale from the tail half of warmup draws.
        let tail_start = xs.len() / 2;
        let tail_xs = &xs[tail_start..];
        let mut center = vec![0.0_f64; d];
        for x in tail_xs {
            for j in 0..d {
                center[j] += x[j];
            }
        }
        let n_tail = tail_xs.len() as f64;
        for c in &mut center {
            *c /= n_tail;
        }
        let mut std_x = vec![0.0_f64; d];
        for x in &xs {
            for j in 0..d {
                let diff = x[j] - center[j];
                std_x[j] += diff * diff;
            }
        }
        let n_all = xs.len() as f64;
        for s in &mut std_x {
            *s = (*s / n_all).sqrt().clamp(1e-3, 1e3);
        }

        let mut probes = 0_usize;
        let eval_grad = |eval: &mut dyn FnMut(&[f64]) -> Option<(f64, Vec<f64>)>,
                         x: &[f64],
                         probes: &mut usize|
         -> Option<Vec<f64>> {
            *probes += 1;
            let (_lp, g) = eval(x)?;
            (g.len() == d && simd::all_finite(&g)).then_some(g)
        };

        // Evaluate reference gradient at center (fallback to last warmup draw if outside support).
        let g0 = if let Some(g) = eval_grad(eval, &center, &mut probes) {
            g
        } else {
            center = xs[xs.len() - 1].to_vec();
            let Some(g) = eval_grad(eval, &center, &mut probes) else {
                diag.probes_used = probes;
                return reject(&mut diag, "reference center outside support");
            };
            g
        };

        // Step 1: Antithetic-parity predictor subspace discovery via exact degree-3 score rays:
        //   g_cubic(w) = (g(mu + 2w) - g(mu - 2w) - 2(g(mu + w) - g(mu - w))) / 12
        // Cancels any constant + linear Hessian term identically without knowing H_0, vanishes
        // identically in curved child coordinates C, and spans the predictor subspace P.
        let n_rays = (d + 4).clamp(6, 20);
        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0, 0);
        let mut cubic_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_rays);
        let mut x_p1 = vec![0.0_f64; d];
        let mut x_m1 = vec![0.0_f64; d];
        let mut x_p2 = vec![0.0_f64; d];
        let mut x_m2 = vec![0.0_f64; d];
        let mut ray = vec![0.0_f64; d];

        for ray_idx in 0..n_rays {
            let mut norm_sq = 0.0;
            for rj in &mut ray {
                let u = rng.normal_f64();
                *rj = u;
                norm_sq += u * u;
            }
            let inv_n = norm_sq.sqrt().max(1e-12).recip();
            // Probe at ~0.35-0.65 standard deviations along scale-adapted random directions.
            let radius = 0.35 + 0.30 * ((ray_idx as f64 + 0.5) / (n_rays as f64));
            for j in 0..d {
                ray[j] *= inv_n * radius * std_x[j];
            }

            let mut ray_scale = 1.0_f64;
            let mut got_ray = None;
            for _attempt in 0..2 {
                for j in 0..d {
                    let wj = ray_scale * ray[j];
                    x_p1[j] = center[j] + wj;
                    x_m1[j] = center[j] - wj;
                    x_p2[j] = center[j] + 2.0 * wj;
                    x_m2[j] = center[j] - 2.0 * wj;
                }
                if let (Some(gp1), Some(gm1), Some(gp2), Some(gm2)) = (
                    eval_grad(eval, &x_p1, &mut probes),
                    eval_grad(eval, &x_m1, &mut probes),
                    eval_grad(eval, &x_p2, &mut probes),
                    eval_grad(eval, &x_m2, &mut probes),
                ) {
                    got_ray = Some((gp1, gm1, gp2, gm2));
                    break;
                }
                ray_scale *= 0.5;
            }
            let Some((gp1, gm1, gp2, gm2)) = got_ray else {
                continue;
            };

            let mut g_cubic = vec![0.0_f64; d];
            let mut g_even_norm_sq = 0.0;
            let mut g_odd_norm_sq = 0.0;
            let mut g_cubic_norm_sq = 0.0;
            for j in 0..d {
                let even = 0.5 * (gp1[j] + gm1[j]) - g0[j];
                let odd1 = 0.5 * (gp1[j] - gm1[j]);
                let odd2 = 0.5 * (gp2[j] - gm2[j]);
                let cub = (odd2 - 2.0 * odd1) / 6.0;
                g_cubic[j] = cub;
                g_even_norm_sq += even * even;
                g_odd_norm_sq += odd1 * odd1;
                g_cubic_norm_sq += cub * cub;
            }
            // Early exit after 2 rays if the target looks locally affine.
            if ray_idx == 1
                && cubic_vecs.len() == 1
                && g_even_norm_sq.sqrt() <= 1e-5 * (g_odd_norm_sq.sqrt() + 1e-12)
                && g_cubic_norm_sq.sqrt() <= 1e-5 * (g_odd_norm_sq.sqrt() + 1e-12)
            {
                diag.probes_used = probes;
                return reject(&mut diag, "early ray check: locally affine score");
            }
            if g_cubic_norm_sq.is_finite() {
                cubic_vecs.push(g_cubic);
            }
        }
        diag.probes_used = probes;

        if cubic_vecs.len() < d.min(4) {
            return reject(&mut diag, "too few finite antithetic rays");
        }

        // Weighted covariance of cubic residuals `sum_m w_m g_cubic_m g_cubic_m^T`.
        let mut cov_odd = vec![0.0_f64; d * d];
        for cv in &cubic_vecs {
            let nrm = dot(cv, cv).sqrt();
            if !nrm.is_finite() || nrm <= 1e-15 {
                continue;
            }
            let w = 1.0 / (1.0 + nrm);
            for i in 0..d {
                let wi = w * cv[i];
                for j in 0..=i {
                    let val = wi * cv[j];
                    cov_odd[i * d + j] += val;
                    if i != j {
                        cov_odd[j * d + i] += val;
                    }
                }
            }
        }

        let (eig_vals, eig_vecs) = linalg::sym_eig(&cov_odd, d);
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| eig_vals[b].total_cmp(&eig_vals[a]));
        let lam_max = eig_vals[order[0]];
        if !lam_max.is_finite() || lam_max <= 1e-12 {
            return reject(&mut diag, "no cubic predictor signal in antithetic rays");
        }

        let k_p = order
            .iter()
            .take_while(|&&idx| eig_vals[idx] > cfg.odd_eig_rel_tol * lam_max)
            .count();
        diag.n_predictors = k_p;
        if k_p == 0 || k_p >= d {
            return reject(
                &mut diag,
                format!("antithetic parity rank k_P={k_p} out of (0, {d})"),
            );
        }
        let m_c = d - k_p;

        let extract_col = |col_idx: usize| -> Option<Vec<f64>> {
            let mut v = vec![0.0_f64; d];
            for i in 0..d {
                v[i] = eig_vecs[i * d + col_idx];
            }
            let nrm = dot(&v, &v).sqrt();
            if !nrm.is_finite() || nrm <= 1e-12 {
                return None;
            }
            for x in &mut v {
                *x /= nrm;
            }
            Some(v)
        };

        let mut q_p: Vec<Vec<f64>> = Vec::with_capacity(k_p);
        for &col in &order[..k_p] {
            let Some(v) = extract_col(col) else {
                return reject(&mut diag, "degenerate predictor eigenvector");
            };
            q_p.push(v);
        }
        let mut u_c: Vec<Vec<f64>> = Vec::with_capacity(m_c);
        for &col in &order[k_p..] {
            let Some(v) = extract_col(col) else {
                return reject(&mut diag, "degenerate child complement eigenvector");
            };
            u_c.push(v);
        }

        let dir_scale = |u: &[f64]| -> f64 {
            let s2: f64 = u
                .iter()
                .zip(std_x.iter())
                .map(|(&ui, &si)| (ui * si) * (ui * si))
                .sum();
            s2.sqrt().clamp(1e-3, 1e3)
        };

        // Step 2: Estimate negative child-block Hessian `P_C = -H_{CC}` on `U_C = P^\perp` via
        // central gradient differences (`2 * m_c` evals) and verify symmetry + positive definiteness.
        let mut h_cc = vec![0.0_f64; m_c * m_c];
        let mut xp = vec![0.0_f64; d];
        let mut xm = vec![0.0_f64; d];
        for j in 0..m_c {
            let h = 1e-3 * dir_scale(&u_c[j]);
            for i in 0..d {
                xp[i] = center[i] + h * u_c[j][i];
                xm[i] = center[i] - h * u_c[j][i];
            }
            let (Some(gp), Some(gm)) = (
                eval_grad(eval, &xp, &mut probes),
                eval_grad(eval, &xm, &mut probes),
            ) else {
                diag.probes_used = probes;
                return reject(&mut diag, "child Hessian probe outside support");
            };
            let inv_2h = 0.5 / h;
            for r in 0..m_c {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += u_c[r][i] * (gp[i] - gm[i]);
                }
                h_cc[r * m_c + j] = acc * inv_2h;
            }
        }
        diag.probes_used = probes;

        let mut asym_sq = 0.0;
        let mut h_norm_sq = 0.0;
        let mut p_c = vec![0.0_f64; m_c * m_c];
        for i in 0..m_c {
            for j in 0..m_c {
                let hij = h_cc[i * m_c + j];
                let hji = h_cc[j * m_c + i];
                asym_sq += (hij - hji) * (hij - hji);
                h_norm_sq += hij * hij;
                p_c[i * m_c + j] = -0.5 * (hij + hji);
            }
        }
        if !h_norm_sq.is_finite() || h_norm_sq <= 1e-24 || asym_sq.sqrt() > 0.05 * h_norm_sq.sqrt()
        {
            return reject(&mut diag, "child Hessian block asymmetric or degenerate");
        }
        let mut chol_pc = p_c;
        if cholesky_f64(&mut chol_pc, m_c).is_err() {
            return reject(&mut diag, "negative child Hessian -H_CC not SPD");
        }

        // Step 3: Probe predictor directions `q_p` (`2 * k_p` evals) to recover both:
        //   H_{CP}[:, p] = U_C^T (g(+h q_p) - g(-h q_p)) / (2 h)
        //   D2_C[:, p]   = U_C^T (g(+h q_p) + g(-h q_p) - 2 g0) / h^2
        // and solve:
        //   L_mat[:, p]  = P_C^{-1} H_{CP}[:, p]
        //   A_mat[:, p]  = 0.5 * P_C^{-1} D2_C[:, p]
        let mut h_p_steps = Vec::with_capacity(k_p);
        let mut gp_cache: Vec<Vec<f64>> = Vec::with_capacity(k_p);
        let mut gm_cache: Vec<Vec<f64>> = Vec::with_capacity(k_p);
        let mut a_mat = vec![0.0_f64; m_c * k_p]; // row-major m_c x k_p
        let mut l_mat = vec![0.0_f64; m_c * k_p]; // row-major m_c x k_p

        for p in 0..k_p {
            let h = 1e-2 * dir_scale(&q_p[p]);
            h_p_steps.push(h);
            for i in 0..d {
                xp[i] = center[i] + h * q_p[p][i];
                xm[i] = center[i] - h * q_p[p][i];
            }
            let (Some(gp), Some(gm)) = (
                eval_grad(eval, &xp, &mut probes),
                eval_grad(eval, &xm, &mut probes),
            ) else {
                diag.probes_used = probes;
                return reject(&mut diag, "predictor probe outside support");
            };
            let inv_2h = 0.5 / h;
            let inv_h2 = 1.0 / (h * h);
            let mut h_cp_col = vec![0.0_f64; m_c];
            let mut d2_c_col = vec![0.0_f64; m_c];
            for r in 0..m_c {
                let mut acc_1 = 0.0;
                let mut acc_2 = 0.0;
                for i in 0..d {
                    acc_1 += u_c[r][i] * (gp[i] - gm[i]);
                    acc_2 += u_c[r][i] * (gp[i] + gm[i] - 2.0 * g0[i]);
                }
                h_cp_col[r] = acc_1 * inv_2h;
                d2_c_col[r] = 0.5 * acc_2 * inv_h2;
            }
            linalg::chol_solve_in_place(&chol_pc, m_c, &mut h_cp_col);
            linalg::chol_solve_in_place(&chol_pc, m_c, &mut d2_c_col);
            for r in 0..m_c {
                l_mat[r * k_p + p] = h_cp_col[r];
                a_mat[r * k_p + p] = d2_c_col[r];
            }
            gp_cache.push(gp);
            gm_cache.push(gm);
        }

        // Step 4: Probe rotation-invariant cross-pairs `(p, q)` (`0 <= p < q < k_p`) when
        // `2 <= k_p <= cfg.max_cross_predictors`.
        let mut cross_pairs: Vec<(usize, usize)> = Vec::new();
        let mut x_cols: Vec<Vec<f64>> = Vec::new();
        if (2..=cfg.max_cross_predictors).contains(&k_p) {
            'cross: for p in 0..k_p {
                for q in (p + 1)..k_p {
                    let hp = h_p_steps[p];
                    let hq = h_p_steps[q];
                    for i in 0..d {
                        let step = hp * q_p[p][i] + hq * q_p[q][i];
                        xp[i] = center[i] + step;
                        xm[i] = center[i] - step;
                    }
                    let (Some(gpp), Some(gmm)) = (
                        eval_grad(eval, &xp, &mut probes),
                        eval_grad(eval, &xm, &mut probes),
                    ) else {
                        break 'cross;
                    };
                    let inv_2hphq = 0.5 / (hp * hq);
                    let mut d2_pq = vec![0.0_f64; m_c];
                    for r in 0..m_c {
                        let mut acc = 0.0;
                        for i in 0..d {
                            let d2_i = gpp[i] + gmm[i]
                                - gp_cache[p][i]
                                - gm_cache[p][i]
                                - gp_cache[q][i]
                                - gm_cache[q][i]
                                + 2.0 * g0[i];
                            acc += u_c[r][i] * d2_i;
                        }
                        d2_pq[r] = acc * inv_2hphq;
                    }
                    linalg::chol_solve_in_place(&chol_pc, m_c, &mut d2_pq);
                    cross_pairs.push((p, q));
                    x_cols.push(d2_pq);
                }
            }
        }
        diag.probes_used = probes;

        // Step 5: Isolate the active curved child subspace via Gram EVD of `[A_mat, X_mat]`
        // (spectator coordinates with zero quadratic curvature are dropped completely!).
        let mut gram_c = vec![0.0_f64; m_c * m_c];
        for r1 in 0..m_c {
            for r2 in 0..=r1 {
                let mut acc = 0.0;
                for p in 0..k_p {
                    acc += a_mat[r1 * k_p + p] * a_mat[r2 * k_p + p];
                }
                for col in &x_cols {
                    acc += col[r1] * col[r2];
                }
                gram_c[r1 * m_c + r2] = acc;
                gram_c[r2 * m_c + r1] = acc;
            }
        }
        let (c_eigs, c_vecs) = linalg::sym_eig(&gram_c, m_c);
        let mut c_order: Vec<usize> = (0..m_c).collect();
        c_order.sort_by(|&a, &b| c_eigs[b].total_cmp(&c_eigs[a]));
        let c_lam_max = c_eigs[c_order[0]];
        if !c_lam_max.is_finite() || c_lam_max <= 1e-12 {
            return reject(&mut diag, "zero quadratic shear curvature in child block");
        }
        let sv_eig_tol = cfg.child_sv_rel_tol * cfg.child_sv_rel_tol * c_lam_max;
        let r_c = c_order
            .iter()
            .take_while(|&&idx| c_eigs[idx] > sv_eig_tol)
            .count();
        diag.n_curved_children = r_c;
        if r_c == 0 {
            return reject(&mut diag, "no active curved child directions");
        }

        // Build orthonormal basis `Q = [Q_P (k_p), Q_C_active (r_c)]` and project coefficients.
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k_p + r_c);
        basis.extend(q_p);
        let mut v_active: Vec<Vec<f64>> = Vec::with_capacity(r_c);
        for &col in &c_order[..r_c] {
            let mut v_col = vec![0.0_f64; m_c];
            for r in 0..m_c {
                v_col[r] = c_vecs[r * m_c + col];
            }
            let mut q_child = vec![0.0_f64; d];
            for r in 0..m_c {
                let vr = v_col[r];
                if vr != 0.0 {
                    simd::axpy(&mut q_child, vr, &u_c[r]);
                }
            }
            let qn = dot(&q_child, &q_child).sqrt();
            if !qn.is_finite() || qn <= 1e-12 {
                return reject(&mut diag, "degenerate active child basis vector");
            }
            for x in &mut q_child {
                *x /= qn;
            }
            for vr in &mut v_col {
                *vr /= qn;
            }
            basis.push(q_child);
            v_active.push(v_col);
        }

        let mut quad_lin_terms = Vec::new();
        let mut cross_terms = Vec::new();
        for (j, v_col) in v_active.iter().enumerate() {
            let child_idx = k_p + j;
            for p in 0..k_p {
                let mut quad = 0.0;
                let mut lin = 0.0;
                for r in 0..m_c {
                    quad += v_col[r] * a_mat[r * k_p + p];
                    lin += v_col[r] * l_mat[r * k_p + p];
                }
                if !quad.is_finite() || !lin.is_finite() {
                    return reject(&mut diag, "non-finite quadratic/linear shear coefficient");
                }
                if quad.abs() > 1e-10 || lin.abs() > 1e-10 {
                    quad_lin_terms.push(QuadLinearTerm {
                        child: child_idx,
                        parent: p,
                        quad,
                        lin,
                    });
                }
            }
            for (&(p, q), x_col) in cross_pairs.iter().zip(x_cols.iter()) {
                let mut coeff = 0.0;
                for r in 0..m_c {
                    coeff += v_col[r] * x_col[r];
                }
                if !coeff.is_finite() {
                    return reject(&mut diag, "non-finite cross shear coefficient");
                }
                if coeff.abs() > 1e-10 {
                    cross_terms.push(QuadCrossTerm {
                        child: child_idx,
                        p,
                        q,
                        coeff,
                    });
                }
            }
        }
        if quad_lin_terms.iter().all(|t| t.quad.abs() <= 1e-10) && cross_terms.is_empty() {
            return reject(&mut diag, "all quadratic shear terms vanished");
        }

        let Ok(mut candidate) =
            Self::from_basis(d, center.clone(), basis, quad_lin_terms, cross_terms)
        else {
            return reject(&mut diag, "candidate failed structural validation");
        };

        // Step 6: Numerical roundtrip & VJP self-check (zero target evals!).
        let mut max_rt_err = 0.0_f64;
        let check_stride = (xs.len() / 16).max(1);
        for x in xs.iter().step_by(check_stride).take(16) {
            let z = candidate.inverse(x);
            if !simd::all_finite(&z) {
                return reject(&mut diag, "non-finite inverse on warmup draw");
            }
            let x_back = candidate.forward(&z);
            let num: f64 = x
                .iter()
                .zip(x_back.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            let den = 1.0 + dot(x, x).sqrt();
            max_rt_err = max_rt_err.max(num / den);
        }
        diag.max_roundtrip_err = max_rt_err;
        if !max_rt_err.is_finite() || max_rt_err > cfg.max_roundtrip_rel_err {
            return reject(
                &mut diag,
                format!("roundtrip error {max_rt_err:.2e} exceeded threshold"),
            );
        }

        // VJP check against central FD of a linear functional `<w, T(z)>` (zero target evals).
        let z_test = candidate.inverse(xs[xs.len() - 1]);
        let g_probe: Vec<f64> = (0..d)
            .map(|i| if i % 2 == 0 { 1.0 } else { -0.7 })
            .collect();
        let mut g_vjp = vec![0.0_f64; d];
        candidate.pullback_grad_into(&z_test, &g_probe, &mut g_vjp);
        let fd_eps = 1e-6;
        let mut z_pert = z_test.clone();
        let mut x_plus = vec![0.0_f64; d];
        let mut x_minus = vec![0.0_f64; d];
        let mut max_vjp_err = 0.0_f64;
        for j in 0..d {
            z_pert[j] = z_test[j] + fd_eps;
            let _ = candidate.forward_into(&z_pert, &mut x_plus);
            z_pert[j] = z_test[j] - fd_eps;
            let _ = candidate.forward_into(&z_pert, &mut x_minus);
            z_pert[j] = z_test[j];
            let fd = (dot(&g_probe, &x_plus) - dot(&g_probe, &x_minus)) / (2.0 * fd_eps);
            let rel = (g_vjp[j] - fd).abs() / (1.0 + fd.abs());
            max_vjp_err = max_vjp_err.max(rel);
        }
        diag.max_vjp_err = max_vjp_err;
        if !max_vjp_err.is_finite() || max_vjp_err > cfg.max_vjp_rel_err {
            return reject(
                &mut diag,
                format!("VJP FD check failed: rel_err={max_vjp_err:.2e}"),
            );
        }

        // Step 7: Conservative held-out validation gate on ALL warmup draws (zero extra evals!).
        // Because `log|det DT(z)| == 0` identically, `(z_i, g_{z,i}) = (T^{-1}(x_i), DT(z_i)^T g_i)`
        // are exact pulled-back positions and gradients. Accept ONLY if held-out score nonlinearity
        // drops decisively in BOTH Frobenius norm and per-coordinate RMS.
        let mut zs_owned: Vec<Vec<f64>> = Vec::with_capacity(xs.len());
        let mut gzs_owned: Vec<Vec<f64>> = Vec::with_capacity(xs.len());
        for (x, g) in xs.iter().zip(gs.iter()) {
            let z = candidate.inverse(x);
            let mut gz = vec![0.0_f64; d];
            candidate.pullback_grad_into(&z, g, &mut gz);
            if !simd::all_finite(&z) || !simd::all_finite(&gz) {
                return reject(&mut diag, "non-finite pulled-back warmup draw/grad");
            }
            zs_owned.push(z);
            gzs_owned.push(gz);
        }
        let zs_refs: Vec<&[f64]> = zs_owned.iter().map(Vec::as_slice).collect();
        let gzs_refs: Vec<&[f64]> = gzs_owned.iter().map(Vec::as_slice).collect();
        let Some((rho_frob_after, rho_coord_after)) =
            heldout_score_nonlinearity(&zs_refs, &gzs_refs, d)
        else {
            return reject(&mut diag, "post-shear nonlinearity check failed");
        };
        diag.rho_frob_after = rho_frob_after;
        diag.rho_coord_after = rho_coord_after;

        let frob_improved = rho_frob_after <= cfg.max_rho_frob_ratio * rho_frob_before
            || (rho_frob_after < 0.02
                && rho_coord_after <= cfg.max_rho_coord_ratio * rho_coord_before);
        let coord_improved = rho_coord_after <= cfg.max_rho_coord_ratio * rho_coord_before
            || (rho_coord_after < 0.03
                && rho_frob_after <= cfg.max_rho_frob_ratio * rho_frob_before);
        if !frob_improved || !coord_improved {
            return reject(
                &mut diag,
                format!(
                    "held-out nonlinearity gate failed: frob {rho_frob_before:.4}->{rho_frob_after:.4}, coord {rho_coord_before:.4}->{rho_coord_after:.4}"
                ),
            );
        }

        diag.active = true;
        diag.reject_reason = None;
        diag.n_quad_lin_terms = candidate.quad_lin_terms.len();
        diag.n_cross_terms = candidate.cross_terms.len();
        candidate.diagnostics = diag.clone();
        (Some(candidate), diag)
    }
}

/// Two-pass Modified Gram-Schmidt re-orthonormalization.
///
/// Rejects linearly dependent or ill-conditioned frames whose residual norm collapses below
/// `1e-10`.
fn reorthonormalize_mgs2(basis: &mut [Vec<f64>]) -> Result<(), String> {
    let r = basis.len();
    for i in 0..r {
        for _pass in 0..2 {
            for j in 0..i {
                let proj = dot(&basis[j], &basis[i]);
                if !proj.is_finite() {
                    return Err(format!("non-finite Gram projection at ({j}, {i})"));
                }
                let (left, right) = basis.split_at_mut(i);
                simd::axpy(&mut right[0], -proj, &left[j]);
            }
            let nrm = dot(&basis[i], &basis[i]).sqrt();
            if !nrm.is_finite() || nrm <= 1e-10 {
                return Err(format!(
                    "quadratic shear basis column {i} is linearly dependent (residual norm={nrm:.2e})"
                ));
            }
            let inv_nrm = 1.0 / nrm;
            for v in &mut basis[i] {
                *v *= inv_nrm;
            }
        }
    }
    Ok(())
}

/// Cross-validated affine-score nonlinearity on `(xs, gs)`:
/// fits `G ≈ b + W^T (X - mean_X)` on even indices and evaluates relative residual on odd indices.
/// Returns `None` if the training design is underdetermined (`n_tr < (d + 4).max(8)`) or
/// rank-deficient / poorly conditioned (`lam_min(C_tr) <= 1e-6 * lam_max(C_tr)`), preventing
/// unobserved directions on affine (Gaussian) targets from inflating held-out residuals.
/// Otherwise returns `(rho_frob, rho_coord_rms)` in `[0, ∞)` (identically `~0` for any Gaussian).
fn heldout_score_nonlinearity(xs: &[&[f64]], gs: &[&[f64]], d: usize) -> Option<(f64, f64)> {
    let n = xs.len();
    if n < (2 * d + 8).max(16) || gs.len() != n || d == 0 {
        return None;
    }
    let mut tr_x: Vec<&[f64]> = Vec::with_capacity(n.div_ceil(2));
    let mut tr_g: Vec<&[f64]> = Vec::with_capacity(n.div_ceil(2));
    let mut te_x: Vec<&[f64]> = Vec::with_capacity(n / 2);
    let mut te_g: Vec<&[f64]> = Vec::with_capacity(n / 2);
    for i in 0..n {
        if i % 2 == 0 {
            tr_x.push(xs[i]);
            tr_g.push(gs[i]);
        } else {
            te_x.push(xs[i]);
            te_g.push(gs[i]);
        }
    }
    let n_tr = tr_x.len();
    let n_te = te_x.len();
    if n_tr < (d + 4).max(8) || n_te < 8 {
        return None;
    }

    // Center & standardize X on train split. Reject rank-deficient coordinates where the
    // training split has negligible spread.
    let mut x_mean = vec![0.0_f64; d];
    let mut g_mean = vec![0.0_f64; d];
    for (x, g) in tr_x.iter().zip(tr_g.iter()) {
        for j in 0..d {
            x_mean[j] += x[j];
            g_mean[j] += g[j];
        }
    }
    let inv_tr = 1.0 / (n_tr as f64);
    for j in 0..d {
        x_mean[j] *= inv_tr;
        g_mean[j] *= inv_tr;
    }

    let mut x_std = vec![0.0_f64; d];
    for x in &tr_x {
        for j in 0..d {
            let dj = x[j] - x_mean[j];
            x_std[j] += dj * dj;
        }
    }
    let mut max_std = 0.0_f64;
    for s in &mut x_std {
        *s = (*s * inv_tr).sqrt();
        if !s.is_finite() {
            return None;
        }
        max_std = max_std.max(*s);
    }
    if max_std <= 1e-12 || x_std.iter().any(|&s| s <= 1e-12 || s <= 1e-8 * max_std) {
        return None;
    }

    // Normal equations `U^T U W = U^T G_c` (`d x d` system). First verify that the
    // unregularized standardized training correlation matrix `C_tr = (1/n_tr) U^T U` is full-rank
    // and well-conditioned so OLS recovers every direction cleanly on any affine-score target.
    let mut xtx = vec![0.0_f64; d * d];
    let mut xtg = vec![0.0_f64; d * d]; // row-major: xtg[i * d + k] = sum_n u_{n,i} dg_{n,k}
    let mut u_row = vec![0.0_f64; d];
    for (x, g) in tr_x.iter().zip(tr_g.iter()) {
        for j in 0..d {
            u_row[j] = (x[j] - x_mean[j]) / x_std[j];
        }
        for i in 0..d {
            let ui = u_row[i];
            for j in 0..=i {
                let v = ui * u_row[j];
                xtx[i * d + j] += v;
                if i != j {
                    xtx[j * d + i] += v;
                }
            }
            for k in 0..d {
                xtg[i * d + k] += ui * (g[k] - g_mean[k]);
            }
        }
    }

    let corr_eigs = linalg::sym_eigvals(&xtx, d);
    let mut lam_min = f64::INFINITY;
    let mut lam_max = 0.0_f64;
    for &ev in &corr_eigs {
        if !ev.is_finite() {
            return None;
        }
        lam_min = lam_min.min(ev);
        lam_max = lam_max.max(ev);
    }
    if lam_max <= 1e-12 || lam_min <= 1e-6 * lam_max {
        return None;
    }

    cholesky_f64(&mut xtx, d).ok()?;
    let chol = xtx;

    // Solve for each output gradient coordinate `k = 0..d` -> `w_mat[i * d + k]`.
    let mut w_mat = vec![0.0_f64; d * d];
    let mut rhs = vec![0.0_f64; d];
    for k in 0..d {
        for i in 0..d {
            rhs[i] = xtg[i * d + k];
        }
        linalg::chol_solve_in_place(&chol, d, &mut rhs);
        for i in 0..d {
            w_mat[i * d + k] = rhs[i];
        }
    }

    // Evaluate held-out residuals on test split.
    let mut te_g_mean = vec![0.0_f64; d];
    for g in &te_g {
        for k in 0..d {
            te_g_mean[k] += g[k];
        }
    }
    let inv_te = 1.0 / (n_te as f64);
    for m in &mut te_g_mean {
        *m *= inv_te;
    }

    let mut res_sq_per_coord = vec![0.0_f64; d];
    let mut tot_sq_per_coord = vec![0.0_f64; d];
    for (x, g) in te_x.iter().zip(te_g.iter()) {
        for j in 0..d {
            u_row[j] = (x[j] - x_mean[j]) / x_std[j];
        }
        for k in 0..d {
            let mut pred = g_mean[k];
            for i in 0..d {
                pred += u_row[i] * w_mat[i * d + k];
            }
            let r = g[k] - pred;
            let c = g[k] - te_g_mean[k];
            res_sq_per_coord[k] += r * r;
            tot_sq_per_coord[k] += c * c;
        }
    }

    let tot_frob_sq: f64 = tot_sq_per_coord.iter().sum();
    let res_frob_sq: f64 = res_sq_per_coord.iter().sum();
    if !tot_frob_sq.is_finite() || !res_frob_sq.is_finite() || tot_frob_sq <= 1e-24 {
        return None;
    }
    let rho_frob = (res_frob_sq / tot_frob_sq).sqrt();

    let mut coord_ratio_sum = 0.0_f64;
    let mut active_coords = 0_usize;
    for k in 0..d {
        if tot_sq_per_coord[k] > 1e-20 {
            coord_ratio_sum += res_sq_per_coord[k] / tot_sq_per_coord[k];
            active_coords += 1;
        }
    }
    if active_coords == 0 {
        return None;
    }
    let rho_coord = (coord_ratio_sum / (active_coords as f64)).sqrt();
    if rho_frob.is_finite() && rho_coord.is_finite() {
        Some((rho_frob, rho_coord))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    /// Deterministic Haar-like orthogonal matrix built from Householder reflections.
    fn orthogonal_matrix(d: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 7, 0);
        let mut cols: Vec<Vec<f64>> = (0..d)
            .map(|j| {
                let mut e = vec![0.0_f64; d];
                e[j] = 1.0;
                e
            })
            .collect();
        for _ in 0..d {
            let mut u: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let nrm = dot(&u, &u).sqrt();
            for x in &mut u {
                *x /= nrm;
            }
            for col in &mut cols {
                let proj = 2.0 * dot(&u, col);
                for (c, &ui) in col.iter_mut().zip(u.iter()) {
                    *c -= proj * ui;
                }
            }
        }
        cols
    }

    #[test]
    fn triangular_quad_linear_exact_inverse_and_vjp_fd_parity() {
        let d = 5;
        let terms = vec![
            QuadLinearTerm {
                child: 1,
                parent: 0,
                quad: 0.75,
                lin: -1.2,
            },
            QuadLinearTerm {
                child: 2,
                parent: 0,
                quad: -0.35,
                lin: 0.4,
            },
            QuadLinearTerm {
                child: 2,
                parent: 1,
                quad: 0.5,
                lin: 0.8,
            },
            QuadLinearTerm {
                child: 4,
                parent: 2,
                quad: -0.25,
                lin: 1.5,
            },
            QuadLinearTerm {
                child: 4,
                parent: 3,
                quad: 0.9,
                lin: -0.3,
            },
        ];
        let shear = QuadraticShearTransport::from_triangular_quad_linear(d, terms)
            .expect("valid TriangularQuadLinearShear");
        let z = vec![0.7, -1.1, 0.4, -0.6, 1.3];
        let mut x = vec![0.0; d];
        let log_det = shear.forward_into(&z, &mut x);
        assert_eq!(log_det, 0.0, "unit Jacobian must have exact log_det = 0");

        let z_rt = shear.inverse(&x);
        for j in 0..d {
            assert!(
                (z_rt[j] - z[j]).abs() < 1e-12,
                "T^-1(T(z))[{j}]={} != {}",
                z_rt[j],
                z[j]
            );
        }
        let x_rt = shear.forward(&z_rt);
        for j in 0..d {
            assert!(
                (x_rt[j] - x[j]).abs() < 1e-12,
                "T(T^-1(x))[{j}]={} != {}",
                x_rt[j],
                x[j]
            );
        }

        // Exact FD parity on a non-trivial smooth scalar function `f(x) = -0.5 * sum_i (i+1) x_i^2 + sum_i sin(x_i)`.
        let f_and_grad = |p: &[f64]| -> (f64, Vec<f64>) {
            let mut val = 0.0;
            let mut g = vec![0.0; d];
            for i in 0..d {
                let w = (i + 1) as f64;
                val += -0.5 * w * p[i] * p[i] + p[i].sin();
                g[i] = -w * p[i] + p[i].cos();
            }
            (val, g)
        };
        let (_fx, gx) = f_and_grad(&x);
        let mut gz = vec![0.0; d];
        shear.pullback_grad_into(&z, &gx, &mut gz);

        let eps = 1e-6;
        for j in 0..d {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[j] += eps;
            zm[j] -= eps;
            let fp = f_and_grad(&shear.forward(&zp)).0;
            let fm = f_and_grad(&shear.forward(&zm)).0;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (gz[j] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                "VJP mismatch at coord {j}: got {} vs fd {fd}",
                gz[j]
            );
        }
    }

    #[test]
    fn discover_zero_eval_noop_on_correlated_gaussian() {
        let d = 10;
        let q = orthogonal_matrix(d, 42);
        let scales: Vec<f64> = (0..d).map(|i| 0.2 * (1.8_f64).powi(i as i32)).collect();
        let mean: Vec<f64> = (0..d).map(|i| (i as f64) * 0.5 - 2.0).collect();

        let eval_gauss = |x: &[f64]| -> (f64, Vec<f64>) {
            let mut u = vec![0.0; d];
            for k in 0..d {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += q[k][i] * (x[i] - mean[i]);
                }
                u[k] = acc;
            }
            let mut lp = 0.0;
            let mut gu = vec![0.0; d];
            for k in 0..d {
                let inv_v = 1.0 / (scales[k] * scales[k]);
                lp -= 0.5 * u[k] * u[k] * inv_v;
                gu[k] = -u[k] * inv_v;
            }
            let mut gx = vec![0.0; d];
            for k in 0..d {
                for i in 0..d {
                    gx[i] += q[k][i] * gu[k];
                }
            }
            (lp, gx)
        };

        let mut rng = Substream::new(101, PhaseDomain::Pilot, 0, 0);
        let mut xs = Vec::with_capacity(200);
        let mut gs = Vec::with_capacity(200);
        for _ in 0..200 {
            let mut x = mean.clone();
            for k in 0..d {
                let z = scales[k] * rng.normal_f64();
                for i in 0..d {
                    x[i] += q[k][i] * z;
                }
            }
            let (_lp, g) = eval_gauss(&x);
            xs.push(x);
            gs.push(g);
        }

        let mut calls = 0_usize;
        let (found, diag) = QuadraticShearTransport::discover_and_fit(&xs, &gs, &mut |x| {
            calls += 1;
            Some(eval_gauss(x))
        });
        assert!(found.is_none(), "Gaussian must never activate shear");
        assert_eq!(
            calls, 0,
            "Gaussian must be rejected with 0 target evals, used {calls}"
        );
        assert_eq!(diag.probes_used, 0);
    }

    #[test]
    fn discover_exact_rotated_10d_rosenbrock_and_reject_10d_neal_funnel() {
        let d = 10;
        let b = 25.0_f64;
        let rot = orthogonal_matrix(d, 777);

        let eval_rot_rosen = |x: &[f64]| -> (f64, Vec<f64>) {
            // y = R^T x
            let mut y = vec![0.0; d];
            for k in 0..d {
                y[k] = dot(&rot[k], x);
            }
            let mut lp = 0.0;
            let mut gy = vec![0.0; d];
            for pair in 0..(d / 2) {
                let a = y[2 * pair];
                let c = y[2 * pair + 1];
                let r1 = 1.0 - a;
                let r2 = c - a * a;
                lp -= r1 * r1 + b * r2 * r2;
                gy[2 * pair] = 2.0 * r1 + 4.0 * b * a * r2;
                gy[2 * pair + 1] = -2.0 * b * r2;
            }
            let mut gx = vec![0.0; d];
            for k in 0..d {
                simd::axpy(&mut gx, gy[k], &rot[k]);
            }
            (lp, gx)
        };

        // Generate synthetic warmup draws along the rotated 10D Rosenbrock ridge.
        let mut rng = Substream::new(202, PhaseDomain::Pilot, 0, 0);
        let mut xs = Vec::with_capacity(240);
        let mut gs = Vec::with_capacity(240);
        let s0 = (0.5_f64).sqrt();
        let s1 = (0.5 / b).sqrt();
        for _ in 0..240 {
            let mut y = vec![0.0; d];
            for pair in 0..(d / 2) {
                let a = 1.0 + s0 * rng.normal_f64();
                let c = a * a + s1 * rng.normal_f64();
                y[2 * pair] = a;
                y[2 * pair + 1] = c;
            }
            let mut x = vec![0.0; d];
            for k in 0..d {
                simd::axpy(&mut x, y[k], &rot[k]);
            }
            let (_lp, g) = eval_rot_rosen(&x);
            xs.push(x);
            gs.push(g);
        }

        let (found, diag) =
            QuadraticShearTransport::discover_and_fit(&xs, &gs, &mut |x| Some(eval_rot_rosen(x)));
        let shear = found.expect("rotated 10D Rosenbrock must activate QuadraticShearTransport");
        assert!(diag.active);
        assert_eq!(diag.n_predictors, 5);
        assert_eq!(diag.n_curved_children, 5);
        assert!(
            diag.rho_frob_after < 1e-4,
            "rotated 10D Rosenbrock should flatten nearly exactly: before={:.4}, after={:.4e}",
            diag.rho_frob_before,
            diag.rho_frob_after
        );
        assert!(diag.max_roundtrip_err < 1e-12);
        assert!(shear.validate().is_ok());

        // Now verify 10D Neal's funnel is cleanly rejected.
        let eval_funnel = |x: &[f64]| -> (f64, Vec<f64>) {
            let v = x[0];
            let inv_var = (-v).exp();
            let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            let lp = -0.5 * v * v / 9.0 - 4.5 * v - 0.5 * sq * inv_var;
            let mut g = vec![0.0; d];
            g[0] = -v / 9.0 - 4.5 + 0.5 * sq * inv_var;
            for j in 1..d {
                g[j] = -x[j] * inv_var;
            }
            (lp, g)
        };
        let mut f_xs = Vec::with_capacity(200);
        let mut f_gs = Vec::with_capacity(200);
        for _ in 0..200 {
            let v = 3.0 * rng.normal_f64();
            let sd = (0.5 * v).exp();
            let mut x = Vec::with_capacity(d);
            x.push(v);
            for _ in 1..d {
                x.push(sd * rng.normal_f64());
            }
            let (_lp, g) = eval_funnel(&x);
            f_xs.push(x);
            f_gs.push(g);
        }
        let (f_found, f_diag) =
            QuadraticShearTransport::discover_and_fit(&f_xs, &f_gs, &mut |x| Some(eval_funnel(x)));
        assert!(
            f_found.is_none(),
            "Neal's funnel must NEVER activate QuadraticShearTransport (got diag={f_diag:?})"
        );
    }

    #[test]
    fn from_basis_reorthonormalizes_nearly_orthonormal_frame_and_stays_nonsingular_under_large_lin()
    {
        // Astra P1 #1 regression: `q0 = (1, 0)`, `q1 = (2^-20, 1)`, `lin = -2^20` previously
        // passed a 1e-6 Gram tolerance and collapsed `x0 = 0` everywhere (`det = 0`).
        let eps = 2.0_f64.powi(-20);
        let lin = -(2.0_f64.powi(20));
        let shear = QuadraticShearTransport::from_basis(
            2,
            vec![0.0, 0.0],
            vec![vec![1.0, 0.0], vec![eps, 1.0]],
            vec![QuadLinearTerm {
                child: 1,
                parent: 0,
                quad: 0.25,
                lin,
            }],
            Vec::new(),
        )
        .expect("nearly orthonormal frame must be re-orthonormalized cleanly");

        // Stored basis MUST satisfy strict `‖Q^T Q - I‖_∞ <= 1e-12`.
        let q = shear.basis();
        assert!((dot(&q[0], &q[0]) - 1.0).abs() <= 1e-12);
        assert!((dot(&q[1], &q[1]) - 1.0).abs() <= 1e-12);
        assert!(dot(&q[0], &q[1]).abs() <= 1e-12);

        // Verify strict non-singularity and exact roundtrip under `lin = -2^20`.
        let z = vec![1.5, -2.3];
        let mut x = vec![0.0; 2];
        let log_det = shear.forward_into(&z, &mut x);
        assert_eq!(log_det, 0.0);
        assert!(
            (x[0] - z[0]).abs() < 1e-12,
            "x[0] must remain non-singular (got {} vs z[0]={})",
            x[0],
            z[0]
        );
        let mut z_rt = vec![0.0; 2];
        shear.inverse_into(&x, &mut z_rt);
        for j in 0..2 {
            assert!(
                (z_rt[j] - z[j]).abs() < 1e-9,
                "inverse roundtrip mismatch at {j}: {} vs {}",
                z_rt[j],
                z[j]
            );
        }
        let x_rt = shear.forward(&z_rt);
        for j in 0..2 {
            assert!(
                (x_rt[j] - x[j]).abs() <= 1e-12 * (1.0 + x[j].abs()),
                "forward roundtrip mismatch at {j}: {} vs {}",
                x_rt[j],
                x[j]
            );
        }

        // Grossly non-orthogonal or linearly dependent frames MUST be rejected.
        assert!(
            QuadraticShearTransport::from_basis(
                2,
                vec![0.0, 0.0],
                vec![vec![1.0, 0.0], vec![0.1, 1.0]],
                vec![QuadLinearTerm {
                    child: 1,
                    parent: 0,
                    quad: 0.5,
                    lin: 0.0,
                }],
                Vec::new(),
            )
            .is_err()
        );
        assert!(
            QuadraticShearTransport::from_basis(
                2,
                vec![0.0, 0.0],
                vec![vec![1.0, 0.0], vec![1.0, 0.0]],
                vec![QuadLinearTerm {
                    child: 1,
                    parent: 0,
                    quad: 0.5,
                    lin: 0.0,
                }],
                Vec::new(),
            )
            .is_err()
        );

        // Un-orthonormalized struct violating `STRICT_GRAM_MAX_ERR` MUST fail `validate()`.
        let mut bad = shear;
        bad.basis[1] = vec![eps, 1.0];
        assert!(bad.validate().is_err());

        // Astra R2 P1 #1 counterexample: 12D frame where SIMD dot product rounds Gram error to
        // 0.0 while a 2-hop linear chain (`0 -> 1 -> 2` with `L = 2^42`) amplifies `eps = 2^-84`
        // by `L^2 = 2^84` to `det = 0`. Both `from_basis` and `validate` MUST reject it.
        let d12 = 12;
        let a = 2.0_f64.powi(-28);
        let eps12 = 2.0_f64.powi(-84);
        let l_chain = 2.0_f64.powi(42);
        let mut q0 = vec![0.0_f64; d12];
        q0[0] = 1.0;
        q0[4] = a;
        q0[8] = a;
        let mut q1 = vec![0.0_f64; d12];
        q1[1] = 1.0;
        let mut q2 = vec![0.0_f64; d12];
        q2[0] = eps12;
        q2[2] = 0.5;
        q2[3] = 0.5;
        q2[4] = 0.5;
        q2[8] = -0.5;
        let chain_terms = vec![
            QuadLinearTerm {
                child: 1,
                parent: 0,
                quad: 0.0,
                lin: l_chain,
            },
            QuadLinearTerm {
                child: 2,
                parent: 1,
                quad: 0.0,
                lin: l_chain,
            },
        ];
        assert!(
            QuadraticShearTransport::from_basis(
                d12,
                vec![0.0; d12],
                vec![q0, q1, q2],
                chain_terms,
                Vec::new(),
            )
            .is_err(),
            "12D chained linear amplification counterexample must be rejected"
        );
    }

    #[test]
    fn rank_gt_64_fresh_thread_forward_inverse_and_pullback_do_not_panic() {
        // Astra P1 #2 regression: fresh thread calling `forward_into` -> `inverse_into` ->
        // `pullback_grad_into` at rank 65 (> SHEAR_STACK_CAP = 64) previously panicked when
        // `adj` was left empty because `v.len() >= r`.
        let handle = std::thread::spawn(|| {
            let d = 65;
            let mut terms = Vec::new();
            for j in 1..d {
                terms.push(QuadLinearTerm {
                    child: j,
                    parent: j - 1,
                    quad: if j % 2 == 0 { 0.02 } else { -0.015 },
                    lin: 0.05,
                });
            }
            let shear = QuadraticShearTransport::from_triangular_quad_linear(d, terms)
                .expect("valid rank-65 TriangularQuadLinearShear");
            let z: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.13).sin() * 0.5).collect();
            let mut x = vec![0.0; d];
            assert_eq!(shear.forward_into(&z, &mut x), 0.0);

            let mut z_rt = vec![0.0; d];
            shear.inverse_into(&x, &mut z_rt);
            for j in 0..d {
                assert!(
                    (z_rt[j] - z[j]).abs() < 1e-12,
                    "rank-65 inverse_into mismatch at {j}: {} vs {}",
                    z_rt[j],
                    z[j]
                );
            }

            let grad_x: Vec<f64> = x.iter().map(|&xi| -xi).collect();
            let mut grad_z = vec![0.0; d];
            shear.pullback_grad_into(&z, &grad_x, &mut grad_z);

            // Spot-check FD gradient parity on rank-65 pullback.
            let log_p = |p: &[f64]| -0.5 * dot(p, p);
            let eps = 1e-6;
            for j in [0_usize, 1, 32, 63, 64] {
                let mut zp = z.clone();
                let mut zm = z.clone();
                zp[j] += eps;
                zm[j] -= eps;
                let fd = (log_p(&shear.forward(&zp)) - log_p(&shear.forward(&zm))) / (2.0 * eps);
                assert!(
                    (grad_z[j] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                    "rank-65 pullback_grad_into mismatch at {j}: {} vs fd {fd}",
                    grad_z[j]
                );
            }
        });
        handle
            .join()
            .expect("rank-65 fresh-thread evaluation must not panic");
    }

    #[test]
    fn discover_zero_eval_on_rank_deficient_alternating_2d_gaussian() {
        // Astra P1 #3 regression: 2D standard Gaussian with alternating training `(±1, 0)` (even)
        // and held-out `(0, ±1)` (odd) must reject in the pre-screen with 0 target evaluations.
        let eval_std_gauss = |x: &[f64]| -> (f64, Vec<f64>) {
            (-0.5 * (x[0] * x[0] + x[1] * x[1]), vec![-x[0], -x[1]])
        };
        let mut xs = Vec::with_capacity(24);
        let mut gs = Vec::with_capacity(24);
        for k in 0..12 {
            let s = if k % 2 == 0 { 1.0 } else { -1.0 };
            let x_tr = vec![s, 0.0];
            let (_, g_tr) = eval_std_gauss(&x_tr);
            xs.push(x_tr);
            gs.push(g_tr);

            let x_te = vec![0.0, s];
            let (_, g_te) = eval_std_gauss(&x_te);
            xs.push(x_te);
            gs.push(g_te);
        }
        let mut calls = 0_usize;
        let (found, diag) = QuadraticShearTransport::discover_and_fit(&xs, &gs, &mut |x| {
            calls += 1;
            Some(eval_std_gauss(x))
        });
        assert!(found.is_none());
        assert_eq!(
            calls, 0,
            "rank-deficient alternating 2D Gaussian must spend 0 target evals, spent {calls}"
        );
        assert_eq!(diag.probes_used, 0);

        // Also check rotated rank-deficient 2D Gaussian: training on `(t, t)`, held-out on `(t, -t)`.
        let mut xs_rot = Vec::with_capacity(24);
        let mut gs_rot = Vec::with_capacity(24);
        for k in 0..12 {
            let t = if k % 2 == 0 { 1.0 } else { -1.0 };
            let x_tr = vec![t, t];
            let (_, g_tr) = eval_std_gauss(&x_tr);
            xs_rot.push(x_tr);
            gs_rot.push(g_tr);

            let x_te = vec![t, -t];
            let (_, g_te) = eval_std_gauss(&x_te);
            xs_rot.push(x_te);
            gs_rot.push(g_te);
        }
        let mut calls_rot = 0_usize;
        let (found_rot, diag_rot) =
            QuadraticShearTransport::discover_and_fit(&xs_rot, &gs_rot, &mut |x| {
                calls_rot += 1;
                Some(eval_std_gauss(x))
            });
        assert!(found_rot.is_none());
        assert_eq!(
            calls_rot, 0,
            "rotated rank-deficient 2D Gaussian must spend 0 target evals, spent {calls_rot}"
        );
        assert_eq!(diag_rot.probes_used, 0);
    }
}

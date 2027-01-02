//! Unit-equivariant affine whitening (`T_aff`): dense SPD, diagonal, and DPLR Woodbury operators.
//!
//! Owns [`AffineOperator`], [`AffineWhitening`], exact DPLR Woodbury inverse/log-det algebra,
//! and the Phase 1 dense (`d <= 128`) and diagonal (`d > 128`) metric whitening builders.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::{Mat, Par, Spec};
use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::simd::dot;
use numenomics_core::stats;
use serde::{Deserialize, Serialize};

use super::CountingEval;
use super::funnel::{FunnelScratch, FunnelTransform, eval_pulled_back_u_with_scratch};

// ============================================================================
// T_aff: Affine Whitening (Dense SPD for d <= 128, Diagonal for d > 128)
// ============================================================================

/// Representation of the linear whitening operator `S` in `u = shift + S w`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AffineOperator {
    /// Identity `u = w` (used when `K > 1` under the Single Coordinate Contract).
    Identity,
    /// Positive diagonal scaling `S = diag(scale)`.
    Diagonal {
        /// Positive per-coordinate scale `D^{-1/2}`.
        scale: Vec<f64>,
        /// `sum_j ln(scale_j)`.
        log_det: f64,
    },
    /// Symmetric SPD dense square-root `S = V Lambda^{-1/2} V^T` (row-major `d x d`).
    DenseSpd {
        /// Row-major `d x d` symmetric factor `S`.
        s_mat: Vec<f64>,
        /// Row-major `d x d` symmetric inverse `S^{-1}`.
        s_inv: Vec<f64>,
        /// Exact `log|det S|`.
        log_det: f64,
    },
    /// Diagonal-Plus-Low-Rank (DPLR) operator for `d > 128`:
    /// `S = D^{-1/2} [ b^{-1/2} I + V_k (Lambda_k^{-1/2} - b^{-1/2} I_k) V_k^T ]`.
    Dplr {
        /// Positive diagonal scales `d_inv_sqrt = D^{-1/2}` (length `d`).
        d_inv_sqrt: Vec<f64>,
        /// Bulk precision `b > 0`.
        bulk: f64,
        /// Retained Ritz eigenvalues `lambda_k` (length `k`).
        ritz_vals: Vec<f64>,
        /// Retained Ritz vectors `V_k` flattened row-major (`k * d`, vector `j` at `j*d..(j+1)*d`).
        ritz_vecs: Vec<f64>,
        /// Exact `k x k` Gram-corrected `log|det S|`.
        log_det: f64,
        /// Precomputed `k x k` row-major symmetric Woodbury kernel `W = M_k^{-1} Delta`,
        /// where `M_k = b^{-1/2} I_k + Delta (V_k^T V_k)` and
        /// `Delta = diag(lambda_j^{-1/2} - b^{-1/2})`.
        /// If empty (e.g., deserialized from a legacy payload), computed on demand.
        #[serde(default)]
        woodbury_k: Vec<f64>,
    },
}

/// Scaled partial-pivoting Gaussian elimination solving `A W = B` for `k x k` matrices
/// while accumulating exact `log|det A|`.
fn solve_dplr_mk_system(
    k: usize,
    a: &mut [f64],
    b: &mut [f64],
    row_scale: &mut [f64],
) -> Result<(Vec<f64>, f64), String> {
    let mut log_abs_det = 0.0_f64;
    for col in 0..k {
        let mut pivot_row = col;
        let mut best_score = 0.0_f64;
        for row in col..k {
            let entry = a[row * k + col];
            if !entry.is_finite() {
                return Err(format!(
                    "DPLR M_k elimination produced non-finite entry at ({row}, {col})"
                ));
            }
            let score = entry.abs() / row_scale[row];
            if score > best_score {
                best_score = score;
                pivot_row = row;
            }
        }
        let pivot = a[pivot_row * k + col];
        let pivot_abs = pivot.abs();
        if !pivot_abs.is_finite() || pivot_abs <= 1e-13 * row_scale[pivot_row] {
            return Err(format!(
                "DPLR Gram-corrected matrix M_k is singular or ill-conditioned at pivot {col} (|pivot|={pivot_abs:.3e})"
            ));
        }
        if pivot_row != col {
            for j in col..k {
                a.swap(col * k + j, pivot_row * k + j);
            }
            for j in 0..k {
                b.swap(col * k + j, pivot_row * k + j);
            }
            row_scale.swap(col, pivot_row);
        }
        log_abs_det += pivot_abs.ln();
        let inv_pivot = pivot.recip();
        for row in (col + 1)..k {
            let factor = a[row * k + col] * inv_pivot;
            if factor == 0.0 {
                continue;
            }
            a[row * k + col] = 0.0;
            for j in (col + 1)..k {
                a[row * k + j] -= factor * a[col * k + j];
            }
            for j in 0..k {
                b[row * k + j] -= factor * b[col * k + j];
            }
        }
    }

    let mut w = vec![0.0_f64; k * k];
    for row in (0..k).rev() {
        let inv_diag = a[row * k + row].recip();
        for rhs_col in 0..k {
            let mut sum = b[row * k + rhs_col];
            for j in (row + 1)..k {
                sum -= a[row * k + j] * w[j * k + rhs_col];
            }
            let val = sum * inv_diag;
            if !val.is_finite() {
                return Err("DPLR Woodbury matrix contains non-finite entry".to_string());
            }
            w[row * k + rhs_col] = val;
        }
    }

    // Symmetrize W = M_k^{-1} Delta (exact identity: M_k Delta = Delta M_k^T => W^T = W).
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = f64::midpoint(w[i * k + j], w[j * k + i]);
            w[i * k + j] = avg;
            w[j * k + i] = avg;
        }
    }
    if !log_abs_det.is_finite() {
        return Err("DPLR log|det M_k| is non-finite".to_string());
    }
    Ok((w, log_abs_det))
}

/// Compute the exact `k x k` symmetric Woodbury kernel `W = M_k^{-1} Delta` (row-major)
/// and `log|det M_k|` for a DPLR operator `A = beta I + V Delta V^T`, where
/// `beta = bulk^{-1/2}`, `Delta = diag(ritz_vals_j^{-1/2} - beta)`, and
/// `M_k = beta I_k + Delta (V^T V)`.
///
/// Rejects singular or ill-conditioned `M_k` so callers can cleanly fall back to diagonal.
fn compute_dplr_woodbury(
    d: usize,
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    if !bulk.is_finite() || bulk <= 0.0 {
        return Err(format!(
            "DPLR bulk precision must be finite and > 0, got {bulk}"
        ));
    }
    let k = ritz_vals.len();
    if ritz_vecs.len() != k.saturating_mul(d) {
        return Err(format!(
            "DPLR ritz_vecs length {} does not match k * d ({} * {})",
            ritz_vecs.len(),
            k,
            d
        ));
    }
    for (j, &rv) in ritz_vals.iter().enumerate() {
        if !rv.is_finite() || rv <= 0.0 {
            return Err(format!(
                "DPLR ritz_vals[{j}] must be finite and > 0, got {rv}"
            ));
        }
    }
    if !ritz_vecs.iter().all(|v| v.is_finite()) {
        return Err("DPLR ritz_vecs contains non-finite entry".to_string());
    }
    let beta = bulk.sqrt().recip();
    if !beta.is_finite() || beta <= 0.0 {
        return Err(format!("DPLR beta = bulk^(-1/2) is invalid ({beta})"));
    }
    if k == 0 {
        return Ok((Vec::new(), 0.0));
    }

    let delta: Vec<f64> = ritz_vals
        .iter()
        .map(|&lam| lam.sqrt().recip() - beta)
        .collect();

    let mut gram = vec![0.0_f64; k * k];
    for i in 0..k {
        let vi = &ritz_vecs[i * d..(i + 1) * d];
        for j in i..k {
            let vj = &ritz_vecs[j * d..(j + 1) * d];
            let gij = dot(vi, vj);
            if !gij.is_finite() {
                return Err(format!("DPLR Gram entry ({i}, {j}) is non-finite"));
            }
            gram[i * k + j] = gij;
            gram[j * k + i] = gij;
        }
    }

    let mut a = vec![0.0_f64; k * k];
    let mut b = vec![0.0_f64; k * k];
    let mut row_scale = vec![beta; k];
    for i in 0..k {
        let mut rmax = beta;
        for j in 0..k {
            let val = delta[i] * gram[i * k + j] + if i == j { beta } else { 0.0 };
            a[i * k + j] = val;
            rmax = rmax.max(val.abs());
        }
        row_scale[i] = rmax;
        b[i * k + i] = delta[i];
    }

    solve_dplr_mk_system(k, &mut a, &mut b, &mut row_scale)
}

/// Compute `(woodbury_k, log_det)` for a full DPLR operator `S = D^{-1/2} (beta I + V Delta V^T)`.
#[allow(clippy::cast_precision_loss)]
fn compute_dplr_woodbury_and_log_det(
    d_inv_sqrt: &[f64],
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    let d = d_inv_sqrt.len();
    for (i, &di) in d_inv_sqrt.iter().enumerate() {
        if !di.is_finite() || di <= 0.0 {
            return Err(format!(
                "DPLR d_inv_sqrt[{i}] must be finite and > 0, got {di}"
            ));
        }
    }
    let (woodbury_k, log_abs_det_mk) = compute_dplr_woodbury(d, bulk, ritz_vals, ritz_vecs)?;
    let beta = bulk.sqrt().recip();
    let log_det_d: f64 = d_inv_sqrt.iter().map(|&x| x.ln()).sum();
    let k = ritz_vals.len();
    let log_det = log_det_d + ((d as f64) - (k as f64)) * beta.ln() + log_abs_det_mk;
    if !log_det.is_finite() {
        return Err(format!("DPLR log_det is non-finite ({log_det})"));
    }
    Ok((woodbury_k, log_det))
}

/// Apply the exact symmetric Woodbury inverse `A^{-1} x = b^{1/2} (x - V W V^T x)` for
/// `A = b^{-1/2} I + V Delta V^T` and `W = M_k^{-1} Delta = Delta M_k^{-T}`, writing into `out`.
///
/// Because `A` and `W` are symmetric (`A^{-T} = A^{-1}`), this single O(kd + k^2) kernel powers
/// exact `inverse_into`, `solve_linear_into`, and `solve_linear_transpose_into` even for
/// non-orthonormal `V`.
#[allow(clippy::too_many_arguments)]
fn apply_dplr_a_inv_into(
    d: usize,
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
    woodbury_k: &[f64],
    x: &[f64],
    out: &mut [f64],
    coeffs: &mut Vec<f64>,
) {
    let b_sqrt = bulk.sqrt();
    let k = ritz_vals.len();
    for (dst, &xi) in out[..d].iter_mut().zip(x[..d].iter()) {
        *dst = b_sqrt * xi;
    }
    if k == 0 {
        return;
    }

    let computed_w;
    let w_mat: Option<&[f64]> = if woodbury_k.len() == k * k {
        Some(woodbury_k)
    } else {
        computed_w = compute_dplr_woodbury(d, bulk, ritz_vals, ritz_vecs)
            .ok()
            .map(|(w, _)| w);
        computed_w.as_deref()
    };

    if let Some(w_mat) = w_mat {
        // coeffs[0..k] = t = V^T x; coeffs[k..2*k] = c = b^{1/2} * (W * t).
        coeffs.resize(2 * k, 0.0);
        for j in 0..k {
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            coeffs[j] = dot(rv, x);
        }
        for i in 0..k {
            let row = &w_mat[i * k..(i + 1) * k];
            let mut acc = 0.0;
            for j in 0..k {
                acc += row[j] * coeffs[j];
            }
            coeffs[k + i] = b_sqrt * acc;
        }
        for j in 0..k {
            let cj = coeffs[k + j];
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            for (dst, &rvi) in out[..d].iter_mut().zip(rv.iter()) {
                *dst -= cj * rvi;
            }
        }
    } else {
        // Fallback only for unvalidated degenerate DPLR structs with singular M_k.
        coeffs.resize(k, 0.0);
        for j in 0..k {
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            let delta = ritz_vals[j].sqrt() - b_sqrt;
            coeffs[j] = delta * dot(rv, x);
        }
        for j in 0..k {
            let cj = coeffs[j];
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            for (dst, &rvi) in out[..d].iter_mut().zip(rv.iter()) {
                *dst += cj * rvi;
            }
        }
    }
}

impl AffineOperator {
    /// Construct a validated [`AffineOperator::Dplr`] with exact Gram-corrected `log_det`
    /// and precomputed `k x k` Woodbury inverse kernel `woodbury_k = M_k^{-1} Delta`.
    ///
    /// # Errors
    /// Returns an error if dimensions, positivity, finiteness, or `M_k` invertibility fail.
    pub fn try_new_dplr(
        d_inv_sqrt: Vec<f64>,
        bulk: f64,
        ritz_vals: Vec<f64>,
        ritz_vecs: Vec<f64>,
    ) -> Result<Self, String> {
        let (woodbury_k, log_det) =
            compute_dplr_woodbury_and_log_det(&d_inv_sqrt, bulk, &ritz_vals, &ritz_vecs)?;
        Ok(Self::Dplr {
            d_inv_sqrt,
            bulk,
            ritz_vals,
            ritz_vecs,
            log_det,
            woodbury_k,
        })
    }
}

/// Validate a [`AffineOperator::Dplr`] payload against its exact Gram-corrected `log_det`
/// and Woodbury kernel `W = M_k^{-1} Delta`.
fn validate_dplr_operator(
    d: usize,
    d_inv_sqrt: &[f64],
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
    log_det: f64,
    woodbury_k: &[f64],
) -> Result<(), String> {
    if d_inv_sqrt.len() != d {
        return Err(format!(
            "DPLR d_inv_sqrt length {} does not match dim {d}",
            d_inv_sqrt.len()
        ));
    }
    let (w_expected, expected_log_det) =
        compute_dplr_woodbury_and_log_det(d_inv_sqrt, bulk, ritz_vals, ritz_vecs)?;
    if !log_det.is_finite() {
        return Err(format!("DPLR log_det is non-finite ({log_det})"));
    }
    let ld_tol = 1e-6 * (1.0 + expected_log_det.abs());
    if (log_det - expected_log_det).abs() > ld_tol {
        return Err(format!(
            "DPLR stored log_det ({log_det}) disagrees with exact Gram-corrected log_det ({expected_log_det})"
        ));
    }
    let k = ritz_vals.len();
    if !woodbury_k.is_empty() {
        if woodbury_k.len() != k.saturating_mul(k) {
            return Err(format!(
                "DPLR woodbury_k length {} does not match k*k ({})",
                woodbury_k.len(),
                k.saturating_mul(k)
            ));
        }
        for (idx, (&w_got, &w_ref)) in woodbury_k.iter().zip(w_expected.iter()).enumerate() {
            if !w_got.is_finite() {
                return Err(format!("DPLR woodbury_k[{idx}] is non-finite ({w_got})"));
            }
            let w_tol = 1e-6 * (1.0 + w_ref.abs());
            if (w_got - w_ref).abs() > w_tol {
                return Err(format!(
                    "DPLR woodbury_k[{idx}] ({w_got}) disagrees with exact M_k^(-1) Delta ({w_ref})"
                ));
            }
        }
    }
    Ok(())
}

/// Global affine whitening transform `T_aff(w) = shift + S w`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AffineWhitening {
    /// Ambient dimension `d`.
    pub dim: usize,
    /// Translation vector `mu_1` (zeros when `Identity`).
    pub shift: Vec<f64>,
    /// Linear whitening operator `S`.
    pub op: AffineOperator,
}

impl AffineWhitening {
    /// Identity affine transform.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            shift: vec![0.0; dim],
            op: AffineOperator::Identity,
        }
    }

    /// Construct a validated DPLR [`AffineWhitening`] with exact Gram-corrected `log_det`
    /// and precomputed Woodbury inverse kernel.
    ///
    /// # Errors
    /// Returns an error if dimensions, positivity, finiteness, or `M_k` invertibility fail.
    pub fn try_from_dplr(
        shift: Vec<f64>,
        d_inv_sqrt: Vec<f64>,
        bulk: f64,
        ritz_vals: Vec<f64>,
        ritz_vecs: Vec<f64>,
    ) -> Result<Self, String> {
        let dim = shift.len();
        if d_inv_sqrt.len() != dim {
            return Err(format!(
                "DPLR d_inv_sqrt length {} does not match shift length {}",
                d_inv_sqrt.len(),
                dim
            ));
        }
        if !shift.iter().all(|v| v.is_finite()) {
            return Err("DPLR shift contains non-finite entry".to_string());
        }
        let op = AffineOperator::try_new_dplr(d_inv_sqrt, bulk, ritz_vals, ritz_vecs)?;
        Ok(Self { dim, shift, op })
    }

    /// Construct a DPLR [`AffineWhitening`], falling back cleanly to diagonal `D^{-1/2}`
    /// whitening if the `k x k` Gram-corrected matrix `M_k` is singular or ill-conditioned.
    #[must_use]
    pub fn from_dplr_or_diagonal(
        shift: Vec<f64>,
        d_inv_sqrt: Vec<f64>,
        bulk: f64,
        ritz_vals: Vec<f64>,
        ritz_vecs: Vec<f64>,
    ) -> Self {
        let dim = shift.len();
        if d_inv_sqrt.len() == dim
            && shift.iter().all(|v| v.is_finite())
            && let Ok((woodbury_k, log_det)) =
                compute_dplr_woodbury_and_log_det(&d_inv_sqrt, bulk, &ritz_vals, &ritz_vecs)
        {
            return Self {
                dim,
                shift,
                op: AffineOperator::Dplr {
                    d_inv_sqrt,
                    bulk,
                    ritz_vals,
                    ritz_vecs,
                    log_det,
                    woodbury_k,
                },
            };
        }
        let diag_prec: Vec<f64> = if d_inv_sqrt.len() == dim {
            d_inv_sqrt
                .iter()
                .map(|&s| {
                    if s.is_finite() && s > 0.0 {
                        (s * s).recip()
                    } else {
                        1.0
                    }
                })
                .collect()
        } else {
            vec![1.0; dim]
        };
        build_diagonal_whitening(&shift, &diag_prec)
    }

    /// Validate dimensions, finiteness, positivity, and invertibility of this affine operator.
    ///
    /// # Errors
    /// Returns an error message describing the first violated invariant.
    pub fn validate(&self) -> Result<(), String> {
        let d = self.dim;
        if self.shift.len() != d {
            return Err(format!(
                "affine shift length {} does not match dim {d}",
                self.shift.len()
            ));
        }
        if !self.shift.iter().all(|v| v.is_finite()) {
            return Err("affine shift contains non-finite entry".to_string());
        }
        match &self.op {
            AffineOperator::Identity => Ok(()),
            AffineOperator::Diagonal { scale, log_det } => {
                if scale.len() != d {
                    return Err(format!(
                        "diagonal affine scale length {} does not match dim {d}",
                        scale.len()
                    ));
                }
                for (i, &s) in scale.iter().enumerate() {
                    if !s.is_finite() || s <= 0.0 {
                        return Err(format!(
                            "diagonal affine scale[{i}] must be finite and > 0, got {s}"
                        ));
                    }
                }
                if !log_det.is_finite() {
                    return Err(format!("diagonal affine log_det is non-finite ({log_det})"));
                }
                Ok(())
            }
            AffineOperator::DenseSpd {
                s_mat,
                s_inv,
                log_det,
            } => {
                let n2 = d.saturating_mul(d);
                if s_mat.len() != n2 || s_inv.len() != n2 {
                    return Err(format!(
                        "dense affine s_mat/s_inv lengths ({}, {}) do not match d*d ({n2})",
                        s_mat.len(),
                        s_inv.len()
                    ));
                }
                if !s_mat.iter().all(|v| v.is_finite()) || !s_inv.iter().all(|v| v.is_finite()) {
                    return Err("dense affine s_mat/s_inv contains non-finite entry".to_string());
                }
                if !log_det.is_finite() {
                    return Err(format!("dense affine log_det is non-finite ({log_det})"));
                }
                Ok(())
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                log_det,
                woodbury_k,
            } => validate_dplr_operator(
                d, d_inv_sqrt, *bulk, ritz_vals, ritz_vecs, *log_det, woodbury_k,
            ),
        }
    }

    /// Constant `log|det S|`.
    #[inline]
    #[must_use]
    pub fn log_det(&self) -> f64 {
        match &self.op {
            AffineOperator::Identity => 0.0,
            AffineOperator::Diagonal { log_det, .. }
            | AffineOperator::DenseSpd { log_det, .. }
            | AffineOperator::Dplr { log_det, .. } => *log_det,
        }
    }

    /// Returns `true` when this whitening already applies a full dense `d x d` SPD Hessian factor.
    #[inline]
    #[must_use]
    pub const fn has_dense_whitening(&self) -> bool {
        matches!(self.op, AffineOperator::DenseSpd { .. })
    }

    /// Forward map `w -> u = shift + S w` written in-place into `u_out`.
    pub fn forward_into(&self, w: &[f64], u_out: &mut [f64], coeffs: &mut Vec<f64>) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => u_out.copy_from_slice(w),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, (&sh, &sc)), &wi) in u_out[..d]
                    .iter_mut()
                    .zip(self.shift[..d].iter().zip(scale[..d].iter()))
                    .zip(w[..d].iter())
                {
                    *dst = sh + sc * wi;
                }
            }
            AffineOperator::DenseSpd { s_mat, .. } => {
                for i in 0..d {
                    let row = &s_mat[i * d..(i + 1) * d];
                    u_out[i] = self.shift[i] + dot(row, w);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                ..
            } => {
                let b_inv_sqrt = bulk.sqrt().recip();
                let k = ritz_vals.len();
                coeffs.resize(k, 0.0);
                for j in 0..k {
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    let delta = ritz_vals[j].sqrt().recip() - b_inv_sqrt;
                    coeffs[j] = delta * dot(rv, w);
                }
                for (dst, &wi) in u_out[..d].iter_mut().zip(w[..d].iter()) {
                    *dst = b_inv_sqrt * wi;
                }
                for j in 0..k {
                    let cj = coeffs[j];
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    for (dst, &rvi) in u_out[..d].iter_mut().zip(rv.iter()) {
                        *dst += cj * rvi;
                    }
                }
                for ((dst, &sh), &di) in u_out[..d]
                    .iter_mut()
                    .zip(self.shift[..d].iter())
                    .zip(d_inv_sqrt[..d].iter())
                {
                    *dst = sh + di * (*dst);
                }
            }
        }
    }

    /// Forward map `w -> u = shift + S w`.
    #[must_use]
    pub fn forward(&self, w: &[f64]) -> Vec<f64> {
        let mut u = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.forward_into(w, &mut u, &mut coeffs);
        u
    }

    /// Inverse map `u -> w = S^{-1} (u - shift)` written in-place into `w_out` with zero heap allocations.
    pub fn inverse_into(
        &self,
        u: &[f64],
        w_out: &mut [f64],
        scratch: &mut [f64],
        coeffs: &mut Vec<f64>,
    ) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => w_out.copy_from_slice(u),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, (&ui, &sh)), &sc) in w_out[..d]
                    .iter_mut()
                    .zip(u[..d].iter().zip(self.shift[..d].iter()))
                    .zip(scale[..d].iter())
                {
                    *dst = (ui - sh) / sc;
                }
            }
            AffineOperator::DenseSpd { s_inv, .. } => {
                for (dst, (&ui, &sh)) in scratch[..d]
                    .iter_mut()
                    .zip(u[..d].iter().zip(self.shift[..d].iter()))
                {
                    *dst = ui - sh;
                }
                let diff = &scratch[..d];
                for i in 0..d {
                    let row = &s_inv[i * d..(i + 1) * d];
                    w_out[i] = dot(row, diff);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                woodbury_k,
                ..
            } => {
                // y = D^{1/2} (u - shift)
                for ((dst, (&ui, &sh)), &di) in scratch[..d]
                    .iter_mut()
                    .zip(u[..d].iter().zip(self.shift[..d].iter()))
                    .zip(d_inv_sqrt[..d].iter())
                {
                    *dst = (ui - sh) / di;
                }
                // w = A^{-1} y = beta^{-1} (I - V M_k^{-1} Delta V^T) y
                apply_dplr_a_inv_into(
                    d,
                    *bulk,
                    ritz_vals,
                    ritz_vecs,
                    woodbury_k,
                    &scratch[..d],
                    w_out,
                    coeffs,
                );
            }
        }
    }

    /// Inverse map `u -> w = S^{-1} (u - shift)`.
    #[must_use]
    pub fn inverse(&self, u: &[f64]) -> Vec<f64> {
        let mut w = vec![0.0; self.dim];
        let mut scratch = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.inverse_into(u, &mut w, &mut scratch, &mut coeffs);
        w
    }

    /// Adjoint VJP `g_u -> g_w = S^T g_u` written in-place into `g_w_out`.
    pub fn vjp_into(
        &self,
        g_u: &[f64],
        g_w_out: &mut [f64],
        y_scratch: &mut [f64],
        coeffs: &mut Vec<f64>,
    ) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => g_w_out.copy_from_slice(g_u),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &sc), &gi) in g_w_out[..d]
                    .iter_mut()
                    .zip(scale[..d].iter())
                    .zip(g_u[..d].iter())
                {
                    *dst = sc * gi;
                }
            }
            AffineOperator::DenseSpd { s_mat, .. } => {
                // S is symmetric, so S^T = S.
                for i in 0..d {
                    let row = &s_mat[i * d..(i + 1) * d];
                    g_w_out[i] = dot(row, g_u);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                ..
            } => {
                // S^T g = [b^{-1/2} I + V_k (Lambda_k^{-1/2} - b^{-1/2} I_k) V_k^T] (D^{-1/2} g)
                for ((dst, &di), &gi) in y_scratch[..d]
                    .iter_mut()
                    .zip(d_inv_sqrt[..d].iter())
                    .zip(g_u[..d].iter())
                {
                    *dst = di * gi;
                }
                let y = &y_scratch[..d];
                let b_inv_sqrt = bulk.sqrt().recip();
                let k = ritz_vals.len();
                coeffs.resize(k, 0.0);
                for j in 0..k {
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    let delta = ritz_vals[j].sqrt().recip() - b_inv_sqrt;
                    coeffs[j] = delta * dot(rv, y);
                }
                for (dst, &yi) in g_w_out[..d].iter_mut().zip(y.iter()) {
                    *dst = b_inv_sqrt * yi;
                }
                for j in 0..k {
                    let cj = coeffs[j];
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    for (dst, &rvi) in g_w_out[..d].iter_mut().zip(rv.iter()) {
                        *dst += cj * rvi;
                    }
                }
            }
        }
    }

    /// Adjoint VJP `g_u -> g_w = S^T g_u`.
    #[must_use]
    pub fn vjp(&self, g_u: &[f64]) -> Vec<f64> {
        let mut g_w = vec![0.0; self.dim];
        let mut y_scratch = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.vjp_into(g_u, &mut g_w, &mut y_scratch, &mut coeffs);
        g_w
    }

    /// Apply linear factor `S * eps` without shift, written in-place into `out`.
    pub fn apply_linear_into(&self, eps: &[f64], out: &mut [f64], coeffs: &mut Vec<f64>) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => out.copy_from_slice(eps),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &sc), &ei) in out[..d]
                    .iter_mut()
                    .zip(scale[..d].iter())
                    .zip(eps[..d].iter())
                {
                    *dst = sc * ei;
                }
            }
            AffineOperator::DenseSpd { s_mat, .. } => {
                for i in 0..d {
                    let row = &s_mat[i * d..(i + 1) * d];
                    out[i] = dot(row, eps);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                ..
            } => {
                let b_inv_sqrt = bulk.sqrt().recip();
                let k = ritz_vals.len();
                coeffs.resize(k, 0.0);
                for j in 0..k {
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    let delta = ritz_vals[j].sqrt().recip() - b_inv_sqrt;
                    coeffs[j] = delta * dot(rv, eps);
                }
                for (dst, &ei) in out[..d].iter_mut().zip(eps[..d].iter()) {
                    *dst = b_inv_sqrt * ei;
                }
                for j in 0..k {
                    let cj = coeffs[j];
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    for (dst, &rvi) in out[..d].iter_mut().zip(rv.iter()) {
                        *dst += cj * rvi;
                    }
                }
                for (dst, &di) in out[..d].iter_mut().zip(d_inv_sqrt[..d].iter()) {
                    *dst *= di;
                }
            }
        }
    }

    /// Apply linear factor `S` without shift (for sampling `L * eps` in `q_0(z)`).
    #[must_use]
    pub fn apply_linear(&self, eps: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.apply_linear_into(eps, &mut out, &mut coeffs);
        out
    }

    /// Solve `S^{-1} delta` without shift, written in-place into `out`.
    pub fn solve_linear_into(
        &self,
        delta: &[f64],
        out: &mut [f64],
        y_scratch: &mut [f64],
        coeffs: &mut Vec<f64>,
    ) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => out.copy_from_slice(delta),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &di), &sc) in out[..d]
                    .iter_mut()
                    .zip(delta[..d].iter())
                    .zip(scale[..d].iter())
                {
                    *dst = di / sc;
                }
            }
            AffineOperator::DenseSpd { s_inv, .. } => {
                for i in 0..d {
                    let row = &s_inv[i * d..(i + 1) * d];
                    out[i] = dot(row, delta);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                woodbury_k,
                ..
            } => {
                // y = D^{1/2} delta
                for ((dst, &di), &inv_s) in y_scratch[..d]
                    .iter_mut()
                    .zip(delta[..d].iter())
                    .zip(d_inv_sqrt[..d].iter())
                {
                    *dst = di / inv_s;
                }
                // out = S^{-1} delta = beta^{-1} (I - V M_k^{-1} Delta V^T) y
                apply_dplr_a_inv_into(
                    d,
                    *bulk,
                    ritz_vals,
                    ritz_vecs,
                    woodbury_k,
                    &y_scratch[..d],
                    out,
                    coeffs,
                );
            }
        }
    }

    /// Solve `S^{-1} delta` without shift (for computing Mahalanobis distance in `q_0(z)`).
    #[must_use]
    pub fn solve_linear(&self, delta: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        let mut y_scratch = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.solve_linear_into(delta, &mut out, &mut y_scratch, &mut coeffs);
        out
    }

    /// Apply `S^{-T} g` without shift, written in-place into `out`.
    pub fn solve_linear_transpose_into(&self, g: &[f64], out: &mut [f64], coeffs: &mut Vec<f64>) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => out.copy_from_slice(g),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &gi), &sc) in out[..d]
                    .iter_mut()
                    .zip(g[..d].iter())
                    .zip(scale[..d].iter())
                {
                    *dst = gi / sc;
                }
            }
            AffineOperator::DenseSpd { s_inv, .. } => {
                // S^{-1} is symmetric.
                for i in 0..d {
                    let row = &s_inv[i * d..(i + 1) * d];
                    out[i] = dot(row, g);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                woodbury_k,
                ..
            } => {
                // S^{-T} g = D^{1/2} A^{-T} g = D^{1/2} beta^{-1} (I - V Delta M_k^{-T} V^T) g
                // Since M_k Delta = Delta M_k^T, Delta M_k^{-T} = M_k^{-1} Delta = W (symmetric).
                apply_dplr_a_inv_into(d, *bulk, ritz_vals, ritz_vecs, woodbury_k, g, out, coeffs);
                for (dst, &di) in out[..d].iter_mut().zip(d_inv_sqrt[..d].iter()) {
                    *dst /= di;
                }
            }
        }
    }

    /// Apply `S^{-T} g` without shift (for exact gradient `grad_z log q_0(z)`).
    #[must_use]
    pub fn solve_linear_transpose(&self, g: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.solve_linear_transpose_into(g, &mut out, &mut coeffs);
        out
    }
}

// ============================================================================
// Metric Whitening: Dense SPD (d <= 128) & Diagonal (d > 128)
// ============================================================================

/// Compute median of strictly positive finite values.
pub(super) fn median_positive(vals: &[f64]) -> Option<f64> {
    let positive = vals.iter().copied().filter(|&v| v.is_finite() && v > 0.0);
    stats::median(&mut positive.collect::<Vec<f64>>())
}

/// Symmetric lower-triangle eigendecomposition with explicit `faer::Par::Seq`
/// (never dispatching through `faer::get_global_parallelism()` inside outer Rayon loops).
pub(super) fn self_adjoint_evd_seq(mat: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let n = mat.nrows();
    if n != mat.ncols() {
        return None;
    }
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
        mat.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    let s_col = s.column_vector();
    let eigvals: Vec<f64> = (0..n).map(|i| s_col[i]).collect();
    Some((eigvals, u))
}

/// Build dense SPD affine whitening `S = V Lambda^{-1/2} V^T` for `d <= 128`.
#[allow(clippy::too_many_lines)]
pub(super) fn build_dense_whitening<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    center: &[f64],
    fallback_diag_prec: &[f64],
) -> Result<AffineWhitening, OracleError> {
    let d = center.len();
    let mut prec = Mat::zeros(d, d);
    let mut g_p = vec![0.0; d];
    let mut g_m = vec![0.0; d];
    let mut pt = center.to_vec();
    let mut f_scratch = FunnelScratch::new(funnel);
    let mut ok = true;

    for j in 0..d {
        let h = (1e-4 * center[j].abs().max(1.0)).clamp(1e-5, 1e-3);
        pt[j] = center[j] + h;
        let rp = eval_pulled_back_u_with_scratch(eval, funnel, &pt, &mut g_p, &mut f_scratch)?;
        pt[j] = center[j] - h;
        let rm = eval_pulled_back_u_with_scratch(eval, funnel, &pt, &mut g_m, &mut f_scratch)?;
        pt[j] = center[j];
        if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
            let inv_2h = 0.5 / h;
            for i in 0..d {
                prec[(i, j)] = -(g_p[i] - g_m[i]) * inv_2h;
            }
        } else {
            ok = false;
            break;
        }
    }

    if !ok {
        return Ok(build_diagonal_whitening(center, fallback_diag_prec));
    }

    // Symmetrize negative Hessian.
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = f64::midpoint(prec[(i, j)], prec[(j, i)]);
            prec[(i, j)] = avg;
            prec[(j, i)] = avg;
        }
    }

    let Some((eigvals, u_mat_owned)) = self_adjoint_evd_seq(&prec) else {
        numenomics_core::simd::vzeroupper();
        return Ok(build_diagonal_whitening(center, fallback_diag_prec));
    };
    numenomics_core::simd::vzeroupper();
    let Some(med_pos) = median_positive(&eigvals) else {
        return Ok(build_diagonal_whitening(center, fallback_diag_prec));
    };
    // Purely relative SPD floor: lambda_safe = 1e-4 * med(lambda_+).
    let lambda_safe = 1e-4 * med_pos;
    let u_mat = u_mat_owned.as_ref();

    let mut s_mat = vec![0.0; d * d];
    let mut s_inv = vec![0.0; d * d];
    let mut log_det = 0.0;
    let mut lam_inv_sqrt = vec![0.0; d];
    let mut lam_sqrt = vec![0.0; d];
    for k in 0..d {
        let lam = eigvals[k].max(lambda_safe);
        lam_inv_sqrt[k] = lam.sqrt().recip();
        lam_sqrt[k] = lam.sqrt();
        log_det -= 0.5 * lam.ln();
    }

    // Reconstruct S = U diag(lam^{-1/2}) U^T and S^{-1} = U diag(lam^{1/2}) U^T via BLAS-3 matmul
    // (Par::Seq guarantees identical SIMD reduction across 1-thread and N-thread Rayon).
    let mut u_scaled_s = Mat::zeros(d, d);
    let mut u_scaled_inv = Mat::zeros(d, d);
    for k in 0..d {
        let ls = lam_inv_sqrt[k];
        let li = lam_sqrt[k];
        for i in 0..d {
            let uik = u_mat[(i, k)];
            u_scaled_s[(i, k)] = uik * ls;
            u_scaled_inv[(i, k)] = uik * li;
        }
    }
    let mut s_faer = Mat::zeros(d, d);
    let mut s_inv_faer = Mat::zeros(d, d);
    faer::linalg::matmul::matmul(
        s_faer.as_mut(),
        faer::Accum::Replace,
        u_scaled_s.as_ref(),
        u_mat.transpose(),
        1.0,
        faer::Par::Seq,
    );
    faer::linalg::matmul::matmul(
        s_inv_faer.as_mut(),
        faer::Accum::Replace,
        u_scaled_inv.as_ref(),
        u_mat.transpose(),
        1.0,
        faer::Par::Seq,
    );
    numenomics_core::simd::vzeroupper();
    for i in 0..d {
        for j in 0..=i {
            let acc_s = f64::midpoint(s_faer[(i, j)], s_faer[(j, i)]);
            let acc_inv = f64::midpoint(s_inv_faer[(i, j)], s_inv_faer[(j, i)]);
            s_mat[i * d + j] = acc_s;
            s_mat[j * d + i] = acc_s;
            s_inv[i * d + j] = acc_inv;
            s_inv[j * d + i] = acc_inv;
        }
    }

    Ok(AffineWhitening {
        dim: d,
        shift: center.to_vec(),
        op: AffineOperator::DenseSpd {
            s_mat,
            s_inv,
            log_det,
        },
    })
}

/// Clean positive diagonal fallback `S = D^{-1/2}`.
pub(super) fn build_diagonal_whitening(center: &[f64], diag_prec: &[f64]) -> AffineWhitening {
    let d = center.len();
    let med = median_positive(diag_prec).unwrap_or(1.0);
    let lam_safe = 1e-4 * med;
    let mut scale = Vec::with_capacity(d);
    let mut log_det = 0.0;
    for &p in diag_prec {
        let safe_p = if p.is_finite() && p > 0.0 {
            p.max(lam_safe)
        } else {
            med
        };
        let sc = safe_p.sqrt().recip();
        scale.push(sc);
        log_det += sc.ln();
    }
    AffineWhitening {
        dim: d,
        shift: center.to_vec(),
        op: AffineOperator::Diagonal { scale, log_det },
    }
}

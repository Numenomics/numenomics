//! Pass 6 support bijectors: forward, inverse, log|det J|, and exact VJP.
//!
//! All v0.10.0 Tier-1 bijectors (`PositiveOrdered`, `ZeroSum` + plated, `SpdChol` square &
//! rectangular, composite `Spd` with exact Bartlett Jacobian, `UnitVector` radial-projection
//! embedding, and vector-valued `LowerExp`/`UpperNegExp`/`IntervalLogit`) match
//! `pudding/lean/src/NumenomicsPPL/BijectorsV010.lean` (`pudding@8c71b251`) 1-for-1.

use super::BoundData;
use super::priors::const_f64;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_core::simd::cholesky_packed_in_place;
use numenomics_core::special::{log_sigmoid, sigmoid, softplus};
use numenomics_model::{
    Atom, BijectorKind, DimId, ExprId, ExprKind, Literal, MapOp, VarDecl, VarId,
    expr_uses_plate_index, project_broadcast_flat_index,
};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::f64::consts::LN_2;

/// Minimum squared Euclidean norm `‖z‖₂²` accepted by the `UnitVector` radial projection
/// (`‖z‖₂ > 1e-15`), preventing division by zero or blowup near the origin.
pub(crate) const UNIT_VECTOR_MIN_NORM_SQ: f64 = 1e-30;

/// Per-element or scalar static/data support bound values.
#[derive(Debug, Clone)]
pub(super) enum BoundValues {
    Scalar(f64),
    PerElem(Vec<f64>),
}

impl BoundValues {
    #[inline]
    pub(super) const fn as_scalar(&self) -> Option<f64> {
        match self {
            Self::Scalar(v) => Some(*v),
            Self::PerElem(_) => None,
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::PerElem(v) => v[idx],
        }
    }
}

/// Typed Pass 6 bijector transform for a surviving state variable.
#[derive(Debug, Clone)]
pub(super) enum VarBijector {
    Identity,
    LowerExp(BoundValues),
    UpperNegExp(BoundValues),
    IntervalLogit(BoundValues, BoundValues),
    OrderedExp {
        rows: usize,
        dim: usize,
    },
    PositiveOrdered {
        rows: usize,
        dim: usize,
    },
    Simplex {
        rows: usize,
        dim: usize,
    },
    ZeroSum {
        rows: usize,
        dim: usize,
    },
    CholCorr {
        count: usize,
        dim: usize,
    },
    SpdChol {
        count: usize,
        rows: usize,
        cols: usize,
    },
    Spd {
        count: usize,
        dim: usize,
    },
    UnitVector {
        rows: usize,
        dim: usize,
    },
}

/// Overflow-checked strictly lower-triangular entry count `k * (k - 1) / 2`.
#[inline]
pub(crate) const fn checked_strict_lower_tri_len(k: usize) -> Option<usize> {
    if k < 2 {
        return Some(0);
    }
    let km1 = k - 1;
    if k.is_multiple_of(2) {
        (k / 2).checked_mul(km1)
    } else {
        k.checked_mul(km1 / 2)
    }
}

/// Overflow-checked lower-triangular entry count `k * (k + 1) / 2`.
#[inline]
pub(crate) const fn checked_lower_tri_len(k: usize) -> Option<usize> {
    if k.is_multiple_of(2) {
        match k.checked_add(1) {
            Some(kp1) => (k / 2).checked_mul(kp1),
            None => None,
        }
    } else {
        k.checked_mul(k / 2 + 1)
    }
}

/// Overflow-checked packed lower-triangular entry count in a `rows × cols` matrix (`cols ≤ rows`).
#[inline]
pub(crate) const fn checked_chol_cov_packed_len(rows: usize, cols: usize) -> Option<usize> {
    if cols > rows {
        return None;
    }
    match (rows.checked_mul(cols), checked_strict_lower_tri_len(cols)) {
        (Some(rc), Some(tri)) => rc.checked_sub(tri),
        _ => None,
    }
}

/// Number of unconstrained packed lower-triangular entries in an `rows × cols` matrix (`cols ≤ rows`).
#[inline]
pub(crate) const fn chol_cov_packed_len(rows: usize, cols: usize) -> usize {
    match checked_chol_cov_packed_len(rows, cols) {
        Some(len) => len,
        None => panic!("chol_cov_packed_len overflow or cols > rows"),
    }
}

impl VarBijector {
    pub(super) const fn unconstrained_len(&self, constrained_len: usize) -> usize {
        match *self {
            Self::Identity
            | Self::OrderedExp { .. }
            | Self::PositiveOrdered { .. }
            | Self::UnitVector { .. }
            | Self::LowerExp(_)
            | Self::UpperNegExp(_)
            | Self::IntervalLogit(_, _) => constrained_len,
            Self::Simplex { rows, dim } | Self::ZeroSum { rows, dim } => {
                rows * dim.saturating_sub(1)
            }
            Self::CholCorr { count, dim } => {
                let Some(tri) = checked_strict_lower_tri_len(dim) else {
                    panic!("CholCorr unconstrained_len overflow");
                };
                count * tri
            }
            Self::SpdChol { count, rows, cols } => count * chol_cov_packed_len(rows, cols),
            Self::Spd { count, dim } => {
                let Some(tri) = checked_lower_tri_len(dim) else {
                    panic!("Spd unconstrained_len overflow");
                };
                count * tri
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn forward(&self, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
        match self {
            Self::Identity => {
                x_out.copy_from_slice(u);
                Ok(0.0)
            }
            Self::LowerExp(lo) => {
                let mut log_jac = 0.0;
                for (i, (&ui, xi)) in u.iter().zip(x_out.iter_mut()).enumerate() {
                    *xi = lo.get(i) + ui.exp();
                    if !xi.is_finite() {
                        return Err("LowerExp forward overflowed".into());
                    }
                    log_jac += ui;
                }
                if !log_jac.is_finite() {
                    return Err("LowerExp forward produced non-finite log-Jacobian".into());
                }
                Ok(log_jac)
            }
            Self::UpperNegExp(hi) => {
                let mut log_jac = 0.0;
                for (i, (&ui, xi)) in u.iter().zip(x_out.iter_mut()).enumerate() {
                    *xi = hi.get(i) - ui.exp();
                    if !xi.is_finite() {
                        return Err("UpperNegExp forward overflowed".into());
                    }
                    log_jac += ui;
                }
                if !log_jac.is_finite() {
                    return Err("UpperNegExp forward produced non-finite log-Jacobian".into());
                }
                Ok(log_jac)
            }
            Self::IntervalLogit(lo, hi) => {
                let mut log_jac = 0.0;
                for (i, (&val, xi)) in u.iter().zip(x_out.iter_mut()).enumerate() {
                    let l = lo.get(i);
                    let h = hi.get(i);
                    let width = h - l;
                    if width <= 0.0 || !width.is_finite() {
                        return Err(format!(
                            "interval bijector requires hi > lo at index {i} (got lo={l}, hi={h})"
                        ));
                    }
                    // Measure from the nearer bound, so the distance to it is never absorbed.
                    *xi = if val <= 0.0 {
                        l + width * sigmoid(val)
                    } else {
                        h - width * sigmoid(-val)
                    };
                    if !xi.is_finite() {
                        return Err("IntervalLogit forward produced non-finite value".into());
                    }
                    // Exact branch-wise overflow-safe log-Jacobian (`vecIntervalLogitJac_log_abs_det`).
                    log_jac += width.ln() + log_sigmoid(val) + log_sigmoid(-val);
                }
                if !log_jac.is_finite() {
                    return Err("IntervalLogit forward produced non-finite log-Jacobian".into());
                }
                Ok(log_jac)
            }
            Self::OrderedExp { rows, dim } => {
                let mut log_jac = 0.0;
                for row in 0..*rows {
                    log_jac += ordered_forward(
                        *dim,
                        &u[row * dim..(row + 1) * dim],
                        &mut x_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(log_jac)
            }
            Self::PositiveOrdered { rows, dim } => {
                let mut log_jac = 0.0;
                for row in 0..*rows {
                    log_jac += positive_ordered_forward(
                        *dim,
                        &u[row * dim..(row + 1) * dim],
                        &mut x_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(log_jac)
            }
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                let mut log_jac = 0.0;
                for row in 0..*rows {
                    log_jac += simplex_forward(
                        *dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &mut x_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(log_jac)
            }
            Self::ZeroSum { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..*rows {
                    zero_sum_forward(
                        *dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &mut x_out[row * dim..(row + 1) * dim],
                    );
                }
                Ok(0.0)
            }
            Self::CholCorr { count, dim } => {
                let u_mat = dim * dim.saturating_sub(1) / 2;
                let c_mat = dim * dim;
                let mut log_jac = 0.0;
                for b in 0..*count {
                    log_jac += chol_corr_forward(
                        *dim,
                        &u[b * u_mat..(b + 1) * u_mat],
                        &mut x_out[b * c_mat..(b + 1) * c_mat],
                    )?;
                }
                Ok(log_jac)
            }
            Self::SpdChol { count, rows, cols } => {
                let u_mat = chol_cov_packed_len(*rows, *cols);
                let c_mat = rows * cols;
                let mut log_jac = 0.0;
                for b in 0..*count {
                    log_jac += spd_chol_forward(
                        *rows,
                        *cols,
                        &u[b * u_mat..(b + 1) * u_mat],
                        &mut x_out[b * c_mat..(b + 1) * c_mat],
                    )?;
                }
                Ok(log_jac)
            }
            Self::Spd { count, dim } => {
                let u_mat = dim * (dim + 1) / 2;
                let c_mat = dim * dim;
                let mut log_jac = 0.0;
                for b in 0..*count {
                    log_jac += spd_forward(
                        *dim,
                        &u[b * u_mat..(b + 1) * u_mat],
                        &mut x_out[b * c_mat..(b + 1) * c_mat],
                    )?;
                }
                Ok(log_jac)
            }
            Self::UnitVector { rows, dim } => {
                let mut log_pot = 0.0;
                for row in 0..*rows {
                    log_pot += unit_vector_forward(
                        *dim,
                        &u[row * dim..(row + 1) * dim],
                        &mut x_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(log_pot)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn inverse(&self, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
        match self {
            Self::Identity => {
                u_out.copy_from_slice(x);
                Ok(())
            }
            Self::LowerExp(lo) => {
                for (i, (&xi, ui)) in x.iter().zip(u_out.iter_mut()).enumerate() {
                    let l = lo.get(i);
                    let diff = xi - l;
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(format!("LowerExp inverse: value {xi} <= {l} at index {i}"));
                    }
                    *ui = diff.ln();
                }
                Ok(())
            }
            Self::UpperNegExp(hi) => {
                for (i, (&xi, ui)) in x.iter().zip(u_out.iter_mut()).enumerate() {
                    let h = hi.get(i);
                    let diff = h - xi;
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(format!(
                            "UpperNegExp inverse: value {xi} >= {h} at index {i}"
                        ));
                    }
                    *ui = diff.ln();
                }
                Ok(())
            }
            Self::IntervalLogit(lo, hi) => {
                for (i, (&xi, ui)) in x.iter().zip(u_out.iter_mut()).enumerate() {
                    let l = lo.get(i);
                    let h = hi.get(i);
                    let width = h - l;
                    if width <= 0.0 || !width.is_finite() {
                        return Err(format!(
                            "interval bijector requires hi > lo at index {i} (got lo={l}, hi={h})"
                        ));
                    }
                    if xi <= l || xi >= h || !xi.is_finite() {
                        return Err(format!(
                            "IntervalLogit inverse: value {xi} outside ({l}, {h}) at index {i}"
                        ));
                    }
                    *ui = (xi - l).ln() - (h - xi).ln();
                }
                Ok(())
            }
            Self::OrderedExp { rows, dim } => {
                for row in 0..*rows {
                    ordered_inverse(
                        *dim,
                        &x[row * dim..(row + 1) * dim],
                        &mut u_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(())
            }
            Self::PositiveOrdered { rows, dim } => {
                for row in 0..*rows {
                    positive_ordered_inverse(
                        *dim,
                        &x[row * dim..(row + 1) * dim],
                        &mut u_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(())
            }
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..*rows {
                    simplex_inverse(
                        *dim,
                        &x[row * dim..(row + 1) * dim],
                        &mut u_out[row * u_row..(row + 1) * u_row],
                    )?;
                }
                Ok(())
            }
            Self::ZeroSum { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..*rows {
                    zero_sum_inverse(
                        *dim,
                        &x[row * dim..(row + 1) * dim],
                        &mut u_out[row * u_row..(row + 1) * u_row],
                    )?;
                }
                Ok(())
            }
            Self::CholCorr { count, dim } => {
                let u_mat = dim * dim.saturating_sub(1) / 2;
                let c_mat = dim * dim;
                for b in 0..*count {
                    chol_corr_inverse(
                        *dim,
                        &x[b * c_mat..(b + 1) * c_mat],
                        &mut u_out[b * u_mat..(b + 1) * u_mat],
                    )?;
                }
                Ok(())
            }
            Self::SpdChol { count, rows, cols } => {
                let u_mat = chol_cov_packed_len(*rows, *cols);
                let c_mat = rows * cols;
                for b in 0..*count {
                    spd_chol_inverse(
                        *rows,
                        *cols,
                        &x[b * c_mat..(b + 1) * c_mat],
                        &mut u_out[b * u_mat..(b + 1) * u_mat],
                    )?;
                }
                Ok(())
            }
            Self::Spd { count, dim } => {
                let u_mat = dim * (dim + 1) / 2;
                let c_mat = dim * dim;
                for b in 0..*count {
                    spd_inverse(
                        *dim,
                        &x[b * c_mat..(b + 1) * c_mat],
                        &mut u_out[b * u_mat..(b + 1) * u_mat],
                    )?;
                }
                Ok(())
            }
            Self::UnitVector { rows, dim } => {
                for row in 0..*rows {
                    unit_vector_inverse(
                        *dim,
                        &x[row * dim..(row + 1) * dim],
                        &mut u_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Pullback `DT(u)^T grad_x + d(log|det DT(u)|)/du`.
    pub(super) fn vjp(&self, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        self.pullback(1.0, u, grad_x, grad_u_out);
    }

    /// Pure Jacobian pullback `DT(u)^T grad_x` WITHOUT adding `d(log|det DT(u)|)/du`
    /// (used in hybrid mode where `CompiledDensity` already includes Pass 6 bijector Jacobians).
    pub(super) fn vjp_no_jac(&self, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        if grad_x.iter().all(|&g| g == 0.0) {
            grad_u_out.fill(0.0);
            return;
        }
        self.pullback(0.0, u, grad_x, grad_u_out);
    }

    /// `DT(u)^T grad_x + jac * d(log|det DT(u)|)/du`.
    #[allow(clippy::too_many_lines)]
    fn pullback(&self, jac: f64, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        match self {
            Self::Identity => {
                grad_u_out.copy_from_slice(grad_x);
            }
            Self::LowerExp(_) => {
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    *gu = if gx == 0.0 { jac } else { gx * ui.exp() + jac };
                }
            }
            Self::UpperNegExp(_) => {
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    *gu = if gx == 0.0 { jac } else { -gx * ui.exp() + jac };
                }
            }
            Self::IntervalLogit(lo, hi) => {
                for (i, ((&ui, &gx), gu)) in
                    u.iter().zip(grad_x).zip(grad_u_out.iter_mut()).enumerate()
                {
                    let width = hi.get(i) - lo.get(i);
                    *gu = gx * width * sigmoid(ui) * sigmoid(-ui) + jac * (-0.5 * ui).tanh();
                }
            }
            Self::OrderedExp { rows, dim } => {
                for row in 0..*rows {
                    ordered_vjp(
                        jac,
                        *dim,
                        &u[row * dim..(row + 1) * dim],
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * dim..(row + 1) * dim],
                    );
                }
            }
            Self::PositiveOrdered { rows, dim } => {
                for row in 0..*rows {
                    positive_ordered_vjp(
                        jac,
                        *dim,
                        &u[row * dim..(row + 1) * dim],
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * dim..(row + 1) * dim],
                    );
                }
            }
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..*rows {
                    simplex_vjp(
                        jac,
                        *dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * u_row..(row + 1) * u_row],
                    );
                }
            }
            Self::ZeroSum { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..*rows {
                    zero_sum_transpose(
                        *dim,
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * u_row..(row + 1) * u_row],
                    );
                }
            }
            Self::CholCorr { count, dim } => {
                let u_mat = dim * dim.saturating_sub(1) / 2;
                let c_mat = dim * dim;
                for b in 0..*count {
                    chol_corr_vjp(
                        jac,
                        *dim,
                        &u[b * u_mat..(b + 1) * u_mat],
                        &grad_x[b * c_mat..(b + 1) * c_mat],
                        &mut grad_u_out[b * u_mat..(b + 1) * u_mat],
                    );
                }
            }
            Self::SpdChol { count, rows, cols } => {
                let u_mat = chol_cov_packed_len(*rows, *cols);
                let c_mat = rows * cols;
                for b in 0..*count {
                    spd_chol_vjp(
                        jac,
                        *rows,
                        *cols,
                        &u[b * u_mat..(b + 1) * u_mat],
                        &grad_x[b * c_mat..(b + 1) * c_mat],
                        &mut grad_u_out[b * u_mat..(b + 1) * u_mat],
                    );
                }
            }
            Self::Spd { count, dim } => {
                let u_mat = dim * (dim + 1) / 2;
                let c_mat = dim * dim;
                for b in 0..*count {
                    spd_vjp(
                        jac,
                        *dim,
                        &u[b * u_mat..(b + 1) * u_mat],
                        &grad_x[b * c_mat..(b + 1) * c_mat],
                        &mut grad_u_out[b * u_mat..(b + 1) * u_mat],
                    );
                }
            }
            Self::UnitVector { rows, dim } => {
                for row in 0..*rows {
                    unit_vector_vjp(
                        jac,
                        *dim,
                        &u[row * dim..(row + 1) * dim],
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * dim..(row + 1) * dim],
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn resolve_var_bijector(
    plan: &CompiledPlan,
    data: &BoundData,
    var: &VarDecl,
    c_len: usize,
    bij_kind: &BijectorKind,
) -> Result<VarBijector, String> {
    let var_name = var.name.as_str();
    match bij_kind {
        BijectorKind::Identity => Ok(VarBijector::Identity),
        BijectorKind::LowerExp { lower } => Ok(VarBijector::LowerExp(resolve_bound_values(
            plan, data, var, c_len, *lower,
        )?)),
        BijectorKind::UpperNegExp { upper } => Ok(VarBijector::UpperNegExp(resolve_bound_values(
            plan, data, var, c_len, *upper,
        )?)),
        BijectorKind::IntervalLogit { lower, upper } => Ok(VarBijector::IntervalLogit(
            resolve_bound_values(plan, data, var, c_len, *lower)?,
            resolve_bound_values(plan, data, var, c_len, *upper)?,
        )),
        BijectorKind::OrderedExp { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 || !c_len.is_multiple_of(dim_len) || var.ty.dims.last() != Some(dim) {
                return Err(format!(
                    "OrderedExp `{var_name}` constrained len {c_len} incompatible with trailing dim len {dim_len}"
                ));
            }
            Ok(VarBijector::OrderedExp {
                rows: c_len / dim_len,
                dim: dim_len,
            })
        }
        BijectorKind::PositiveOrdered { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 || !c_len.is_multiple_of(dim_len) || var.ty.dims.last() != Some(dim) {
                return Err(format!(
                    "PositiveOrdered `{var_name}` constrained len {c_len} incompatible with trailing dim len {dim_len}"
                ));
            }
            Ok(VarBijector::PositiveOrdered {
                rows: c_len / dim_len,
                dim: dim_len,
            })
        }
        BijectorKind::Simplex { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 || !c_len.is_multiple_of(dim_len) || var.ty.dims.last() != Some(dim) {
                return Err(format!(
                    "Simplex `{var_name}` constrained len {c_len} is not a multiple of trailing dim len {dim_len}"
                ));
            }
            Ok(VarBijector::Simplex {
                rows: c_len / dim_len,
                dim: dim_len,
            })
        }
        BijectorKind::ZeroSum { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 && c_len == 0 && var.ty.dims.last() == Some(dim) {
                return Ok(VarBijector::ZeroSum { rows: 0, dim: 0 });
            }
            if dim_len == 0 || !c_len.is_multiple_of(dim_len) || var.ty.dims.last() != Some(dim) {
                return Err(format!(
                    "ZeroSum `{var_name}` constrained len {c_len} is not a multiple of trailing dim len {dim_len}"
                ));
            }
            Ok(VarBijector::ZeroSum {
                rows: c_len / dim_len,
                dim: dim_len,
            })
        }
        BijectorKind::CholCorr { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            let mat_len = dim_len.checked_mul(dim_len).ok_or_else(|| {
                format!("CholCorr `{var_name}` matrix size {dim_len}*{dim_len} overflows usize")
            })?;
            let packed = checked_strict_lower_tri_len(dim_len).ok_or_else(|| {
                format!("CholCorr `{var_name}` packed size for dim {dim_len} overflows usize")
            })?;
            let n = var.ty.dims.len();
            if dim_len == 0
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || var.ty.dims[n - 2] != *dim
                || var.ty.dims[n - 1] != *dim
            {
                return Err(format!(
                    "CholCorr `{var_name}` constrained len {c_len} incompatible with trailing {dim_len}*{dim_len}"
                ));
            }
            let count = c_len / mat_len;
            if count.checked_mul(packed).is_none() {
                return Err(format!(
                    "CholCorr `{var_name}` unconstrained len {count}*{packed} overflows usize"
                ));
            }
            Ok(VarBijector::CholCorr {
                count,
                dim: dim_len,
            })
        }
        BijectorKind::SpdChol { rows, cols } => {
            let m = resolve_dim_len_checked(&plan.model, *rows, &data.dim_sizes)?;
            let n = resolve_dim_len_checked(&plan.model, *cols, &data.dim_sizes)?;
            let mat_len = m.checked_mul(n).ok_or_else(|| {
                format!("SpdChol `{var_name}` matrix size {m}*{n} overflows usize")
            })?;
            let nd = var.ty.dims.len();
            if m == 0
                || n == 0
                || n > m
                || !c_len.is_multiple_of(mat_len)
                || nd < 2
                || var.ty.dims[nd - 2] != *rows
                || var.ty.dims[nd - 1] != *cols
            {
                return Err(format!(
                    "SpdChol `{var_name}` requires rows >= cols >= 1 and trailing dims [{m}, {n}], got len {c_len}"
                ));
            }
            let packed = checked_chol_cov_packed_len(m, n).ok_or_else(|| {
                format!("SpdChol `{var_name}` packed size for {m}x{n} overflows usize")
            })?;
            let count = c_len / mat_len;
            if count.checked_mul(packed).is_none() {
                return Err(format!(
                    "SpdChol `{var_name}` unconstrained len {count}*{packed} overflows usize"
                ));
            }
            Ok(VarBijector::SpdChol {
                count,
                rows: m,
                cols: n,
            })
        }
        BijectorKind::Spd { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            let mat_len = dim_len.checked_mul(dim_len).ok_or_else(|| {
                format!("Spd `{var_name}` matrix size {dim_len}*{dim_len} overflows usize")
            })?;
            let packed = checked_lower_tri_len(dim_len).ok_or_else(|| {
                format!("Spd `{var_name}` packed size for dim {dim_len} overflows usize")
            })?;
            let n = var.ty.dims.len();
            if dim_len == 0
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || var.ty.dims[n - 2] != *dim
                || var.ty.dims[n - 1] != *dim
            {
                return Err(format!(
                    "Spd `{var_name}` constrained len {c_len} incompatible with trailing {dim_len}*{dim_len}"
                ));
            }
            let count = c_len / mat_len;
            if count.checked_mul(packed).is_none() {
                return Err(format!(
                    "Spd `{var_name}` unconstrained len {count}*{packed} overflows usize"
                ));
            }
            Ok(VarBijector::Spd {
                count,
                dim: dim_len,
            })
        }
        BijectorKind::UnitVector { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 || !c_len.is_multiple_of(dim_len) || var.ty.dims.last() != Some(dim) {
                return Err(format!(
                    "UnitVector `{var_name}` constrained len {c_len} incompatible with trailing dim len {dim_len}"
                ));
            }
            Ok(VarBijector::UnitVector {
                rows: c_len / dim_len,
                dim: dim_len,
            })
        }
    }
}

/// Evaluates a static or data-stage bound expression (scalar, data vector/array broadcast by
/// `DimId`, or plate-indexed data expression like `lo[m]`) into [`BoundValues`].
///
/// Returns `Err` for parameter-dependent bounds (handled by `compiled_general.forward_map`).
fn resolve_bound_values(
    plan: &CompiledPlan,
    data: &BoundData,
    var: &VarDecl,
    c_len: usize,
    expr: ExprId,
) -> Result<BoundValues, String> {
    if let Ok(v) = const_f64(plan, expr) {
        if !v.is_finite() {
            return Err("non-finite constant support bound".into());
        }
        return Ok(BoundValues::Scalar(v));
    }

    let mut dim_sizes = BTreeMap::new();
    for d in &plan.model.dims {
        dim_sizes.insert(
            d.id,
            resolve_dim_len_checked(&plan.model, d.id, &data.dim_sizes)?,
        );
    }
    for d in &plan.post_constrained.dims {
        if !dim_sizes.contains_key(&d.id)
            && let numenomics_model::Size::Static(n) = d.size
        {
            dim_sizes.insert(d.id, n);
        }
    }
    let var_shape: Vec<usize> = var.ty.dims.iter().map(|d| dim_sizes[d]).collect();
    if c_len == 0 {
        return Ok(BoundValues::PerElem(Vec::new()));
    }

    // Build a borrow-backed data cache once so evaluating plate-indexed or vectorized bounds
    // never clones length-N data vectors inside the per-element loop (O(N) total, not O(N^2)).
    let data_cache = build_bound_data_cache(plan, data, &dim_sizes)?;

    let mut out = Vec::with_capacity(c_len);
    if expr_uses_plate_index(&plan.post_constrained.exprs, expr) {
        let mut plate_indices = BTreeMap::new();
        for flat in 0..c_len {
            let coords = decode_flat_coords(flat, &var_shape);
            plate_indices.clear();
            for (&dim, &coord) in var.ty.dims.iter().zip(&coords) {
                plate_indices.entry(dim).or_insert(coord);
            }
            let tensor =
                eval_static_data_bound_tensor(plan, &data_cache, &dim_sizes, &plate_indices, expr)?;
            let val = tensor.project_elem(&var.ty.dims, &coords)?;
            if !val.is_finite() {
                return Err(format!(
                    "non-finite support bound value at element {flat} of `{}`",
                    var.name
                ));
            }
            out.push(val);
        }
    } else {
        let tensor =
            eval_static_data_bound_tensor(plan, &data_cache, &dim_sizes, &BTreeMap::new(), expr)?;
        if tensor.dims.is_empty() && tensor.data.len() == 1 {
            let v = tensor.data[0];
            if !v.is_finite() {
                return Err(format!("non-finite support bound value for `{}`", var.name));
            }
            return Ok(BoundValues::Scalar(v));
        }
        for flat in 0..c_len {
            let coords = decode_flat_coords(flat, &var_shape);
            let val = tensor.project_elem(&var.ty.dims, &coords)?;
            if !val.is_finite() {
                return Err(format!(
                    "non-finite support bound value at element {flat} of `{}`",
                    var.name
                ));
            }
            out.push(val);
        }
    }
    if out.is_empty() {
        Ok(BoundValues::PerElem(out))
    } else if out.len() == 1 || out.windows(2).all(|w| w[0].to_bits() == w[1].to_bits()) {
        Ok(BoundValues::Scalar(out[0]))
    } else {
        Ok(BoundValues::PerElem(out))
    }
}

pub(crate) fn decode_flat_coords(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; shape.len()];
    for i in (0..shape.len()).rev() {
        let s = shape[i].max(1);
        coords[i] = flat % s;
        flat /= s;
    }
    coords
}

struct CachedDataVar<'a> {
    dims: Vec<DimId>,
    shape: Vec<usize>,
    data: Cow<'a, [f64]>,
}

#[allow(clippy::cast_precision_loss)]
fn build_bound_data_cache<'a>(
    plan: &CompiledPlan,
    data: &'a BoundData,
    dim_sizes: &BTreeMap<DimId, usize>,
) -> Result<BTreeMap<VarId, CachedDataVar<'a>>, String> {
    let mut cache = BTreeMap::new();
    for dv in &plan.post_constrained.data_vars {
        let shape: Vec<usize> = dv.ty.dims.iter().map(|d| dim_sizes[d]).collect();
        let expected: usize = shape
            .iter()
            .product::<usize>()
            .max(usize::from(shape.is_empty()));
        let raw: Cow<'a, [f64]> = if let Some(v) = data.reals.get(&dv.name) {
            Cow::Borrowed(v.as_slice())
        } else if let Some(v) = data.ints.get(&dv.name) {
            Cow::Owned(v.iter().map(|&x| x as f64).collect())
        } else {
            continue;
        };
        if raw.len() != expected {
            return Err(format!(
                "data bound `{}` len {} != expected {expected}",
                dv.name,
                raw.len()
            ));
        }
        cache.insert(
            dv.id,
            CachedDataVar {
                dims: dv.ty.dims.clone(),
                shape,
                data: raw,
            },
        );
    }
    Ok(cache)
}

#[derive(Clone)]
struct DataTensor<'a> {
    dims: Vec<DimId>,
    shape: Vec<usize>,
    data: Cow<'a, [f64]>,
}

impl DataTensor<'_> {
    fn scalar(v: f64) -> Self {
        Self {
            dims: Vec::new(),
            shape: Vec::new(),
            data: Cow::Owned(vec![v]),
        }
    }

    fn project_elem(&self, var_dims: &[DimId], var_coords: &[usize]) -> Result<f64, String> {
        if self.dims.is_empty() && self.data.len() == 1 {
            return Ok(self.data[0]);
        }
        let flat = project_broadcast_flat_index(&self.dims, &self.shape, var_dims, var_coords)?;
        self.data
            .get(flat)
            .copied()
            .ok_or_else(|| format!("support bound flat index {flat} out of bounds"))
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn eval_static_data_bound_tensor<'a>(
    plan: &CompiledPlan,
    data_cache: &'a BTreeMap<VarId, CachedDataVar<'a>>,
    dim_sizes: &BTreeMap<DimId, usize>,
    plate_indices: &BTreeMap<DimId, usize>,
    expr: ExprId,
) -> Result<DataTensor<'a>, String> {
    let node = plan
        .post_constrained
        .exprs
        .get(expr)
        .ok_or_else(|| format!("missing bound expr {expr:?}"))?;
    match &node.kind {
        ExprKind::Atom { atom, .. } => match atom {
            Atom::Const(Literal::Real(v)) => Ok(DataTensor::scalar(*v)),
            Atom::Const(Literal::Int(v)) => Ok(DataTensor::scalar(*v as f64)),
            Atom::PlateIndex(d) => {
                let idx = plate_indices
                    .get(d)
                    .copied()
                    .ok_or_else(|| format!("unbound plate index {d:?} in bound"))?;
                Ok(DataTensor::scalar(idx as f64))
            }
            Atom::Ref(vid) => {
                let Some(entry) = data_cache.get(vid) else {
                    if let Some(dv) = plan
                        .post_constrained
                        .data_vars
                        .iter()
                        .find(|v| v.id == *vid)
                    {
                        return Err(format!("missing data variable `{}` in bound", dv.name));
                    }
                    return Err(format!("parameter-dependent bound references {vid:?}"));
                };
                Ok(DataTensor {
                    dims: entry.dims.clone(),
                    shape: entry.shape.clone(),
                    data: Cow::Borrowed(entry.data.as_ref()),
                })
            }
            _ => Err(format!("unsupported atom {atom:?} in static support bound")),
        },
        ExprKind::Gather {
            source,
            dim,
            axis,
            index,
        } => {
            let src =
                eval_static_data_bound_tensor(plan, data_cache, dim_sizes, plate_indices, *source)?;
            let idx_t =
                eval_static_data_bound_tensor(plan, data_cache, dim_sizes, plate_indices, *index)?;
            if !idx_t.dims.is_empty() || idx_t.data.len() != 1 {
                return Err("non-scalar gather index in static support bound".into());
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = idx_t.data[0] as usize;
            let mut seen = 0usize;
            let mut remove_pos = None;
            for (pos, &d) in src.dims.iter().enumerate() {
                if d == *dim {
                    if seen == *axis {
                        remove_pos = Some(pos);
                        break;
                    }
                    seen += 1;
                }
            }
            let pos = remove_pos
                .ok_or_else(|| format!("gather axis {axis} for dim {dim:?} not found"))?;
            let axis_len = src.shape[pos];
            if idx >= axis_len {
                return Err(format!("gather index {idx} >= axis len {axis_len}"));
            }
            let outer: usize = src.shape[..pos].iter().product();
            let inner: usize = src.shape[pos + 1..].iter().product();
            let mut out_data = Vec::with_capacity(outer * inner);
            for o in 0..outer {
                let start = (o * axis_len + idx) * inner;
                out_data.extend_from_slice(&src.data[start..start + inner]);
            }
            let mut out_dims = src.dims;
            let mut out_shape = src.shape;
            out_dims.remove(pos);
            out_shape.remove(pos);
            Ok(DataTensor {
                dims: out_dims,
                shape: out_shape,
                data: Cow::Owned(out_data),
            })
        }
        ExprKind::Map { op, args } => {
            let mut arg_tensors = Vec::with_capacity(args.len());
            for &a in args {
                arg_tensors.push(eval_static_data_bound_tensor(
                    plan,
                    data_cache,
                    dim_sizes,
                    plate_indices,
                    a,
                )?);
            }
            let dim_lists: Vec<&[DimId]> = arg_tensors.iter().map(|t| t.dims.as_slice()).collect();
            let out_dims = numenomics_model::combine_dims_nary(&dim_lists)?;
            let out_shape: Vec<usize> = out_dims.iter().map(|d| dim_sizes[d]).collect();
            let out_len: usize = out_shape
                .iter()
                .product::<usize>()
                .max(usize::from(out_shape.is_empty()));
            let mut out_data = Vec::with_capacity(out_len);
            for flat in 0..out_len {
                let coords = decode_flat_coords(flat, &out_shape);
                let mut vals = Vec::with_capacity(arg_tensors.len());
                for t in &arg_tensors {
                    vals.push(t.project_elem(&out_dims, &coords)?);
                }
                let res = match op {
                    MapOp::Neg => -vals[0],
                    MapOp::Add => vals[0] + vals[1],
                    MapOp::Sub => vals[0] - vals[1],
                    MapOp::Mul => vals[0] * vals[1],
                    MapOp::Div => vals[0] / vals[1],
                    MapOp::Exp => vals[0].exp(),
                    MapOp::Log => vals[0].ln(),
                    MapOp::Sqrt => vals[0].sqrt(),
                    MapOp::Abs => vals[0].abs(),
                    _ => {
                        return Err(format!("unsupported MapOp {op:?} in static support bound"));
                    }
                };
                out_data.push(res);
            }
            Ok(DataTensor {
                dims: out_dims,
                shape: out_shape,
                data: Cow::Owned(out_data),
            })
        }
        other => Err(format!(
            "unsupported expr {other:?} in static support bound"
        )),
    }
}

// ============================================================================
// Pass 6 Multi-Dimensional Bijectors (forward, inverse, log|det J|, exact VJP)
// ============================================================================

#[allow(clippy::cast_precision_loss)]
fn ordered_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Ok(0.0);
    }
    x_out[0] = 0.0;
    let mut sum_c = 0.0;
    let mut log_jac = 0.0;
    for idx in 1..dim {
        x_out[idx] = x_out[idx - 1] + softplus(u[idx]);
        sum_c += x_out[idx];
        log_jac -= softplus(-u[idx]);
    }
    let shift = u[0] - sum_c / dim as f64;
    for xi in x_out.iter_mut().take(dim) {
        *xi += shift;
    }
    if x_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("OrderedExp forward overflowed".into());
    }
    Ok(log_jac)
}

#[allow(clippy::cast_precision_loss)]
fn ordered_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if x.iter().take(dim).any(|v| !v.is_finite()) {
        return Err("OrderedExp inverse: non-finite element".into());
    }
    let mean = x.iter().take(dim).sum::<f64>() / dim as f64;
    u_out[0] = mean;
    for idx in 1..dim {
        let diff = x[idx] - x[idx - 1];
        if diff <= 0.0 || !diff.is_finite() {
            return Err(format!(
                "OrderedExp inverse: vector not strictly increasing at index {idx}"
            ));
        }
        u_out[idx] = if diff > 20.0 {
            diff + (-(-diff).exp()).ln_1p()
        } else {
            diff.exp_m1().ln()
        };
    }
    Ok(())
}

/// Cumulative exponential forward map (`posOrderedFwd` in `BijectorsV010.lean`):
/// `x_k = ∑_{j ≤ k} exp(z_j)`, `log |det J| = ∑_k z_k`.
fn positive_ordered_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Ok(0.0);
    }
    let mut prev = 0.0_f64;
    let mut log_jac = 0.0;
    for idx in 0..dim {
        let step = u[idx].exp();
        let acc = prev + step;
        if !acc.is_finite() || acc <= prev {
            return Err(format!(
                "PositiveOrdered forward produced non-increasing or non-finite value at index {idx}"
            ));
        }
        x_out[idx] = acc;
        prev = acc;
        log_jac += u[idx];
    }
    if !log_jac.is_finite() {
        return Err("PositiveOrdered forward produced non-finite log_jac".into());
    }
    Ok(log_jac)
}

/// Exact inverse (`posOrderedInv` in `BijectorsV010.lean`):
/// `z_0 = log(x_0)`, `z_k = log(x_k - x_{k-1})` for `k > 0`.
fn positive_ordered_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if x[0] <= 0.0 || !x[0].is_finite() {
        return Err(format!(
            "PositiveOrdered inverse: x[0]={} must be strictly positive and finite",
            x[0]
        ));
    }
    u_out[0] = x[0].ln();
    for idx in 1..dim {
        let diff = x[idx] - x[idx - 1];
        if diff <= 0.0 || !diff.is_finite() {
            return Err(format!(
                "PositiveOrdered inverse: vector not strictly increasing at index {idx}"
            ));
        }
        u_out[idx] = diff.ln();
    }
    Ok(())
}

/// Exact VJP for `PositiveOrdered`: `(J^T g)_j = exp(z_j) * ∑_{i ≥ j} g_i + jac`.
fn positive_ordered_vjp(jac: f64, dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut suffix = CompensatedSum::default();
    for idx in (0..dim).rev() {
        suffix.add(grad_x[idx]);
        let s = suffix.value();
        grad_u_out[idx] = if s == 0.0 {
            jac
        } else {
            s * u[idx].exp() + jac
        };
    }
}

/// Neumaier's compensated sum: large terms that cancel leave the small ones intact.
#[derive(Clone, Copy, Default)]
struct CompensatedSum {
    sum: f64,
    lost: f64,
}

impl CompensatedSum {
    fn add(&mut self, x: f64) {
        let sum = self.sum + x;
        self.lost += if self.sum.abs() >= x.abs() {
            (self.sum - sum) + x
        } else {
            (x - sum) + self.sum
        };
        self.sum = sum;
    }

    fn value(self) -> f64 {
        self.sum + self.lost
    }
}

#[allow(clippy::cast_precision_loss)]
fn ordered_vjp(jac: f64, dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut total = CompensatedSum::default();
    for &gx in grad_x.iter().take(dim) {
        total.add(gx);
    }
    let total_sum = total.value();
    grad_u_out[0] = total_sum;
    let dim_f = dim as f64;
    let mut suffix = CompensatedSum::default();
    for idx in (1..dim).rev() {
        suffix.add(grad_x[idx]);
        let d_gap = suffix.value() - ((dim - idx) as f64 / dim_f) * total_sum;
        grad_u_out[idx] = d_gap * sigmoid(u[idx]) + jac * sigmoid(-u[idx]);
    }
}

/// Stick `idx` of a `dim`-simplex has logit `u[idx] - simplex_shift(dim, idx)`, which puts the
/// uniform simplex at `u = 0`.
#[allow(clippy::cast_precision_loss)]
fn simplex_shift(dim: usize, idx: usize) -> f64 {
    ((dim - 1 - idx) as f64).ln()
}

fn simplex_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("Simplex requires dim >= 1".into());
    }
    if dim == 1 {
        x_out[0] = 1.0;
        return Ok(0.0);
    }
    // Break sticks in log space: `1 - stick` is never formed by subtraction, so an entry
    // vanishes only when it underflows.
    let mut log_rem = 0.0;
    let mut log_jac = 0.0;
    for (idx, (&ui, xi)) in u.iter().zip(x_out.iter_mut()).enumerate() {
        let shifted = ui - simplex_shift(dim, idx);
        let log_stick = log_sigmoid(shifted);
        let log_one_sub = log_sigmoid(-shifted);
        *xi = (log_rem + log_stick).exp();
        log_jac += log_rem + log_stick + log_one_sub;
        log_rem += log_one_sub;
    }
    x_out[dim - 1] = log_rem.exp();
    if x_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("Simplex forward produced non-finite value".into());
    }
    Ok(log_jac)
}

fn simplex_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("Simplex requires dim >= 1".into());
    }
    let mut sum = 0.0;
    for &xi in x {
        if xi <= 0.0 || !xi.is_finite() {
            return Err("Simplex inverse: entries must be strictly positive and finite".into());
        }
        sum += xi;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(format!("Simplex inverse: sum={sum} != 1.0"));
    }
    // The mass left after stick `idx` is a sum of positive entries, not `1 - x[0] - ..`.
    let mut rem_next = x[dim - 1];
    for idx in (0..dim - 1).rev() {
        u_out[idx] = x[idx].ln() - rem_next.ln() + simplex_shift(dim, idx);
        rem_next += x[idx];
    }
    Ok(())
}

fn simplex_vjp(jac: f64, dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim <= 1 {
        return;
    }
    let u_len = dim - 1;
    // Stage `log_rem[idx]` in-place in `grad_u_out[..u_len]` (zero heap allocations),
    // then overwrite from back to front during the reverse sweep.
    let mut log_rem = 0.0;
    for idx in 0..u_len {
        grad_u_out[idx] = log_rem;
        log_rem -= softplus(u[idx] - simplex_shift(dim, idx));
    }
    let mut grad_rem = grad_x[dim - 1];
    // Number of later sticks, whose log-Jacobian terms each contain this `log(1 - stick)`.
    let mut later = 0.0;
    for idx in (0..u_len).rev() {
        let log_rem = grad_u_out[idx];
        let shifted = u[idx] - simplex_shift(dim, idx);
        let stick = sigmoid(shifted);
        let one_sub_stick = sigmoid(-shifted);
        let gx = grad_x[idx];
        grad_u_out[idx] = log_rem.exp() * (gx - grad_rem) * stick * one_sub_stick
            + jac * ((-0.5 * shifted).tanh() - later * stick);
        grad_rem = grad_rem * one_sub_stick + gx * stick;
        later += 1.0;
    }
}

fn zero_sum_forward(dim: usize, u: &[f64], x_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut suffix = 0.0;
    for idx in (0..dim.saturating_sub(1)).rev() {
        #[allow(clippy::cast_precision_loss)]
        let mult = (idx + 1) as f64;
        let scaled = u[idx] / (mult * (mult + 1.0)).sqrt();
        x_out[idx + 1] = suffix - mult * scaled;
        suffix += scaled;
    }
    x_out[0] = suffix;
}

fn zero_sum_transpose(dim: usize, vec_x: &[f64], out_u: &mut [f64]) {
    if dim <= 1 {
        return;
    }
    let mut prefix = 0.0;
    for idx in 0..(dim - 1) {
        prefix += vec_x[idx];
        #[allow(clippy::cast_precision_loss)]
        let mult = (idx + 1) as f64;
        // Scale before subtracting: `mult * vec_x[idx + 1]` can overflow although the result
        // does not.
        let scale = (mult * (mult + 1.0)).sqrt();
        out_u[idx] = prefix / scale - (mult / scale) * vec_x[idx + 1];
    }
}

fn zero_sum_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("ZeroSum inverse: non-finite entry".into());
    }
    let mut total = CompensatedSum::default();
    let mut max = 0.0_f64;
    for &xi in x {
        total.add(xi);
        max = max.max(xi.abs());
    }
    let sum = total.value();
    // Entries that are zero-sum up to their own rounding must be accepted at any magnitude.
    #[allow(clippy::cast_precision_loss)]
    let rounding = 4.0 * (dim as f64) * f64::EPSILON * max;
    if sum.is_nan() || sum.abs() > rounding.max(1e-6) {
        return Err(format!("ZeroSum inverse: sum={sum} != 0.0"));
    }
    zero_sum_transpose(dim, x, u_out);
    Ok(())
}

/// `sech(u) = sqrt(1 - tanh(u)^2)`, positive until it underflows near `|u| = 745`.
fn sech(u: f64) -> f64 {
    let abs_u = u.abs();
    2.0 * (-abs_u).exp() / (1.0 + (-2.0 * abs_u).exp())
}

/// `ln sech(u)`, finite wherever `u` is.
fn log_sech(u: f64) -> f64 {
    let abs_u = u.abs();
    if abs_u < 0.5 {
        // The terms below cancel towards `u = 0`.
        let z = u.tanh();
        return 0.5 * (-z * z).ln_1p();
    }
    LN_2 - abs_u - (-2.0 * abs_u).exp().ln_1p()
}

/// Weight of `ln sech(u)` in the log-Jacobian for the entry at `(row, col)`.
#[allow(clippy::cast_precision_loss)]
const fn chol_corr_weight(row: usize, col: usize) -> f64 {
    2.0 + (row - 1 - col) as f64
}

/// Row `row` is `[tanh(u_0), tanh(u_1) s_1, .., s_row]` with `s_c = prod_{m < c} sech(u_m)`.
fn chol_corr_forward(dim: usize, u: &[f64], mat_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("CholCorr requires dim >= 1".into());
    }
    mat_out.fill(0.0);
    mat_out[0] = 1.0;
    let mut u_idx = 0usize;
    let mut log_jac = 0.0;
    for row in 1..dim {
        let mut sqrt_rem = 1.0_f64;
        for col in 0..row {
            let u_val = u[u_idx];
            mat_out[row * dim + col] = u_val.tanh() * sqrt_rem;
            log_jac += chol_corr_weight(row, col) * log_sech(u_val);
            sqrt_rem *= sech(u_val);
            u_idx += 1;
        }
        mat_out[row * dim + row] = sqrt_rem;
    }
    if mat_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("CholCorr forward produced non-finite value".into());
    }
    Ok(log_jac)
}

fn chol_corr_inverse(dim: usize, mat: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("CholCorr requires dim >= 1".into());
    }
    if !mat[0].is_finite() || (mat[0] - 1.0).abs() > 1e-6 {
        return Err(format!("CholCorr inverse: L[0,0]={} != 1.0", mat[0]));
    }
    for (col, &entry) in mat.iter().enumerate().take(dim).skip(1) {
        if !entry.is_finite() || entry.abs() > 1e-6 {
            return Err(format!(
                "CholCorr inverse: non-zero upper-triangular entry at (0, {col})"
            ));
        }
    }
    let mut u_offset = 0usize;
    for row in 1..dim {
        let diag = mat[row * dim + row];
        if diag <= 0.0 || !diag.is_finite() {
            return Err(format!(
                "CholCorr inverse: non-positive diagonal at row {row}"
            ));
        }
        for col in (row + 1)..dim {
            let v = mat[row * dim + col];
            if !v.is_finite() || v.abs() > 1e-6 {
                return Err(format!(
                    "CholCorr inverse: non-zero upper-triangular entry at ({row}, {col})"
                ));
            }
        }
        // `tanh(20)` rounds to 1, so `atanh(entry / s_col)` cannot recover `u = 20`. On a row of
        // unit norm `s_(col+1)` is also the norm of all later entries, and
        // `entry / s_(col+1) = tanh(u) / sech(u) = sinh(u)`.
        let mut tail_norm = diag;
        for col in (0..row).rev() {
            let entry = mat[row * dim + col];
            let ratio = entry / tail_norm;
            let u_val = if ratio.is_finite() {
                ratio.asinh()
            } else {
                // For `|entry / tail_norm| > f64::MAX` (subnormal `tail_norm` at `|u| in [710.5, 745.1]`),
                // `asinh(x) = sign(x) * (ln 2 + ln |x|) + O(x^-2)` is exact in f64.
                entry.signum() * (LN_2 + entry.abs().ln() - tail_norm.ln())
            };
            if !u_val.is_finite() {
                return Err(format!(
                    "CholCorr inverse: invalid partial correlation at ({row}, {col})"
                ));
            }
            u_out[u_offset + col] = u_val;
            tail_norm = tail_norm.hypot(entry);
        }
        if (tail_norm - 1.0).abs() > 1e-6 {
            return Err(format!(
                "CholCorr inverse: row {row} has norm {tail_norm} != 1.0"
            ));
        }
        u_offset += row;
    }
    Ok(())
}

/// Reverse sweep through the running product `s_c`. Nothing is divided by the diagonal or by a
/// prefix, so rows with a vanishing diagonal keep finite gradients.
fn chol_corr_vjp(jac: f64, dim: usize, u: &[f64], grad_mat: &[f64], grad_u_out: &mut [f64]) {
    let mut stack_prefixes = [(0.0_f64, 0.0_f64); 32];
    let mut heap_prefixes = Vec::new();
    let prefixes_storage: &mut [(f64, f64)] = if dim <= stack_prefixes.len() {
        &mut stack_prefixes[..dim]
    } else {
        heap_prefixes.resize(dim, (0.0, 0.0));
        &mut heap_prefixes
    };
    let mut u_offset = 0usize;
    for row in 1..dim {
        let u_row = &u[u_offset..u_offset + row];
        let mut sqrt_rem = 1.0_f64;
        for (col, &u_val) in u_row.iter().enumerate() {
            let sech_u = sech(u_val);
            prefixes_storage[col] = (sqrt_rem, sech_u);
            sqrt_rem *= sech_u;
        }
        // Adjoint of `s_(col + 1)`.
        let mut grad_s = grad_mat[row * dim + row];
        for (col, &(s_c, sech_u)) in prefixes_storage[..row].iter().enumerate().rev() {
            let z_val = u_row[col].tanh();
            let grad_entry = grad_mat[row * dim + col];
            grad_u_out[u_offset + col] = grad_entry * s_c * sech_u * sech_u
                - grad_s * z_val * s_c * sech_u
                - jac * chol_corr_weight(row, col) * z_val;
            grad_s = grad_s * sech_u + grad_entry * z_val;
        }
        u_offset += row;
    }
}

/// Rectangular (`rows × cols`, `cols ≤ rows`) or square (`D × D`) lower-triangular Cholesky
/// factor parameterization (`cholFactorFwd` + `cholPackJac_log_abs_det_rect` in
/// `BijectorsV010.lean`): `L_{ii} = exp(z_{ii})`, `L_{ij} = z_{ij}` (`j < i`), `0` (`i < j`).
fn spd_chol_forward(
    rows: usize,
    cols: usize,
    u: &[f64],
    mat_out: &mut [f64],
) -> Result<f64, String> {
    if rows == 0 || cols == 0 || cols > rows {
        return Err(format!(
            "SpdChol requires rows >= cols >= 1 (got {rows}x{cols})"
        ));
    }
    mat_out.fill(0.0);
    let mut u_idx = 0usize;
    let mut log_jac = 0.0;
    for i in 0..rows {
        let max_j = i.min(cols - 1);
        for j in 0..=max_j {
            let z = u[u_idx];
            u_idx += 1;
            if i == j {
                let d = z.exp();
                if !(d > 0.0 && d.is_finite()) {
                    return Err(format!(
                        "SpdChol forward produced non-positive or non-finite diagonal {d} at ({i}, {i})"
                    ));
                }
                mat_out[i * cols + j] = d;
                log_jac += z;
            } else {
                mat_out[i * cols + j] = z;
            }
        }
    }
    if mat_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("SpdChol forward produced non-finite value".into());
    }
    Ok(log_jac)
}

/// Exact inverse (`cholFactorInv` in `BijectorsV010.lean`).
fn spd_chol_inverse(
    rows: usize,
    cols: usize,
    mat: &[f64],
    u_out: &mut [f64],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || cols > rows {
        return Err(format!(
            "SpdChol requires rows >= cols >= 1 (got {rows}x{cols})"
        ));
    }
    let mut u_idx = 0usize;
    for i in 0..rows {
        for j in 0..cols {
            let v = mat[i * cols + j];
            if !v.is_finite() {
                return Err(format!("SpdChol inverse: non-finite entry at ({i}, {j})"));
            }
            match i.cmp(&j) {
                std::cmp::Ordering::Less => {
                    if v.abs() > 1e-6 {
                        return Err(format!(
                            "SpdChol inverse: non-zero upper-triangular entry {v} at ({i}, {j})"
                        ));
                    }
                }
                std::cmp::Ordering::Equal => {
                    if v <= 0.0 {
                        return Err(format!(
                            "SpdChol inverse: non-positive diagonal {v} at ({i}, {i})"
                        ));
                    }
                    u_out[u_idx] = v.ln();
                    u_idx += 1;
                }
                std::cmp::Ordering::Greater => {
                    u_out[u_idx] = v;
                    u_idx += 1;
                }
            }
        }
    }
    Ok(())
}

/// Exact VJP for `SpdChol` (`L_{ii} = exp(z_{ii})`, `L_{ij} = z_{ij}`, `log|J| = ∑ z_{ii}`).
fn spd_chol_vjp(
    jac: f64,
    rows: usize,
    cols: usize,
    u: &[f64],
    grad_mat: &[f64],
    grad_u_out: &mut [f64],
) {
    let mut u_idx = 0usize;
    for i in 0..rows {
        let max_j = i.min(cols - 1);
        for j in 0..=max_j {
            let gx = grad_mat[i * cols + j];
            if i == j {
                grad_u_out[u_idx] = if gx == 0.0 {
                    jac
                } else {
                    gx * u[u_idx].exp() + jac
                };
            } else {
                grad_u_out[u_idx] = gx;
            }
            u_idx += 1;
        }
    }
}

/// Composite SPD bijector `z ↦ L(z) L(z)ᵀ` with exact Bartlett Jacobian
/// (`spdBijectorMap` + `spdBijectorJac_log_abs_det` in `BijectorsV010.lean`):
/// `log |det J| = D * ln(2) + ∑_{i=0}^{D-1} (D - i + 1) * z_{ii}`.
#[allow(clippy::cast_precision_loss)]
fn spd_forward(dim: usize, u: &[f64], mat_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("Spd requires dim >= 1".into());
    }
    let packed_len = dim * (dim + 1) / 2;
    let mut stack_l = [0.0_f64; 136]; // fits up to dim = 16 on the stack
    let mut heap_l = Vec::new();
    let l_packed: &mut [f64] = if packed_len <= stack_l.len() {
        &mut stack_l[..packed_len]
    } else {
        heap_l.resize(packed_len, 0.0);
        &mut heap_l
    };

    let mut u_idx = 0usize;
    let mut log_jac = (dim as f64) * LN_2;
    for i in 0..dim {
        for j in 0..=i {
            let z = u[u_idx];
            if i == j {
                let d = z.exp();
                if !(d > 0.0 && d.is_finite()) {
                    return Err(format!(
                        "Spd forward produced non-positive or non-finite Cholesky diagonal {d} at ({i}, {i})"
                    ));
                }
                l_packed[u_idx] = d;
                log_jac += ((dim - i + 1) as f64) * z;
            } else {
                l_packed[u_idx] = z;
            }
            u_idx += 1;
        }
    }

    // Σ[i, j] = Σ[j, i] = ∑_{k=0}^{j} L[i, k] * L[j, k] for j <= i.
    let mut stack_sigma = [0.0_f64; 136];
    let mut heap_sigma = Vec::new();
    let sigma_packed: &mut [f64] = if packed_len <= stack_sigma.len() {
        &mut stack_sigma[..packed_len]
    } else {
        heap_sigma.resize(packed_len, 0.0);
        &mut heap_sigma
    };
    let mut p_idx = 0usize;
    for i in 0..dim {
        let row_i = i * (i + 1) / 2;
        for j in 0..=i {
            let sum = if i == j {
                let mut off_sq = 0.0;
                for k in 0..i {
                    let v = l_packed[row_i + k];
                    off_sq += v * v;
                }
                let diag = l_packed[row_i + i];
                let total = off_sq + diag * diag;
                if !total.is_finite() || total <= 0.0 || total - off_sq <= 0.0 {
                    return Err(format!(
                        "Spd forward diagonal underflowed or absorbed at ({i}, {i})"
                    ));
                }
                total
            } else {
                let row_j = j * (j + 1) / 2;
                let mut dot = 0.0;
                for k in 0..=j {
                    dot += l_packed[row_i + k] * l_packed[row_j + k];
                }
                if !dot.is_finite() {
                    return Err(format!(
                        "Spd forward produced non-finite entry {dot} at ({i}, {j})"
                    ));
                }
                dot
            };
            mat_out[i * dim + j] = sum;
            mat_out[j * dim + i] = sum;
            sigma_packed[p_idx] = sum;
            p_idx += 1;
        }
    }

    // Reject numerically singular / rank-deficient Σ (e.g. diagonal underflow or FP absorption).
    cholesky_packed_in_place(sigma_packed, dim).map_err(|(row, pivot)| {
        format!("Spd forward produced non-positive-definite matrix at row {row} (pivot={pivot})")
    })?;

    if !log_jac.is_finite() {
        return Err("Spd forward produced non-finite log_jac".into());
    }
    Ok(log_jac)
}

/// Exact inverse of `z ↦ L(z) L(z)ᵀ` via `numenomics_core::simd::cholesky_packed_in_place`.
fn spd_inverse(dim: usize, mat: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("Spd requires dim >= 1".into());
    }
    for i in 0..dim {
        for j in 0..dim {
            let v = mat[i * dim + j];
            if !v.is_finite() {
                return Err(format!("Spd inverse: non-finite entry at ({i}, {j})"));
            }
        }
        for j in (i + 1)..dim {
            let a = mat[i * dim + j];
            let b = mat[j * dim + i];
            let scale = 1.0 + a.abs().max(b.abs());
            if (a - b).abs() > 1e-6 * scale {
                return Err(format!(
                    "Spd inverse: asymmetric entries ({i},{j})={a} vs ({j},{i})={b}"
                ));
            }
        }
    }

    let packed_len = dim * (dim + 1) / 2;
    let mut packed = vec![0.0_f64; packed_len];
    let mut idx = 0usize;
    for i in 0..dim {
        for j in 0..=i {
            // Symmetrize within tolerance before Cholesky factorization.
            packed[idx] = f64::midpoint(mat[i * dim + j], mat[j * dim + i]);
            idx += 1;
        }
    }
    cholesky_packed_in_place(&mut packed, dim).map_err(|(row, pivot)| {
        format!("Spd inverse: not positive definite at row {row} (pivot={pivot})")
    })?;

    let mut u_idx = 0usize;
    for i in 0..dim {
        for j in 0..=i {
            if i == j {
                let diag = packed[u_idx];
                if diag <= 0.0 || !diag.is_finite() {
                    return Err(format!("Spd inverse: non-positive Cholesky diag at {i}"));
                }
                u_out[u_idx] = diag.ln();
            } else {
                u_out[u_idx] = packed[u_idx];
            }
            u_idx += 1;
        }
    }
    Ok(())
}

/// Exact VJP for composite SPD bijector `z ↦ L(z) L(z)ᵀ`:
/// `dL_bar = (G + Gᵀ) L` on the lower triangle, chained through `L_{ii} = exp(z_{ii})`,
/// plus Bartlett Jacobian derivative `jac * (D - i + 1)` on the diagonal.
#[allow(clippy::cast_precision_loss)]
fn spd_vjp(jac: f64, dim: usize, u: &[f64], grad_sigma: &[f64], grad_u_out: &mut [f64]) {
    let packed_len = dim * (dim + 1) / 2;
    let mut stack_l = [0.0_f64; 136];
    let mut heap_l = Vec::new();
    let l_packed: &mut [f64] = if packed_len <= stack_l.len() {
        &mut stack_l[..packed_len]
    } else {
        heap_l.resize(packed_len, 0.0);
        &mut heap_l
    };

    let mut idx = 0usize;
    for i in 0..dim {
        for j in 0..=i {
            l_packed[idx] = if i == j { u[idx].exp() } else { u[idx] };
            idx += 1;
        }
    }

    let mut u_idx = 0usize;
    for i in 0..dim {
        for j in 0..=i {
            // `dL_bar[i, j] = ∑_{k=j}^{D-1} (G[i, k] + G[k, i]) * L[k, j]`
            let mut dl_ij = 0.0;
            for k in j..dim {
                let g_sym = grad_sigma[i * dim + k] + grad_sigma[k * dim + i];
                let l_kj = l_packed[k * (k + 1) / 2 + j];
                dl_ij += g_sym * l_kj;
            }
            if i == j {
                let weight = (dim - i + 1) as f64;
                grad_u_out[u_idx] = if dl_ij == 0.0 {
                    jac * weight
                } else {
                    dl_ij * l_packed[u_idx] + jac * weight
                };
            } else {
                grad_u_out[u_idx] = dl_ij;
            }
            u_idx += 1;
        }
    }
}

/// Radial projection embedding (`unitVecProj` + `unitVecRadialPotential` in `BijectorsV010.lean`):
/// `x = z / ‖z‖₂`, radial potential `-0.5 * ‖z‖₂²`, guarded against `‖z‖₂² ≤ 1e-30`.
fn unit_vector_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("UnitVector requires dim >= 1".into());
    }
    let norm_sq: f64 = u.iter().take(dim).map(|&z| z * z).sum();
    if !norm_sq.is_finite() || norm_sq <= UNIT_VECTOR_MIN_NORM_SQ {
        return Err(format!(
            "UnitVector forward: squared norm {norm_sq} must be finite and > {UNIT_VECTOR_MIN_NORM_SQ}"
        ));
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for (xi, &ui) in x_out.iter_mut().zip(u.iter()).take(dim) {
        *xi = ui * inv_norm;
    }
    Ok(-0.5 * norm_sq)
}

/// Canonical right inverse on `S^{K-1}` (`unitVecProj(x) = x` when `‖x‖₂ = 1`).
fn unit_vector_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("UnitVector requires dim >= 1".into());
    }
    if x.iter().take(dim).any(|v| !v.is_finite()) {
        return Err("UnitVector inverse: non-finite entry".into());
    }
    let norm_sq: f64 = x.iter().take(dim).map(|&v| v * v).sum();
    if (norm_sq - 1.0).abs() > 1e-6 {
        return Err(format!("UnitVector inverse: squared norm {norm_sq} != 1.0"));
    }
    u_out[..dim].copy_from_slice(&x[..dim]);
    Ok(())
}

/// Exact VJP of `x = z / ‖z‖₂` plus radial Gaussian potential `-0.5 * ‖z‖₂²`:
/// `(Jᵀ g)_j - jac * z_j = (g_j - (g · x) x_j) / ‖z‖₂ - jac * z_j`.
fn unit_vector_vjp(jac: f64, dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    let norm_sq: f64 = u.iter().take(dim).map(|&z| z * z).sum();
    if !norm_sq.is_finite() || norm_sq <= UNIT_VECTOR_MIN_NORM_SQ {
        grad_u_out[..dim].fill(f64::NAN);
        return;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    let mut dot_gx = 0.0;
    for j in 0..dim {
        dot_gx += grad_x[j] * (u[j] * inv_norm);
    }
    for j in 0..dim {
        let xj = u[j] * inv_norm;
        grad_u_out[j] = (grad_x[j] - dot_gx * xj) * inv_norm - jac * u[j];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vjp_matches_fd(bij: &VarBijector, c_len: usize, u: &[f64], label: &str) {
        let u_len = bij.unconstrained_len(c_len);
        assert_eq!(u.len(), u_len, "{label}: u_len mismatch");

        let mut x0 = vec![0.0; c_len];
        let lj0 = bij.forward(u, &mut x0).expect("forward");

        // Arbitrary non-symmetric upstream gradient `grad_x` to exercise every entry (including
        // asymmetric grad matrices for `Spd`).
        #[allow(clippy::cast_precision_loss)]
        let grad_x: Vec<f64> = (0..c_len)
            .map(|i| ((i as f64) * 0.91 + 0.37).sin() * 1.7)
            .collect();

        let mut gu_full = vec![0.0; u_len];
        let mut gu_no_jac = vec![0.0; u_len];
        bij.vjp(u, &grad_x, &mut gu_full);
        bij.vjp_no_jac(u, &grad_x, &mut gu_no_jac);

        let h = 1e-6;
        for j in 0..u_len {
            let mut up = u.to_vec();
            let mut um = u.to_vec();
            up[j] += h;
            um[j] -= h;
            let mut xp = vec![0.0; c_len];
            let mut xm = vec![0.0; c_len];
            let ljp = bij.forward(&up, &mut xp).expect("fwd+h");
            let ljm = bij.forward(&um, &mut xm).expect("fwd-h");

            let dot_p: f64 = xp.iter().zip(&grad_x).map(|(a, b)| a * b).sum();
            let dot_m: f64 = xm.iter().zip(&grad_x).map(|(a, b)| a * b).sum();
            let fd_no_jac = (dot_p - dot_m) / (2.0 * h);
            let fd_full = fd_no_jac + (ljp - ljm) / (2.0 * h);

            assert!(
                (gu_no_jac[j] - fd_no_jac).abs() <= 1e-6 * (1.0 + gu_no_jac[j].abs()),
                "{label} vjp_no_jac[{j}]: got {}, fd {fd_no_jac}",
                gu_no_jac[j]
            );
            assert!(
                (gu_full[j] - fd_full).abs() <= 1e-6 * (1.0 + gu_full[j].abs()),
                "{label} vjp[{j}]: got {}, fd {fd_full} (lj0={lj0})",
                gu_full[j]
            );
        }

        // Round-trip `fwd(inv(fwd(u))) == fwd(u)`
        let mut u_rt = vec![0.0; u_len];
        bij.inverse(&x0, &mut u_rt).expect("inverse");
        let mut x_rt = vec![0.0; c_len];
        bij.forward(&u_rt, &mut x_rt).expect("fwd(inv(x))");
        for (i, (&a, &b)) in x_rt.iter().zip(&x0).enumerate() {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + b.abs()),
                "{label} fwd(inv(x))[{i}]: {a} vs {b}"
            );
        }
    }

    #[test]
    fn direct_var_bijector_vjp_and_roundtrip_all_t1_5_families() {
        assert_vjp_matches_fd(
            &VarBijector::PositiveOrdered { rows: 2, dim: 4 },
            8,
            &[-0.6, 0.2, -0.3, 0.8, 0.4, -0.7, 0.1, -0.2],
            "PositiveOrdered(2x4)",
        );
        assert_vjp_matches_fd(
            &VarBijector::ZeroSum { rows: 3, dim: 5 },
            15,
            &[
                0.5, -0.3, 0.8, -0.4, -0.7, 0.2, 0.6, -0.1, 0.9, -0.5, 0.3, 0.4,
            ],
            "ZeroSum(3x5)",
        );
        assert_vjp_matches_fd(
            &VarBijector::CholCorr { count: 2, dim: 4 },
            32,
            &[
                0.3, -0.5, 0.4, 0.2, -0.6, 0.7, -0.2, 0.8, -0.3, 0.5, 0.1, -0.4,
            ],
            "CholCorr(2x4x4)",
        );
        assert_vjp_matches_fd(
            &VarBijector::SpdChol {
                count: 2,
                rows: 4,
                cols: 2,
            },
            16,
            &[
                0.3, -0.5, 0.2, 0.7, -0.4, 0.6, -0.1, -0.2, 0.4, 0.1, -0.8, 0.5, 0.3, -0.6,
            ],
            "SpdChol(2x4x2)",
        );
        assert_vjp_matches_fd(
            &VarBijector::Spd { count: 2, dim: 3 },
            18,
            &[
                0.2, -0.4, 0.5, 0.3, -0.6, 0.1, -0.3, 0.7, -0.2, 0.4, 0.5, -0.1,
            ],
            "Spd(2x3x3)",
        );
        assert_vjp_matches_fd(
            &VarBijector::UnitVector { rows: 2, dim: 4 },
            8,
            &[0.8, -0.5, 0.3, 1.1, -0.6, 0.9, -0.4, 0.2],
            "UnitVector(2x4)",
        );
        assert_vjp_matches_fd(
            &VarBijector::LowerExp(BoundValues::PerElem(vec![-2.0, 0.0, 3.5])),
            3,
            &[-0.4, 0.7, -0.1],
            "VecLowerExp",
        );
        assert_vjp_matches_fd(
            &VarBijector::UpperNegExp(BoundValues::PerElem(vec![1.0, 4.0, 9.5])),
            3,
            &[0.3, -0.5, 0.2],
            "VecUpperNegExp",
        );
        assert_vjp_matches_fd(
            &VarBijector::IntervalLogit(
                BoundValues::PerElem(vec![-2.0, 0.5, 3.0]),
                BoundValues::PerElem(vec![1.0, 4.5, 10.0]),
            ),
            3,
            &[-0.8, 0.3, 1.4],
            "VecIntervalLogit",
        );
    }

    #[test]
    fn numeric_underflow_and_absorption_guards_reject_invalid_outputs() {
        // PositiveOrdered: FP absorption `[0.0, -40.0] -> [1.0, 1.0]` and underflow `[-1000.0] -> [0.0]`
        let po2 = VarBijector::PositiveOrdered { rows: 1, dim: 2 };
        let mut x2 = [0.0; 2];
        assert!(
            po2.forward(&[0.0, -40.0], &mut x2).is_err(),
            "PositiveOrdered must reject FP absorption q=[0.0, -40.0], got x={x2:?}"
        );
        let po1 = VarBijector::PositiveOrdered { rows: 1, dim: 1 };
        let mut x1 = [0.0; 1];
        assert!(
            po1.forward(&[-1000.0], &mut x1).is_err(),
            "PositiveOrdered must reject underflow q=[-1000.0], got x={x1:?}"
        );

        // SpdChol: diagonal underflow `q = [-1000.0] -> L_00 = 0.0`
        let sc1 = VarBijector::SpdChol {
            count: 1,
            rows: 1,
            cols: 1,
        };
        assert!(
            sc1.forward(&[-1000.0], &mut x1).is_err(),
            "SpdChol must reject diagonal underflow q=[-1000.0]"
        );

        // Spd: diagonal square underflow `q = [-400.0]` (`exp(-400) > 0`, `exp(-400)^2 == 0.0`)
        let spd1 = VarBijector::Spd { count: 1, dim: 1 };
        assert!(
            spd1.forward(&[-400.0], &mut x1).is_err(),
            "Spd must reject Sigma_00 underflow q=[-400.0]"
        );

        // Spd 2x2: FP absorption of L_11^2 into L_10^2 (`q = [20.0, 20.0, -40.0]`)
        let spd2 = VarBijector::Spd { count: 1, dim: 2 };
        let mut x4 = [0.0; 4];
        assert!(
            spd2.forward(&[20.0, 20.0, -40.0], &mut x4).is_err(),
            "Spd 2x2 must reject singular matrix from FP absorption"
        );
    }

    #[test]
    fn plated_matrix_supports_overflow_dim_returns_err_without_panic() {
        let huge_k = 1_usize << (usize::BITS / 2);
        let reg = numenomics_syntax::ModuleRegistry::new();
        for (name, decl) in [
            (
                "plated_chol_corr_ovf",
                "plate g in G { L[g]: chol_corr[K] ~ flat() }",
            ),
            ("plated_spd_ovf", "plate g in G { S[g]: spd[K] ~ flat() }"),
            (
                "plated_chol_cov_ovf",
                "plate g in G { C[g]: chol_cov[K, K] ~ flat() }",
            ),
        ] {
            let src = format!(
                r"
model {name}[G, K] {{
    {decl}
}}
"
            );
            let model = numenomics_syntax::compile_source(&src, &reg, Some(name)).expect("compile");
            let plan = crate::compile_plan(&model, crate::CompileOptions::default()).expect("plan");
            let bound = BoundData::new().with_dim("G", 0).with_dim("K", huge_k);
            let err = crate::ReducedPosterior::bind(plan, &bound)
                .expect_err("G=0, K=2^(BITS/2) matrix bijector MUST return Err without panic");
            assert!(
                err.contains("overflow") || err.contains("incompatible") || err.contains("invalid"),
                "{name}: unexpected error message: {err}"
            );
        }
    }
}

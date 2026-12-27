//! Pass 6 support bijectors: forward, inverse, log|det J|, and exact VJP.

use super::BoundData;
use super::priors::const_f64;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_core::special::{sigmoid, softplus};
use numenomics_model::BijectorKind;
use std::f64::consts::LN_2;

/// Typed Pass 6 bijector transform for a surviving state variable.
#[derive(Debug, Clone, Copy)]
pub(super) enum VarBijector {
    Identity,
    LowerExp(f64),
    UpperNegExp(f64),
    IntervalLogit(f64, f64),
    OrderedExp { dim: usize },
    Simplex { rows: usize, dim: usize },
    ZeroSum { dim: usize },
    CholCorr { dim: usize },
}

impl VarBijector {
    pub(super) const fn unconstrained_len(self, constrained_len: usize) -> usize {
        match self {
            Self::Identity
            | Self::OrderedExp { .. }
            | Self::LowerExp(_)
            | Self::UpperNegExp(_)
            | Self::IntervalLogit(_, _) => constrained_len,
            Self::Simplex { rows, dim } => rows * dim.saturating_sub(1),
            Self::ZeroSum { dim } => dim.saturating_sub(1),
            Self::CholCorr { dim } => dim * dim.saturating_sub(1) / 2,
        }
    }

    pub(super) fn forward(self, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
        match self {
            Self::Identity => {
                x_out.copy_from_slice(u);
                Ok(0.0)
            }
            Self::LowerExp(lo) => {
                let mut log_jac = 0.0;
                for (&ui, xi) in u.iter().zip(x_out.iter_mut()) {
                    *xi = lo + ui.exp();
                    log_jac += ui;
                }
                Ok(log_jac)
            }
            Self::UpperNegExp(hi) => {
                let mut log_jac = 0.0;
                for (&ui, xi) in u.iter().zip(x_out.iter_mut()) {
                    *xi = hi - ui.exp();
                    log_jac += ui;
                }
                Ok(log_jac)
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                if width <= 0.0 || !width.is_finite() {
                    return Err("interval bijector requires hi > lo".into());
                }
                let ln_width = width.ln();
                let mut log_jac = 0.0;
                for (&val, xi) in u.iter().zip(x_out.iter_mut()) {
                    *xi = lo + width * sigmoid(val);
                    log_jac += ln_width - softplus(-val) - softplus(val);
                }
                Ok(log_jac)
            }
            Self::OrderedExp { dim } => ordered_forward(dim, u, x_out),
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                let mut log_jac = 0.0;
                for row in 0..rows {
                    log_jac += simplex_forward(
                        dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &mut x_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(log_jac)
            }
            Self::ZeroSum { dim } => {
                zero_sum_forward(dim, u, x_out);
                Ok(0.0)
            }
            Self::CholCorr { dim } => chol_corr_forward(dim, u, x_out),
        }
    }

    pub(super) fn inverse(self, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
        match self {
            Self::Identity => {
                u_out.copy_from_slice(x);
                Ok(())
            }
            Self::LowerExp(lo) => {
                for (&xi, ui) in x.iter().zip(u_out.iter_mut()) {
                    let diff = xi - lo;
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(format!("LowerExp inverse: value {xi} <= {lo}"));
                    }
                    *ui = diff.ln();
                }
                Ok(())
            }
            Self::UpperNegExp(hi) => {
                for (&xi, ui) in x.iter().zip(u_out.iter_mut()) {
                    let diff = hi - xi;
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(format!("UpperNegExp inverse: value {xi} >= {hi}"));
                    }
                    *ui = diff.ln();
                }
                Ok(())
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                if width <= 0.0 {
                    return Err("interval bijector requires hi > lo".into());
                }
                for (&xi, ui) in x.iter().zip(u_out.iter_mut()) {
                    if xi <= lo || xi >= hi || !xi.is_finite() {
                        return Err(format!(
                            "IntervalLogit inverse: value {xi} outside ({lo}, {hi})"
                        ));
                    }
                    let prob = (xi - lo) / width;
                    *ui = (prob / (1.0 - prob)).ln();
                }
                Ok(())
            }
            Self::OrderedExp { dim } => ordered_inverse(dim, x, u_out),
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..rows {
                    simplex_inverse(
                        dim,
                        &x[row * dim..(row + 1) * dim],
                        &mut u_out[row * u_row..(row + 1) * u_row],
                    )?;
                }
                Ok(())
            }
            Self::ZeroSum { dim } => zero_sum_inverse(dim, x, u_out),
            Self::CholCorr { dim } => chol_corr_inverse(dim, x, u_out),
        }
    }

    pub(super) fn vjp(self, u: &[f64], x: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        match self {
            Self::Identity => {
                grad_u_out.copy_from_slice(grad_x);
            }
            Self::LowerExp(_) => {
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    *gu = gx * ui.exp() + 1.0;
                }
            }
            Self::UpperNegExp(_) => {
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    *gu = -gx * ui.exp() + 1.0;
                }
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    let sig = sigmoid(ui);
                    *gu = gx * width * sig * (1.0 - sig) + (1.0 - 2.0 * sig);
                }
            }
            Self::OrderedExp { dim } => ordered_vjp(dim, u, grad_x, grad_u_out),
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..rows {
                    simplex_vjp(
                        dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * u_row..(row + 1) * u_row],
                    );
                }
            }
            Self::ZeroSum { dim } => zero_sum_transpose(dim, grad_x, grad_u_out),
            Self::CholCorr { dim } => chol_corr_vjp(dim, u, x, grad_x, grad_u_out),
        }
    }

    /// Pure Jacobian pullback `DT(u)^T grad_x` WITHOUT adding `d(log|det DT(u)|)/du`
    /// (used in hybrid mode where `CompiledDensity` already includes Pass 6 bijector Jacobians).
    pub(super) fn vjp_no_jac(self, u: &[f64], x: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        if grad_x.iter().all(|&g| g == 0.0) {
            grad_u_out.fill(0.0);
            return;
        }
        self.vjp(u, x, grad_x, grad_u_out);
        let zeros = vec![0.0_f64; grad_x.len()];
        let mut jac_grad = vec![0.0_f64; grad_u_out.len()];
        self.vjp(u, x, &zeros, &mut jac_grad);
        for (gu, jg) in grad_u_out.iter_mut().zip(&jac_grad) {
            *gu -= *jg;
        }
    }
}

pub(super) fn resolve_var_bijector(
    plan: &CompiledPlan,
    data: &BoundData,
    var_name: &str,
    c_len: usize,
    bij_kind: &BijectorKind,
) -> Result<VarBijector, String> {
    match bij_kind {
        BijectorKind::Identity => Ok(VarBijector::Identity),
        BijectorKind::LowerExp { lower } => Ok(VarBijector::LowerExp(const_f64(plan, *lower)?)),
        BijectorKind::UpperNegExp { upper } => {
            Ok(VarBijector::UpperNegExp(const_f64(plan, *upper)?))
        }
        BijectorKind::IntervalLogit { lower, upper } => Ok(VarBijector::IntervalLogit(
            const_f64(plan, *lower)?,
            const_f64(plan, *upper)?,
        )),
        BijectorKind::OrderedExp { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if c_len != dim_len {
                return Err(format!(
                    "OrderedExp `{var_name}` constrained len {c_len} != dim len {dim_len}"
                ));
            }
            Ok(VarBijector::OrderedExp { dim: dim_len })
        }
        BijectorKind::Simplex { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 || c_len == 0 || !c_len.is_multiple_of(dim_len) {
                return Err(format!(
                    "Simplex `{var_name}` constrained len {c_len} is not a positive multiple of dim len {dim_len}"
                ));
            }
            Ok(VarBijector::Simplex {
                rows: c_len / dim_len,
                dim: dim_len,
            })
        }
        BijectorKind::ZeroSum { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 || c_len != dim_len {
                return Err(format!(
                    "ZeroSum `{var_name}` constrained len {c_len} != dim len {dim_len} (must be >= 1)"
                ));
            }
            Ok(VarBijector::ZeroSum { dim: dim_len })
        }
        BijectorKind::CholCorr { dim } => {
            let dim_len = resolve_dim_len_checked(&plan.model, *dim, &data.dim_sizes)?;
            if dim_len == 0 || c_len != dim_len * dim_len {
                return Err(format!(
                    "CholCorr `{var_name}` constrained len {c_len} != {dim_len}*{dim_len}"
                ));
            }
            Ok(VarBijector::CholCorr { dim: dim_len })
        }
        other => Err(format!(
            "ReducedPosterior does not yet support bijector {other:?} for `{var_name}`"
        )),
    }
}

// ============================================================================
// Pass 6 Multi-Dimensional Bijectors (forward, inverse, log|det J|, exact VJP)
// ============================================================================

fn ordered_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Ok(0.0);
    }
    x_out[0] = u[0];
    let mut log_jac = 0.0;
    for idx in 1..dim {
        x_out[idx] = x_out[idx - 1] + u[idx].exp();
        log_jac += u[idx];
    }
    if x_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("OrderedExp forward overflowed".into());
    }
    Ok(log_jac)
}

fn ordered_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if !x[0].is_finite() {
        return Err("OrderedExp inverse: non-finite element".into());
    }
    u_out[0] = x[0];
    for idx in 1..dim {
        let diff = x[idx] - x[idx - 1];
        if diff <= 0.0 || !diff.is_finite() {
            return Err(format!(
                "OrderedExp inverse: vector not strictly increasing at index {idx}"
            ));
        }
        u_out[idx] = diff.ln();
    }
    Ok(())
}

fn ordered_vjp(dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut suffix = 0.0;
    for idx in (1..dim).rev() {
        suffix += grad_x[idx];
        grad_u_out[idx] = suffix * u[idx].exp() + 1.0;
    }
    suffix += grad_x[0];
    grad_u_out[0] = suffix;
}

fn simplex_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("Simplex requires dim >= 1".into());
    }
    if dim == 1 {
        x_out[0] = 1.0;
        return Ok(0.0);
    }
    let k_minus_1 = dim - 1;
    let mut rem = 1.0;
    let mut log_rem = 0.0;
    let mut log_jac = 0.0;
    for idx in 0..k_minus_1 {
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        let shifted = u[idx] - shift;
        let stick = sigmoid(shifted);
        x_out[idx] = rem * stick;
        log_jac += log_rem - softplus(-shifted) - softplus(shifted);
        log_rem -= softplus(shifted);
        rem *= 1.0 - stick;
    }
    x_out[k_minus_1] = rem;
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
    let k_minus_1 = dim - 1;
    let mut rem = 1.0;
    for idx in 0..k_minus_1 {
        let stick = x[idx] / rem;
        if stick <= 0.0 || stick >= 1.0 || !stick.is_finite() {
            return Err(format!(
                "Simplex inverse: invalid stick proportion {stick} at index {idx}"
            ));
        }
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        u_out[idx] = (stick / (1.0 - stick)).ln() + shift;
        rem *= 1.0 - stick;
    }
    Ok(())
}

fn simplex_vjp(dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim <= 1 {
        return;
    }
    let k_minus_1 = dim - 1;
    let mut rems = Vec::with_capacity(k_minus_1);
    let mut sticks = Vec::with_capacity(k_minus_1);
    let mut rem = 1.0;
    for (idx, &u_val) in u.iter().enumerate().take(k_minus_1) {
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        let stick = sigmoid(u_val - shift);
        rems.push(rem);
        sticks.push(stick);
        rem *= 1.0 - stick;
    }
    let mut grad_rem = grad_x[k_minus_1];
    let mut grad_log_rem = 0.0;
    for idx in (0..k_minus_1).rev() {
        let stick = sticks[idx];
        let rem_k = rems[idx];
        let gx = grad_x[idx];
        let grad_stick = rem_k * (gx - grad_rem);
        grad_u_out[idx] =
            grad_stick * stick * (1.0 - stick) + (1.0 - 2.0 * stick) - grad_log_rem * stick;
        grad_rem = grad_rem * (1.0 - stick) + gx * stick;
        grad_log_rem += 1.0;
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
        out_u[idx] = (prefix - mult * vec_x[idx + 1]) / (mult * (mult + 1.0)).sqrt();
    }
}

fn zero_sum_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("ZeroSum inverse: non-finite entry".into());
    }
    let sum: f64 = x.iter().sum();
    if sum.abs() > 1e-6 {
        return Err(format!("ZeroSum inverse: sum={sum} != 0.0"));
    }
    zero_sum_transpose(dim, x, u_out);
    Ok(())
}

fn log1m_tanh_sq(u: f64) -> f64 {
    let abs_u = u.abs();
    2.0 * (LN_2 - abs_u - (-2.0 * abs_u).exp().ln_1p())
}

fn chol_corr_forward(dim: usize, u: &[f64], mat_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("CholCorr requires dim >= 1".into());
    }
    mat_out.fill(0.0);
    mat_out[0] = 1.0;
    let mut u_idx = 0usize;
    let mut log_jac = 0.0;
    for row in 1..dim {
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let u_val = u[u_idx];
            let z_val = u_val.tanh();
            mat_out[row * dim + col] = z_val * rem_sq.sqrt();
            #[allow(clippy::cast_precision_loss)]
            let coeff = 1.0 + 0.5 * ((row - 1 - col) as f64);
            log_jac += coeff * log1m_tanh_sq(u_val);
            rem_sq *= 1.0 - z_val * z_val;
            u_idx += 1;
        }
        mat_out[row * dim + row] = rem_sq.sqrt();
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
    if (mat[0] - 1.0).abs() > 1e-6 {
        return Err(format!("CholCorr inverse: L[0,0]={} != 1.0", mat[0]));
    }
    for (col, &entry) in mat.iter().enumerate().take(dim).skip(1) {
        if entry.abs() > 1e-6 {
            return Err(format!(
                "CholCorr inverse: non-zero upper-triangular entry at (0, {col})"
            ));
        }
    }
    let mut u_idx = 0usize;
    for row in 1..dim {
        if mat[row * dim + row] <= 0.0 || !mat[row * dim + row].is_finite() {
            return Err(format!(
                "CholCorr inverse: non-positive diagonal at row {row}"
            ));
        }
        for col in (row + 1)..dim {
            if mat[row * dim + col].abs() > 1e-6 {
                return Err(format!(
                    "CholCorr inverse: non-zero upper-triangular entry at ({row}, {col})"
                ));
            }
        }
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let z_val = mat[row * dim + col] / rem_sq.sqrt();
            if z_val.abs() >= 1.0 || !z_val.is_finite() {
                return Err(format!(
                    "CholCorr inverse: invalid partial correlation {z_val} at ({row}, {col})"
                ));
            }
            u_out[u_idx] = z_val.atanh();
            rem_sq *= 1.0 - z_val * z_val;
            u_idx += 1;
        }
    }
    Ok(())
}

fn chol_corr_vjp(dim: usize, u: &[f64], mat: &[f64], grad_mat: &[f64], grad_u_out: &mut [f64]) {
    let mut row_u_offset = 0usize;
    for row in 1..dim {
        let mut rem_sqs = Vec::with_capacity(row);
        let mut zs = Vec::with_capacity(row);
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let z_val = u[row_u_offset + col].tanh();
            rem_sqs.push(rem_sq);
            zs.push(z_val);
            rem_sq *= 1.0 - z_val * z_val;
        }
        let diag = mat[row * dim + row];
        let mut grad_rem_sq = 0.5 * grad_mat[row * dim + row] / diag;
        for col in (0..row).rev() {
            let z_val = zs[col];
            let rem_k = rem_sqs[col];
            let sqrt_rem = rem_k.sqrt();
            let one_minus_z2 = 1.0 - z_val * z_val;
            let grad_entry = grad_mat[row * dim + col];
            let grad_z = grad_entry * sqrt_rem - 2.0 * z_val * rem_k * grad_rem_sq;
            #[allow(clippy::cast_precision_loss)]
            let coeff = 1.0 + 0.5 * ((row - 1 - col) as f64);
            grad_u_out[row_u_offset + col] = grad_z * one_minus_z2 - 2.0 * coeff * z_val;
            grad_rem_sq = grad_rem_sq * one_minus_z2 + 0.5 * grad_entry * z_val / sqrt_rem;
        }
        row_u_offset += row;
    }
}

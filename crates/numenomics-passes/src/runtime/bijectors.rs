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
                for (&ui, xi) in u.iter().zip(x_out.iter_mut()) {
                    *xi = hi - ui.exp();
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
                let width = hi - lo;
                if width <= 0.0 || !width.is_finite() {
                    return Err("interval bijector requires hi > lo".into());
                }
                let ln_width = width.ln();
                let mut log_jac = 0.0;
                for (&val, xi) in u.iter().zip(x_out.iter_mut()) {
                    // Measure from the nearer bound, so the distance to it is never absorbed.
                    *xi = if val <= 0.0 {
                        lo + width * sigmoid(val)
                    } else {
                        hi - width * sigmoid(-val)
                    };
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
                if width <= 0.0 || !width.is_finite() {
                    return Err("interval bijector requires hi > lo".into());
                }
                for (&xi, ui) in x.iter().zip(u_out.iter_mut()) {
                    if xi <= lo || xi >= hi || !xi.is_finite() {
                        return Err(format!(
                            "IntervalLogit inverse: value {xi} outside ({lo}, {hi})"
                        ));
                    }
                    *ui = (xi - lo).ln() - (hi - xi).ln();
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

    /// Pullback `DT(u)^T grad_x + d(log|det DT(u)|)/du`.
    pub(super) fn vjp(self, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        self.pullback(1.0, u, grad_x, grad_u_out);
    }

    /// Pure Jacobian pullback `DT(u)^T grad_x` WITHOUT adding `d(log|det DT(u)|)/du`
    /// (used in hybrid mode where `CompiledDensity` already includes Pass 6 bijector Jacobians).
    pub(super) fn vjp_no_jac(self, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        if grad_x.iter().all(|&g| g == 0.0) {
            grad_u_out.fill(0.0);
            return;
        }
        self.pullback(0.0, u, grad_x, grad_u_out);
    }

    /// `DT(u)^T grad_x + jac * d(log|det DT(u)|)/du`.
    fn pullback(self, jac: f64, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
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
                let width = hi - lo;
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    *gu = gx * width * sigmoid(ui) * sigmoid(-ui) + jac * (-0.5 * ui).tanh();
                }
            }
            Self::OrderedExp { dim } => ordered_vjp(jac, dim, u, grad_x, grad_u_out),
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..rows {
                    simplex_vjp(
                        jac,
                        dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * u_row..(row + 1) * u_row],
                    );
                }
            }
            Self::ZeroSum { dim } => zero_sum_transpose(dim, grad_x, grad_u_out),
            Self::CholCorr { dim } => chol_corr_vjp(jac, dim, u, grad_x, grad_u_out),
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
        let log_stick = -softplus(-shifted);
        let log_one_sub = -softplus(shifted);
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
    let mut u_offset = 0usize;
    for row in 1..dim {
        let diag = mat[row * dim + row];
        if diag <= 0.0 || !diag.is_finite() {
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

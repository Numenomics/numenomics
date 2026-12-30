//! Pass 4 multivariate `BlockDiag(k)` varying-slopes elimination in `O(G * K^3)`.
//!
//! Group `g` observes `y_g ~ N(X_g a, sigma^2 I)` with `a ~ N(mu, L0 L0^T)`. Nothing here forms a
//! second moment. Data load reduces `[X_g | y_g - X_g anchor_g]` by orthogonal rotations to an
//! upper triangle `[R | q]` and a residual norm, so that for every `a`
//!
//! `|y_g - X_g a|^2 = rss + |q - R (a - anchor_g)|^2`.
//!
//! An evaluation whitens the coefficients, `a = mu + L0 z` with `z ~ N(0, I)`, which leaves the
//! least-squares problem `min_z |r - B z|^2 + |z|^2` with `A = R / sigma`, `B = A L0` and
//! `r = (q - R (mu - anchor_g)) / sigma`. The same rotations take the rows of `[B | r]` into
//! `[I | 0]`. The triangle `U` they leave satisfies `U^T U = I + B^T B`, the whitened posterior
//! precision, without squaring the condition number, and its pivots are at least 1.
//!
//! What the rotations leave of row `i` is an innovation `rho_i` and the matching parts `w_i` of
//! `A` and `v_i = L0^T w_i` of `B`. They hold the marginal and all of its gradients:
//!
//! - `sum rho_i^2 = |r - B z|^2 + |z|^2`, the residual form of `logQuadMv_residual_marginal`,
//! - `ln |U| = ln |L0| + ln |P| / 2` for the precision `P = L0^-T L0^-1 + A^T A`,
//! - `z = sum rho_i v_i` and `d/d mu = sum rho_i w_i`,
//! - `d/d L0 = (d/d mu) z^T - sum w_i v_i^T`.
//!
//! `L0` is never inverted: `d/d mu = L0^-T z` would lose all digits of a coefficient whose prior
//! scale is tiny and which is correlated with another.

use super::BoundData;
use super::logquad_scalar::{ObsScale, bind_index_map, bind_obs_scale};
use super::priors::{ScalarParamRef, resolve_scalar_expr};
use crate::logquad_mv::BlockDiagMvElimination;
use crate::logquad_nc::BlockDiagNcMvElimination;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_cert::ObsIndexSpec;
use numenomics_core::rng::Substream;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_model::{FaultKind, Outcome, SourceSpan, VarId};
use std::collections::BTreeMap;

/// Precomputed data-load sufficient statistics for one eliminated multivariate
/// non-centered multi-block `BlockDiag(k)` block (`K >= 2` coupled `z_r[g] ~ normal(0, 1)`).
#[derive(Debug, Clone)]
pub(super) struct BlockDiagNcMvStats {
    pub(super) eliminated_names: Vec<String>,
    pub(super) group_count: usize,
    pub(super) feature_dim: usize,
    data: CompressedGroups,
    prior_means: Vec<ScalarParamRef>,
    prior_sds: Vec<ScalarParamRef>,
    obs_sd: ScalarParamRef,
    known_log_scale: f64,
}

/// Binding for a vector or matrix MV hyperparameter (`mu`, `tau`, or `l_omega`)
/// from either constrained `state_vars` (accumulating gradients) or `data_vars`
/// (fixed at data load, skipping gradient writes).
#[derive(Debug, Clone)]
enum MvArrayParamRef {
    State(usize),
    Data(Vec<f64>),
}

impl MvArrayParamRef {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn as_slice<'a>(&'a self, theta: &'a [f64], len: usize) -> &'a [f64] {
        match self {
            Self::State(off) => &theta[*off..*off + len],
            Self::Data(vals) => &vals[..len],
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn get(&self, theta: &[f64], idx: usize) -> f64 {
        match self {
            Self::State(off) => theta[*off + idx],
            Self::Data(vals) => vals[idx],
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn add_grad(&self, idx: usize, grad: f64, g_theta: &mut [f64]) {
        if let Self::State(off) = self {
            g_theta[*off + idx] += grad;
        }
    }
}

/// Precomputed data-load sufficient statistics for one eliminated multivariate
/// `BlockDiag(k)` varying-slopes Gaussian block.
#[derive(Debug, Clone)]
pub(super) struct BlockDiagMvStats {
    pub(super) eliminated_name: String,
    pub(super) group_count: usize,
    pub(super) feature_dim: usize,
    data: CompressedGroups,
    /// Prior mean `mu: real[K]` from constrained `state_vars` or `data_vars`.
    mu: MvArrayParamRef,
    /// Optional prior scale `tau: positive[K]` from constrained `state_vars` or `data_vars`.
    tau: Option<MvArrayParamRef>,
    /// Optional prior Cholesky factor `l_omega: chol_corr[K]` from constrained `state_vars` or `data_vars`.
    chol_corr: Option<MvArrayParamRef>,
    /// Scalar observation scale `sigma: positive` from constrained `state_vars` or `data_vars`.
    sigma: ScalarParamRef,
}

/// `[X_g | y_g]` of every group, compressed to `O(K^2)` numbers by orthogonal rotations.
#[derive(Debug, Clone)]
struct CompressedGroups {
    k: usize,
    /// Observation counts `n_g`.
    n: Vec<usize>,
    /// Coefficients about which the responses are centered, `K` per group. Near a least-squares
    /// fit, so that a common level of the data cancels before anything is rounded.
    anchor: Vec<f64>,
    /// `[R | q]`, row-major `K x (K + 1)` per group: the upper triangle with
    /// `R^T R = X_g^T X_g`, and `R^T q = X_g^T (y_g - X_g anchor)`.
    triangle: Vec<f64>,
    /// Norm of the part of the responses that no coefficients can fit.
    rss_norm: Vec<f64>,
}

impl CompressedGroups {
    /// Compresses the rows `x[i]`, `y[i]` of group `group[i]`.
    fn new(k: usize, groups: usize, x: &[f64], y: &[f64], group: &[usize]) -> Self {
        let mut data = Self {
            k,
            n: vec![0; groups],
            anchor: vec![0.0; groups * k],
            triangle: vec![0.0; groups * k * (k + 1)],
            rss_norm: vec![0.0; groups],
        };
        // The first pass only finds the anchors. Any anchor is exact; a good one makes the
        // responses of the second pass small.
        data.absorb(x, y, group);
        for g in 0..groups {
            let anchor = fit_anchor(k, data.triangle(g));
            data.anchor[g * k..][..k].copy_from_slice(&anchor);
        }
        data.triangle.fill(0.0);
        data.rss_norm.fill(0.0);
        data.absorb(x, y, group);
        for &g in group {
            data.n[g] += 1;
        }
        data
    }

    #[allow(clippy::many_single_char_names)]
    fn absorb(&mut self, x: &[f64], y: &[f64], group: &[usize]) {
        let k = self.k;
        let mut row = vec![0.0; k + 1];
        for (i, (&yi, &g)) in y.iter().zip(group).enumerate() {
            row[..k].copy_from_slice(&x[i * k..][..k]);
            row[k] = residual(yi, &row[..k], &self.anchor[g * k..][..k]);
            let triangle = &mut self.triangle[g * k * (k + 1)..][..k * (k + 1)];
            for (p, top) in triangle.chunks_exact_mut(k + 1).enumerate() {
                if row[p] != 0.0 {
                    let (c, s, norm) = rotation(top[p], row[p]);
                    rotate(c, s, &mut top[p + 1..], &mut row[p + 1..]);
                    top[p] = norm;
                }
            }
            self.rss_norm[g] = self.rss_norm[g].hypot(row[k]);
        }
    }

    fn triangle(&self, g: usize) -> &[f64] {
        let len = self.k * (self.k + 1);
        &self.triangle[g * len..][..len]
    }

    fn anchor(&self, g: usize) -> &[f64] {
        &self.anchor[g * self.k..][..self.k]
    }
}

/// `(c, s, norm)` of the Givens rotation that takes `(a, b)` to `(norm, 0)`.
///
/// Rows are combined pairwise, so a tiny row keeps its digits next to a huge one.
#[inline(always)]
#[allow(clippy::inline_always)]
fn rotation(a: f64, b: f64) -> (f64, f64, f64) {
    let square = a * a + b * b;
    let norm = if square > 1e-280 && square < 1e280 {
        square.sqrt()
    } else {
        a.hypot(b)
    };
    (a / norm, b / norm, norm)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn rotate(c: f64, s: f64, top: &mut [f64], row: &mut [f64]) {
    for (up, low) in top.iter_mut().zip(row) {
        (*up, *low) = (c * *up + s * *low, c * *low - s * *up);
    }
}

/// Solves `R anchor = q`, with zero for each coefficient that the data leave undetermined.
fn fit_anchor(k: usize, triangle: &[f64]) -> Vec<f64> {
    let at = |row: usize, col: usize| triangle[row * (k + 1) + col];
    let mut anchor = vec![0.0; k];
    for i in (0..k).rev() {
        let column = (0..=i).fold(0.0_f64, |norm, m| norm.hypot(at(m, i)));
        let rest: f64 = (i + 1..k).map(|j| at(i, j) * anchor[j]).sum();
        let value = (at(i, k) - rest) / at(i, i);
        if at(i, i) > 1e-7 * column && value.is_finite() {
            anchor[i] = value;
        }
    }
    anchor
}

/// `y - x . a` as if computed in twice the working precision.
fn residual(y: f64, x: &[f64], a: &[f64]) -> f64 {
    let (mut sum, mut lost) = (y, 0.0);
    for (&xi, &ai) in x.iter().zip(a) {
        let product = -xi * ai;
        let product_lost = (-xi).mul_add(ai, -product);
        let next = sum + product;
        let shift = next - sum;
        lost += (sum - (next - shift)) + (product - shift) + product_lost;
        sum = next;
    }
    sum + lost
}

fn bind_mv_array_var(
    vid: VarId,
    label: &str,
    expected_len: usize,
    require_positive: bool,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<MvArrayParamRef, String> {
    if let Some(&offset) = var_c_offset_map.get(&vid) {
        return Ok(MvArrayParamRef::State(offset));
    }
    let Some(dv) = plan.post_constrained.data_vars.iter().find(|v| v.id == vid) else {
        let name = plan
            .model
            .var(vid)
            .map_or_else(|| format!("{vid:?}"), |v| format!("`{}`", v.name));
        return Err(format!("missing {label} var {name}"));
    };
    let vals = data
        .reals
        .get(&dv.name)
        .ok_or_else(|| format!("missing data `{}` for {label}", dv.name))?;
    if vals.len() != expected_len {
        return Err(format!(
            "data `{}` len {} != expected {expected_len}",
            dv.name,
            vals.len()
        ));
    }
    if require_positive {
        if let Some(&bad) = vals.iter().find(|&&v| v <= 0.0 || !v.is_finite()) {
            return Err(format!(
                "data `{}` must be strictly positive and finite, got {bad}",
                dv.name
            ));
        }
    } else if let Some(&bad) = vals.iter().find(|&&v| !v.is_finite()) {
        return Err(format!("non-finite entry {bad} in data `{}`", dv.name));
    }
    Ok(MvArrayParamRef::Data(vals.clone()))
}

fn bind_mv_scalar_positive_var(
    vid: VarId,
    label: &str,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<ScalarParamRef, String> {
    if let Some(&offset) = var_c_offset_map.get(&vid) {
        return Ok(ScalarParamRef::StateIdx(offset));
    }
    let Some(dv) = plan.post_constrained.data_vars.iter().find(|v| v.id == vid) else {
        let name = plan
            .model
            .var(vid)
            .map_or_else(|| format!("{vid:?}"), |v| format!("`{}`", v.name));
        return Err(format!("missing {label} var {name}"));
    };
    let vals = data
        .reals
        .get(&dv.name)
        .ok_or_else(|| format!("missing data `{}` for {label}", dv.name))?;
    if vals.len() != 1 {
        return Err(format!(
            "data `{}` len {} != expected 1",
            dv.name,
            vals.len()
        ));
    }
    let val = vals[0];
    if val <= 0.0 || !val.is_finite() {
        return Err(format!(
            "data `{}` must be strictly positive and finite, got {val}",
            dv.name
        ));
    }
    Ok(ScalarParamRef::Const(val))
}

#[allow(clippy::too_many_lines)]
pub(super) fn bind_mv_block(
    mv: &BlockDiagMvElimination,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<BlockDiagMvStats, String> {
    let group_count = resolve_dim_len_checked(&plan.model, mv.group_dim, &data.dim_sizes)?;
    let feature_dim = resolve_dim_len_checked(&plan.model, mv.feature_dim, &data.dim_sizes)?;
    let obs_count = resolve_dim_len_checked(&plan.model, mv.obs_dim, &data.dim_sizes)?;

    let x_mat = data
        .reals
        .get(&mv.design_name)
        .ok_or_else(|| format!("missing mv BlockDiag design matrix `{}`", mv.design_name))?;
    if x_mat.len() != obs_count * feature_dim {
        return Err(format!(
            "design matrix `{}` len {} != {obs_count} * {feature_dim}",
            mv.design_name,
            x_mat.len()
        ));
    }
    let y_vec = data
        .reals
        .get(&mv.obs_y_name)
        .ok_or_else(|| format!("missing mv BlockDiag response `{}`", mv.obs_y_name))?;
    if y_vec.len() != obs_count {
        return Err(format!(
            "response `{}` len {} != {obs_count}",
            mv.obs_y_name,
            y_vec.len()
        ));
    }
    let group_map = data
        .ints
        .get(&mv.group_map_name)
        .ok_or_else(|| format!("missing mv BlockDiag group map `{}`", mv.group_map_name))?;
    if group_map.len() != obs_count {
        return Err(format!(
            "group map `{}` len {} != {obs_count}",
            mv.group_map_name,
            group_map.len()
        ));
    }

    let mu = bind_mv_array_var(
        mv.prior_mu_var,
        "prior mu",
        feature_dim,
        false,
        plan,
        var_c_offset_map,
        data,
    )?;
    let tau = match mv.prior_tau_var {
        Some(vid) => Some(bind_mv_array_var(
            vid,
            "prior tau",
            feature_dim,
            true,
            plan,
            var_c_offset_map,
            data,
        )?),
        None => None,
    };
    let chol_corr = match mv.prior_chol_corr_var {
        Some(vid) => {
            let bound = bind_mv_array_var(
                vid,
                "prior chol_corr",
                feature_dim * feature_dim,
                false,
                plan,
                var_c_offset_map,
                data,
            )?;
            if let MvArrayParamRef::Data(ref vals) = bound {
                for row in 0..feature_dim {
                    let diag = vals[row * feature_dim + row];
                    if diag <= 0.0 || !diag.is_finite() {
                        let name = plan
                            .model
                            .var(vid)
                            .map_or_else(|| format!("{vid:?}"), |v| v.name.clone());
                        return Err(format!(
                            "data `{name}` diagonal must be strictly positive and finite, got {diag}"
                        ));
                    }
                }
            }
            Some(bound)
        }
        None => None,
    };
    let sigma =
        bind_mv_scalar_positive_var(mv.obs_sigma_var, "obs sigma", plan, var_c_offset_map, data)?;

    let mut group = Vec::with_capacity(obs_count);
    for (obs_idx, (&yi, &raw_g)) in y_vec.iter().zip(group_map).enumerate() {
        if !yi.is_finite() {
            return Err(format!(
                "non-finite entry in `{}` at {obs_idx}",
                mv.obs_y_name
            ));
        }
        let grp = usize::try_from(raw_g)
            .ok()
            .filter(|&g| g < group_count)
            .ok_or_else(|| {
                format!(
                    "IndexMap `{}` entry {raw_g} out of bounds for `{}` (size {group_count})",
                    mv.group_map_name, mv.group_dim_name
                )
            })?;
        let x_row = &x_mat[obs_idx * feature_dim..(obs_idx + 1) * feature_dim];
        if let Some(col) = x_row.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "non-finite entry in `{}` at ({obs_idx}, {col})",
                mv.design_name
            ));
        }
        group.push(grp);
    }

    Ok(BlockDiagMvStats {
        eliminated_name: mv.eliminated_name.clone(),
        group_count,
        feature_dim,
        data: CompressedGroups::new(feature_dim, group_count, x_mat, y_vec, &group),
        mu,
        tau,
        chol_corr,
        sigma,
    })
}

/// Writes the prior covariance factor `L0`, or returns `None` outside of the support.
#[inline(always)]
#[allow(clippy::inline_always)]
fn prior_factor(k: usize, blk: &BlockDiagMvStats, theta: &[f64], l0: &mut [f64]) -> Option<()> {
    if blk.tau.is_none() && blk.chol_corr.is_none() {
        return None;
    }
    for row in 0..k {
        let scale = blk.tau.as_ref().map_or(1.0, |tau| tau.get(theta, row));
        for col in 0..k {
            l0[row * k + col] = match blk.chol_corr.as_ref() {
                _ if col > row => 0.0,
                Some(chol) => scale * chol.get(theta, row * k + col),
                None if col == row => scale,
                None => 0.0,
            };
        }
        let diag = l0[row * k + row];
        if !(scale > 0.0 && scale.is_finite() && diag > 0.0 && diag.is_finite()) {
            return None;
        }
    }
    Some(())
}

/// Largest `K` whose evaluation is compiled for that size and works on the stack.
const STACK_DIM: usize = 4;

/// Length of the buffer behind [`Workspace`].
const fn workspace_len(k: usize) -> usize {
    5 * k * k + 6 * k + 1
}

/// The prior at one `theta`, shared by all groups, and the solution of one group. Matrices are
/// row-major; the names are those of the module documentation.
struct Workspace<'a> {
    k: usize,
    inv_sigma: f64,
    /// Prior covariance factor `L0`, lower triangular `K x K`.
    l0: &'a mut [f64],
    /// `K x K`.
    b: &'a mut [f64],
    r: &'a mut [f64],
    /// `[U \ E | c | V]`, `K x (2 K + 1)`: `U` in the upper triangle, and `E = U^-T` strictly below
    /// it, whose diagonal is `1 / U_ii`.
    top: &'a mut [f64],
    row: &'a mut [f64],
    /// Whitened displacement of the posterior mean, `m = mu + L0 z`.
    z: &'a mut [f64],
    d_mu: &'a mut [f64],
    /// `sum w_i v_i^T`, `K x K`.
    cross: &'a mut [f64],
}

/// Scalars of the solution of one group.
struct Fit {
    /// `|r - B z|^2 + |z|^2`.
    quad: f64,
    /// `|r - B z|^2`.
    fitted: f64,
    /// `tr(B (U^T U)^-1 B^T)`, the posterior variance of the fitted values.
    explained: f64,
}

impl<'a> Workspace<'a> {
    /// Hoists everything that does not depend on the group; `None` outside of the support.
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::many_single_char_names)]
    fn new(k: usize, blk: &BlockDiagMvStats, theta: &[f64], buffer: &'a mut [f64]) -> Option<Self> {
        let sigma = blk.sigma.eval(theta);
        let inv_sigma = 1.0 / sigma;
        if sigma <= 0.0 || !sigma.is_finite() || !inv_sigma.is_finite() {
            return None;
        }
        let (l0, rest) = buffer.split_at_mut(k * k);
        let (b, rest) = rest.split_at_mut(k * k);
        let (cross, rest) = rest.split_at_mut(k * k);
        let (top, rest) = rest.split_at_mut(k * (2 * k + 1));
        let (row, rest) = rest.split_at_mut(2 * k + 1);
        let (r, rest) = rest.split_at_mut(k);
        let (z, rest) = rest.split_at_mut(k);
        let d_mu = &mut rest[..k];
        prior_factor(k, blk, theta, l0)?;
        Some(Self {
            k,
            inv_sigma,
            l0,
            b,
            r,
            top,
            row,
            z,
            d_mu,
            cross,
        })
    }

    /// Hoists a strictly diagonal `L0 = diag(taus)` for non-centered multi-block elimination.
    /// Allows any finite real `tau_r` (including zero and negative), requiring only `sigma > 0`.
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::many_single_char_names)]
    fn new_diagonal(k: usize, taus: &[f64], sigma: f64, buffer: &'a mut [f64]) -> Option<Self> {
        let inv_sigma = 1.0 / sigma;
        if sigma <= 0.0 || !sigma.is_finite() || !inv_sigma.is_finite() {
            return None;
        }
        if taus.iter().any(|t| !t.is_finite()) {
            return None;
        }
        let (l0, rest) = buffer.split_at_mut(k * k);
        let (b, rest) = rest.split_at_mut(k * k);
        let (cross, rest) = rest.split_at_mut(k * k);
        let (top, rest) = rest.split_at_mut(k * (2 * k + 1));
        let (row, rest) = rest.split_at_mut(2 * k + 1);
        let (r, rest) = rest.split_at_mut(k);
        let (z, rest) = rest.split_at_mut(k);
        let d_mu = &mut rest[..k];
        l0.fill(0.0);
        for (idx, &tau) in taus.iter().enumerate() {
            l0[idx * k + idx] = tau;
        }
        Some(Self {
            k,
            inv_sigma,
            l0,
            b,
            r,
            top,
            row,
            z,
            d_mu,
            cross,
        })
    }

    /// Solves group `g`: sets `U`, `z`, `d_mu` and `cross`.
    ///
    /// Carries `I_K` in columns `k+1..2k+1` so the rotated bottom block holds `[ -V | rho | Q22^T ]`.
    /// By orthogonality `Q^T [-z*; r - B z*] = [0; rho]`, this yields both `z* = -Q12 rho = sum rho_i v_i`
    /// and the cancellation-free residual `e = r - B z* = Q22 rho = sum rho_i (Q22^T)_{i,:}`,
    /// avoiding unrotated `r - B z*` subtraction altogether.
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::many_single_char_names)]
    fn solve(&mut self, data: &CompressedGroups, g: usize, mu: &[f64]) -> Fit {
        let k = self.k;
        let stride = 2 * k + 1;
        let triangle = &data.triangle(g)[..k * (k + 1)];
        let anchor = &data.anchor(g)[..k];
        self.top.fill(0.0);
        // `self.r` accumulates `e = Q22 rho`; `self.b` accumulates `M = Q22 V = sum d_i v_i^T`.
        self.r.fill(0.0);
        self.b.fill(0.0);
        self.z.fill(0.0);
        self.d_mu.fill(0.0);
        self.cross.fill(0.0);
        for i in 0..k {
            self.top[i * stride + i] = 1.0;
        }
        let mut fit = Fit {
            quad: 0.0,
            fitted: 0.0,
            explained: 0.0,
        };
        for i in 0..k {
            // `[B_i | r_i | e_i]` where `B_i = A_i L0` and `e_i` is the `i`-th standard basis vector.
            let data_row = &triangle[i * (k + 1)..][..=k];
            let mut centered = data_row[k];
            for m in i..k {
                centered -= data_row[m] * (mu[m] - anchor[m]);
            }
            self.row[k] = centered * self.inv_sigma;
            for col in 0..k {
                let mut sum = 0.0;
                for m in i.max(col)..k {
                    sum += data_row[m] * self.l0[m * k + col];
                }
                self.row[col] = sum * self.inv_sigma;
                self.row[k + 1 + col] = if col == i { 1.0 } else { 0.0 };
            }
            // Column `p` of `B` vanishes in rotation `p`, and its place takes column `p` of what
            // the rotations make of `[I | 0]`, the coordinates of the prior rows. That is `E`
            // above and `-v_i` in the row.
            for p in 0..k {
                let pivot = self.top[p * stride + p];
                if self.row[p] == 0.0 {
                    continue;
                }
                let (c, s, norm) = rotation(pivot, self.row[p]);
                rotate(c, s, &mut self.top[p * stride..][..stride], self.row);
                self.top[p * stride + p] = norm;
                self.row[p] = -s / pivot;
            }
            let rho = self.row[k];
            fit.quad += rho * rho;
            for s in 0..k {
                let v = -self.row[s];
                fit.explained += v * v;
                self.z[s] += rho * v;
                let d = self.row[k + 1 + s];
                self.r[s] += rho * d;
                for col in 0..k {
                    self.b[s * k + col] -= d * self.row[col];
                }
            }
        }
        // `e = Q22 rho` is in `self.r`; `d_mu = A^T e` and `cross = A^T (Q22 V)`.
        for &e in self.r.iter() {
            fit.fitted += e * e;
        }
        for m in 0..k {
            let mut dm = 0.0;
            for s in 0..=m {
                let a_sm = triangle[s * (k + 1) + m] * self.inv_sigma;
                dm += a_sm * self.r[s];
            }
            self.d_mu[m] = dm;
            for col in 0..=m {
                let mut cr = 0.0;
                for s in 0..=m {
                    let a_sm = triangle[s * (k + 1) + m] * self.inv_sigma;
                    cr += a_sm * self.b[s * k + col];
                }
                self.cross[m * k + col] = cr;
            }
        }
        fit
    }

    /// Diagonal entry of `U`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn pivot(&self, i: usize) -> f64 {
        self.top[i * (2 * self.k + 1) + i]
    }

    /// Solves `U x = b` in place.
    fn solve_upper(&self, x: &mut [f64]) {
        for i in (0..self.k).rev() {
            let u = &self.top[i * (2 * self.k + 1)..][..self.k];
            let rest: f64 = (i + 1..self.k).map(|j| u[j] * x[j]).sum();
            x[i] = (x[i] - rest) / u[i];
        }
    }

    /// `mu + L0 z`.
    fn coefficients(&self, mu: &[f64], z: &[f64]) -> impl Iterator<Item = f64> {
        (0..self.k).map(move |row| {
            let l0 = &self.l0[row * self.k..][..=row];
            mu[row] + l0.iter().zip(z).map(|(&l, &z)| l * z).sum::<f64>()
        })
    }
}

/// Marginal log-density of the block. Adds its exact gradient to `g_theta`.
pub(super) fn mv_block_val_grad(
    blk: &BlockDiagMvStats,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
) -> Result<f64, Outcome> {
    const STACK: usize = workspace_len(STACK_DIM) + STACK_DIM * (STACK_DIM + 1);
    let k = blk.feature_dim;
    let mut stack = [0.0; STACK];
    // Each literal compiles the kernel, with its loops unrolled, for that size.
    match k {
        1 => val_grad(1, blk, theta, g_theta, site, &mut stack),
        2 => val_grad(2, blk, theta, g_theta, site, &mut stack),
        3 => val_grad(3, blk, theta, g_theta, site, &mut stack),
        STACK_DIM => val_grad(STACK_DIM, blk, theta, g_theta, site, &mut stack),
        _ => {
            let mut heap = vec![0.0; workspace_len(k) + k * (k + 1)];
            val_grad(k, blk, theta, g_theta, site, &mut heap)
        }
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::cast_precision_loss)]
fn val_grad(
    k: usize,
    blk: &BlockDiagMvStats,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
    buffer: &mut [f64],
) -> Result<f64, Outcome> {
    let (buffer, sums) = buffer.split_at_mut(workspace_len(k));
    let (g_mu, g_l0) = sums[..k * (k + 1)].split_at_mut(k);
    let Some(mut w) = Workspace::new(k, blk, theta, buffer) else {
        return Err(Outcome::OutsideSupport);
    };
    let mu = blk.mu.as_slice(theta, k);

    let mut count = 0.0;
    let mut ln_det = 0.0;
    let mut quad = 0.0;
    // `sigma d/d sigma + n`: the expected squared residual over `sigma^2`.
    let mut residuals = 0.0;
    for (g, &n) in blk.data.n.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let fit = w.solve(&blk.data, g, mu);
        for i in 0..k {
            let pivot = w.pivot(i);
            if !pivot.is_finite() {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::NonPositiveDefinite,
                    message: format!("posterior precision is not finite for group {g}"),
                });
            }
            ln_det += pivot.ln();
            g_mu[i] += w.d_mu[i];
            for j in 0..=i {
                g_l0[i * k + j] += w.d_mu[i] * w.z[j] - w.cross[i * k + j];
            }
        }
        let rss_root = blk.data.rss_norm[g] * w.inv_sigma;
        let rss = rss_root * rss_root;
        quad += rss + fit.quad;
        residuals += rss + fit.fitted + fit.explained;
        count += n as f64;
    }

    for (i, &g) in g_mu.iter().enumerate() {
        blk.mu.add_grad(i, g, g_theta);
    }
    if count > 0.0 {
        blk.sigma
            .add_grad((residuals - count) * w.inv_sigma, g_theta);
    }
    for row in 0..k {
        for col in 0..=row {
            let g = g_l0[row * k + col];
            if let Some(tau) = blk.tau.as_ref() {
                let entry = match blk.chol_corr.as_ref() {
                    Some(chol) => chol.get(theta, row * k + col),
                    None if row == col => 1.0,
                    None => 0.0,
                };
                tau.add_grad(row, g * entry, g_theta);
            }
            if let Some(chol) = blk.chol_corr.as_ref() {
                let scale = blk.tau.as_ref().map_or(1.0, |tau| tau.get(theta, row));
                chol.add_grad(row * k + col, g * scale, g_theta);
            }
        }
    }
    let ln_sigma = blk.sigma.eval(theta).ln();
    Ok(-count * (HALF_LN_2PI + ln_sigma) - ln_det - 0.5 * quad)
}

/// Draws the coefficients of every group from `N(m_g, P_g^-1)`, as
/// `mu + L0 (z + U^-1 noise)`, writing directly into `out` while reusing `work_buf` and `z_buf`.
pub(super) fn reconstruct_mv_block_into(
    blk: &BlockDiagMvStats,
    theta: &[f64],
    rng: &mut Substream,
    work_buf: &mut Vec<f64>,
    z_buf: &mut Vec<f64>,
    out: &mut [f64],
) -> Result<(), String> {
    let k = blk.feature_dim;
    debug_assert_eq!(out.len(), blk.group_count * k);
    work_buf.resize(workspace_len(k), 0.0);
    let mut w = Workspace::new(k, blk, theta, work_buf).ok_or(OUTSIDE_SUPPORT)?;
    let mu = blk.mu.as_slice(theta, k);
    z_buf.resize(k, 0.0);
    for g in 0..blk.group_count {
        w.solve(&blk.data, g, mu);
        for noise in z_buf.iter_mut() {
            *noise = rng.normal_f64();
        }
        w.solve_upper(z_buf);
        for (z, &mean) in z_buf.iter_mut().zip(w.z.iter()) {
            *z += mean;
        }
        let dst = &mut out[g * k..(g + 1) * k];
        for (d, c) in dst.iter_mut().zip(w.coefficients(mu, z_buf)) {
            if !c.is_finite() {
                return Err("posterior precision is not finite".into());
            }
            *d = c;
        }
    }
    Ok(())
}

/// Draws the coefficients of every group from `N(m_g, P_g^-1)`, as
/// `mu + L0 (z + U^-1 noise)`.
pub(super) fn reconstruct_mv_block(
    blk: &BlockDiagMvStats,
    theta: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    let mut work_buf = Vec::new();
    let mut z_buf = Vec::new();
    let mut samples = vec![0.0; blk.group_count * blk.feature_dim];
    reconstruct_mv_block_into(blk, theta, rng, &mut work_buf, &mut z_buf, &mut samples)?;
    Ok(samples)
}

const OUTSIDE_SUPPORT: &str = "prior scales and sigma must be strictly positive and finite";

fn invert_lower(k: usize, lower: &[f64]) -> Vec<f64> {
    let mut inv = vec![0.0; k * k];
    for row in 0..k {
        let diag = lower[row * k + row];
        inv[row * k + row] = 1.0 / diag;
        for col in 0..row {
            let sum: f64 = (col..row)
                .map(|m| lower[row * k + m] * inv[m * k + col])
                .sum();
            inv[row * k + col] = -sum / diag;
        }
    }
    inv
}

/// Conditional mean and row-major precision of one group.
pub(super) type GroupMoments = (Vec<f64>, Vec<f64>);

/// Conditional mean and precision `P_g = L0^-T L0^-1 + X_g^T X_g / sigma^2` of every group.
pub(super) fn mv_conditional_moments(
    blk: &BlockDiagMvStats,
    theta: &[f64],
) -> Result<Vec<GroupMoments>, String> {
    let k = blk.feature_dim;
    let mut buffer = vec![0.0; workspace_len(k)];
    let mut w = Workspace::new(k, blk, theta, &mut buffer).ok_or(OUTSIDE_SUPPORT)?;
    let mu = blk.mu.as_slice(theta, k);
    let inv_l0 = invert_lower(k, w.l0);
    let mut out = Vec::with_capacity(blk.group_count);
    for g in 0..blk.group_count {
        w.solve(&blk.data, g, mu);
        let mean: Vec<f64> = w.coefficients(mu, w.z).collect();
        let r = blk.data.triangle(g);
        let mut precision = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let prior: f64 = (0..k).map(|m| inv_l0[m * k + i] * inv_l0[m * k + j]).sum();
                let data: f64 = (0..k)
                    .map(|m| r[m * (k + 1) + i] * w.inv_sigma * (r[m * (k + 1) + j] * w.inv_sigma))
                    .sum();
                precision[i * k + j] = prior + data;
            }
        }
        if mean.iter().chain(&precision).any(|v| !v.is_finite()) {
            return Err(format!("posterior precision is not finite for group {g}"));
        }
        out.push((mean, precision));
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
pub(super) fn bind_nc_mv_block(
    nc_mv: &BlockDiagNcMvElimination,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<BlockDiagNcMvStats, String> {
    let group_count = resolve_dim_len_checked(&plan.model, nc_mv.group_dim, &data.dim_sizes)?;
    let feature_dim = nc_mv.terms.len();
    let group_idx = match &nc_mv.obs_index {
        ObsIndexSpec::DirectPlate => (0..group_count).collect(),
        ObsIndexSpec::IndexedMap { obs_dim, .. } => {
            let obs_count = resolve_dim_len_checked(&plan.model, *obs_dim, &data.dim_sizes)?;
            let im_name = nc_mv
                .index_map_name
                .as_deref()
                .ok_or_else(|| "missing index map name".to_owned())?;
            bind_index_map(data, im_name, obs_count, &nc_mv.group_dim_name, group_count)?
        }
    };
    let obs_count = group_idx.len();

    let y_raw = data
        .reals
        .get(&nc_mv.obs_var_name)
        .ok_or_else(|| format!("missing observed data `{}`", nc_mv.obs_var_name))?;
    if y_raw.len() != obs_count {
        return Err(format!(
            "observed `{}` len {} != plate dim `{}` len {obs_count}",
            nc_mv.obs_var_name,
            y_raw.len(),
            nc_mv.obs_dim_name
        ));
    }

    let scale = bind_obs_scale(
        plan,
        nc_mv.obs_sd,
        nc_mv.group_dim,
        &nc_mv.obs_index,
        &group_idx,
        group_count,
        var_c_offset_map,
        data,
    )?;

    let mut cov_cols: Vec<Option<&[f64]>> = Vec::with_capacity(feature_dim);
    let mut eliminated_names = Vec::with_capacity(feature_dim);
    let mut prior_means = Vec::with_capacity(feature_dim);
    let mut prior_sds = Vec::with_capacity(feature_dim);

    for term in &nc_mv.terms {
        eliminated_names.push(term.eliminated_name.clone());
        let mu_ref = match term.prior_mean {
            Some(e) => resolve_scalar_expr(plan, e, var_c_offset_map, data)?,
            None => ScalarParamRef::Const(0.0),
        };
        let sd_ref = match term.prior_sd {
            Some(e) => resolve_scalar_expr(plan, e, var_c_offset_map, data)?,
            None => ScalarParamRef::Const(1.0),
        };
        prior_means.push(mu_ref);
        prior_sds.push(sd_ref);

        let col = match &term.covariate_name {
            Some(name) => {
                let vals = data
                    .reals
                    .get(name)
                    .ok_or_else(|| format!("missing covariate data `{name}`"))?;
                if vals.len() != obs_count {
                    return Err(format!(
                        "covariate `{name}` len {} != {obs_count}",
                        vals.len()
                    ));
                }
                if let Some((i, &v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                    return Err(format!("non-finite entry {v} in covariate `{name}` at {i}"));
                }
                Some(vals.as_slice())
            }
            None => None,
        };
        cov_cols.push(col);
    }

    let mut x_mat = Vec::with_capacity(obs_count * feature_dim);
    let mut y_vec = Vec::with_capacity(obs_count);
    let mut known_log_scale = 0.0_f64;
    for (obs_i, &yi) in y_raw.iter().enumerate() {
        if !yi.is_finite() {
            return Err(format!(
                "non-finite entry in `{}` at {obs_i}",
                nc_mv.obs_var_name
            ));
        }
        let inv_se = match &scale {
            ObsScale::Shared(_) => 1.0,
            ObsScale::Known(sds) => {
                known_log_scale += sds[obs_i].ln();
                1.0 / sds[obs_i]
            }
        };
        y_vec.push(yi * inv_se);
        for col in &cov_cols {
            let x_val = col.map_or(1.0, |c| c[obs_i]);
            x_mat.push(x_val * inv_se);
        }
    }

    Ok(BlockDiagNcMvStats {
        eliminated_names,
        group_count,
        feature_dim,
        data: CompressedGroups::new(feature_dim, group_count, &x_mat, &y_vec, &group_idx),
        prior_means,
        prior_sds,
        obs_sd: match scale {
            ObsScale::Shared(sd) => sd,
            ObsScale::Known(_) => ScalarParamRef::Const(1.0),
        },
        known_log_scale,
    })
}

/// Marginal log-density and exact gradient for a non-centered multi-block `BlockDiag(k)` block.
pub(super) fn nc_mv_block_val_grad(
    blk: &BlockDiagNcMvStats,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
) -> Result<f64, Outcome> {
    const STACK: usize = workspace_len(STACK_DIM) + 4 * STACK_DIM;
    let k = blk.feature_dim;
    let mut stack = [0.0; STACK];
    match k {
        2 => nc_val_grad(2, blk, theta, g_theta, site, &mut stack),
        3 => nc_val_grad(3, blk, theta, g_theta, site, &mut stack),
        STACK_DIM => nc_val_grad(STACK_DIM, blk, theta, g_theta, site, &mut stack),
        _ => {
            let mut heap = vec![0.0; workspace_len(k) + 4 * k];
            nc_val_grad(k, blk, theta, g_theta, site, &mut heap)
        }
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::cast_precision_loss)]
fn nc_val_grad(
    k: usize,
    blk: &BlockDiagNcMvStats,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
    buffer: &mut [f64],
) -> Result<f64, Outcome> {
    let (buffer, rest) = buffer.split_at_mut(workspace_len(k));
    let (mu, rest) = rest.split_at_mut(k);
    let (taus, rest) = rest.split_at_mut(k);
    let (g_mu, g_tau) = rest[..2 * k].split_at_mut(k);
    for r in 0..k {
        mu[r] = blk.prior_means[r].eval(theta);
        taus[r] = blk.prior_sds[r].eval(theta);
        if !mu[r].is_finite() || !taus[r].is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        g_mu[r] = 0.0;
        g_tau[r] = 0.0;
    }
    let sigma = blk.obs_sd.eval(theta);
    let Some(mut w) = Workspace::new_diagonal(k, taus, sigma, buffer) else {
        return Err(Outcome::OutsideSupport);
    };

    let mut count = 0.0;
    let mut ln_det = 0.0;
    let mut quad = 0.0;
    let mut residuals = 0.0;
    for (g, &n) in blk.data.n.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let fit = w.solve(&blk.data, g, mu);
        for i in 0..k {
            let pivot = w.pivot(i);
            if !pivot.is_finite() {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::NonPositiveDefinite,
                    message: format!("posterior precision is not finite for group {g}"),
                });
            }
            ln_det += pivot.ln();
            g_mu[i] += w.d_mu[i];
            g_tau[i] += w.d_mu[i] * w.z[i] - w.cross[i * k + i];
        }
        let rss_root = blk.data.rss_norm[g] * w.inv_sigma;
        let rss = rss_root * rss_root;
        quad += rss + fit.quad;
        residuals += rss + fit.fitted + fit.explained;
        count += n as f64;
    }

    for r in 0..k {
        blk.prior_means[r].add_grad(g_mu[r], g_theta);
        blk.prior_sds[r].add_grad(g_tau[r], g_theta);
    }
    if count > 0.0 {
        blk.obs_sd
            .add_grad((residuals - count) * w.inv_sigma, g_theta);
    }
    let ln_sigma = sigma.ln();
    Ok(-count * (HALF_LN_2PI + ln_sigma) - blk.known_log_scale - ln_det - 0.5 * quad)
}

/// Draws standardized `z_g = w.z + U^-1 eps` for every group `g` and writes directly into
/// `out_flat` (`k` contiguous blocks of length `group_count`), reusing scratch buffers.
#[allow(clippy::too_many_arguments)]
pub(super) fn reconstruct_nc_mv_block_into(
    blk: &BlockDiagNcMvStats,
    theta: &[f64],
    rng: &mut Substream,
    work_buf: &mut Vec<f64>,
    mu_buf: &mut Vec<f64>,
    tau_buf: &mut Vec<f64>,
    z_buf: &mut Vec<f64>,
    out_flat: &mut [f64],
) -> Result<(), String> {
    let k = blk.feature_dim;
    let groups = blk.group_count;
    debug_assert_eq!(out_flat.len(), k * groups);
    mu_buf.clear();
    mu_buf.extend(blk.prior_means.iter().map(|p| p.eval(theta)));
    tau_buf.clear();
    tau_buf.extend(blk.prior_sds.iter().map(|p| p.eval(theta)));
    let sigma = blk.obs_sd.eval(theta);
    work_buf.resize(workspace_len(k), 0.0);
    let mut w = Workspace::new_diagonal(k, tau_buf, sigma, work_buf).ok_or(OUTSIDE_SUPPORT)?;
    z_buf.resize(k, 0.0);
    for g in 0..groups {
        w.solve(&blk.data, g, mu_buf);
        for noise in z_buf.iter_mut() {
            *noise = rng.normal_f64();
        }
        w.solve_upper(z_buf);
        for r in 0..k {
            let val = w.z[r] + z_buf[r];
            if !val.is_finite() {
                return Err("non-centered posterior precision is not finite".into());
            }
            out_flat[r * groups + g] = val;
        }
    }
    Ok(())
}

/// Draws standardized `z_g = w.z + U^-1 eps` for every group `g` and scatters into
/// one `Vec<f64>` of length `group_count` per eliminated variable `r in 0..K`.
pub(super) fn reconstruct_nc_mv_block(
    blk: &BlockDiagNcMvStats,
    theta: &[f64],
    rng: &mut Substream,
) -> Result<Vec<Vec<f64>>, String> {
    let k = blk.feature_dim;
    let groups = blk.group_count;
    let mut work_buf = Vec::new();
    let mut mu_buf = Vec::new();
    let mut tau_buf = Vec::new();
    let mut z_buf = Vec::new();
    let mut flat = vec![0.0; k * groups];
    reconstruct_nc_mv_block_into(
        blk,
        theta,
        rng,
        &mut work_buf,
        &mut mu_buf,
        &mut tau_buf,
        &mut z_buf,
        &mut flat,
    )?;
    Ok((0..k)
        .map(|r| flat[r * groups..(r + 1) * groups].to_vec())
        .collect())
}

/// Conditional mean `m_z(g)` and standardized precision `P_z(g) = U_g^T U_g` of every group `g`.
pub(super) fn nc_mv_conditional_moments(
    blk: &BlockDiagNcMvStats,
    theta: &[f64],
) -> Result<Vec<GroupMoments>, String> {
    let k = blk.feature_dim;
    let stride = 2 * k + 1;
    let mu: Vec<f64> = blk.prior_means.iter().map(|p| p.eval(theta)).collect();
    let taus: Vec<f64> = blk.prior_sds.iter().map(|p| p.eval(theta)).collect();
    let sigma = blk.obs_sd.eval(theta);
    let mut buffer = vec![0.0; workspace_len(k)];
    let mut w = Workspace::new_diagonal(k, &taus, sigma, &mut buffer).ok_or(OUTSIDE_SUPPORT)?;
    let mut out = Vec::with_capacity(blk.group_count);
    for g in 0..blk.group_count {
        w.solve(&blk.data, g, &mu);
        let mean = w.z.to_vec();
        let mut precision = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut sum = 0.0;
                for m in 0..=i.min(j) {
                    sum += w.top[m * stride + i] * w.top[m * stride + j];
                }
                precision[i * k + j] = sum;
            }
        }
        if mean.iter().chain(&precision).any(|v| !v.is_finite()) {
            return Err(format!("posterior precision is not finite for group {g}"));
        }
        out.push((mean, precision));
    }
    Ok(out)
}

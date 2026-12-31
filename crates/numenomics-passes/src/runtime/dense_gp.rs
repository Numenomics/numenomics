//! Pass 4 certified dense RBF GP runtime evaluator, exact analytic gradients, and
//! brand-new non-deduplicating Matheron conditional sampler (`Numenomics/numenomics#186`).
//!
//! Strictly implements the formally proved semantics of `NumenomicsPPL.denseGp_sound`
//! (`pudding#149`):
//! - Prior covariance: `K = α² R_ℓ(X) + j I` with strictly positive, finite, scalar,
//!   `Stage::Data` jitter `j > 0` strictly outside `α²` (independent across duplicate rows!).
//! - Observation noise: `S = σ² I` with scalar `σ > 0` (jitter `j` is NEVER folded into `σ²`).
//! - Marginal evidence: `y ~ N(m, K + σ² I)`.
//! - Exact reverse-mode gradient (`NumenomicsPPL.DenseGp.Model.log_marginal_deriv`):
//!   - `∂_α C = 2 α R_ℓ = 2 K_signal / α` (strictly EXCLUDING jitter `j I`!)
//!   - `∂_ℓ C_{ij} = α² R_ℓ(X_i, X_j) ‖X_i - X_j‖² / ℓ³`
//!   - `∂_σ C = 2 σ I`
//!   - `∂_m log p = C⁻¹ (y - m)`
//! - Non-deduplicating Matheron conditional reconstruction (`NumenomicsPPL.DenseGp.matheron_map`):
//!   `f | y, θ = m + z₁ + K (K + σ² I)⁻¹ (y - m - (z₁ + z₂))`
//!   where `z₁ = L_K ε_f ~ N(0, K)` via unpivoted Cholesky of full SPD `K = α² R_ℓ + j I`
//!   and `z₂ = σ ε_y ~ N(0, σ² I)`. Coincident rows `X_i == X_j` are NEVER deduplicated.

#![forbid(unsafe_code)]

use super::BoundData;
use super::priors::{ScalarParamRef, resolve_scalar_expr};
use crate::dense_gp::DenseGpElimination;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_core::rng::Substream;
use numenomics_core::simd;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_core::vmath;
use numenomics_ir::linalg::{chol_inverse_sym_with_scratch, cholesky_f64};
use numenomics_model::{Atom, ExprId, ExprKind, FaultKind, Literal, Outcome, SourceSpan, VarId};
use std::collections::{BTreeMap, HashMap};

/// Prior mean representation `m(θ) ∈ R^N` for a certified dense GP block.
#[derive(Debug, Clone)]
pub(super) enum DenseGpMeanRef {
    /// Identically zero prior mean (`zeros(N)` or `0.0`).
    Zero,
    /// Constant scalar prior mean broadcast to all `N` rows.
    ConstScalar(f64),
    /// Constant `Stage::Data` vector prior mean of length `N`.
    ConstVec(Vec<f64>),
    /// Scalar state variable at `theta[offset]`, broadcast to all `N` rows.
    StateScalar(usize),
    /// 1D state vector at `theta[offset..offset + n]`.
    StateVec(usize),
}

impl DenseGpMeanRef {
    #[inline]
    fn eval_at(&self, theta: &[f64], i: usize) -> f64 {
        match self {
            Self::Zero => 0.0,
            Self::ConstScalar(c) => *c,
            Self::ConstVec(v) => v[i],
            Self::StateScalar(off) => theta[*off],
            Self::StateVec(off) => theta[*off + i],
        }
    }

    #[inline]
    fn add_grad(&self, grad_m: &[f64], g_theta: &mut [f64]) {
        match self {
            Self::Zero | Self::ConstScalar(_) | Self::ConstVec(_) => {}
            Self::StateScalar(off) => {
                g_theta[*off] += grad_m.iter().sum::<f64>();
            }
            Self::StateVec(off) => {
                for (i, &g) in grad_m.iter().enumerate() {
                    g_theta[*off + i] += g;
                }
            }
        }
    }
}

/// Precomputed data-bound representation of one certified Pass 4 dense RBF GP block.
#[derive(Debug, Clone)]
pub(super) struct DenseGpBlock {
    pub(super) eliminated_name: String,
    pub(super) n: usize,
    /// Row-major `n × n` pairwise squared Euclidean distances `‖X_i - X_j‖²`.
    /// Coincident inputs have `sq_dist[i * n + j] == 0.0` and are NEVER deduplicated.
    sq_dist: Vec<f64>,
    /// Bitwise-deduplicated off-diagonal (`i > j`) squared distances for batched SIMD `vmath::exp`.
    /// Only deduplicates redundant scalar `exp` evaluations (e.g. `n - 1` on a 1D uniform grid);
    /// coincident latent rows remain distinct in `K` with independent diagonal jitter `j I`.
    unique_sq: Vec<f64>,
    /// Packed lower-triangle (`i > j`) index into `unique_sq`.
    pair_unique_idx: Vec<usize>,
    /// Observed response vector `y` of length `n`.
    y: Vec<f64>,
    /// Strictly positive, finite, scalar `Stage::Data` jitter `j > 0` added outside `α²`.
    jitter: f64,
    prior_mean: DenseGpMeanRef,
    alpha: ScalarParamRef,
    ell: ScalarParamRef,
    sigma: ScalarParamRef,
}

/// Reusable scratch buffers for zero-allocation [`dense_gp_block_val_grad`] evaluation
/// (embedded inside [`super::ReducedScratch`]).
#[derive(Debug, Default, Clone)]
pub(super) struct DenseGpScratch {
    exp_args: Vec<f64>,
    exp_vals: Vec<f64>,
    r_mat: Vec<f64>,
    chol_c: Vec<f64>,
    c_inv: Vec<f64>,
    li_buf: Vec<f64>,
    resid: Vec<f64>,
}

impl DenseGpScratch {
    #[inline]
    fn ensure_dims(&mut self, n: usize, n_uniq: usize) {
        if self.exp_args.len() < n_uniq {
            self.exp_args.resize(n_uniq, 0.0);
            self.exp_vals.resize(n_uniq, 0.0);
        }
        let nn = n * n;
        if self.r_mat.len() < nn {
            self.r_mat.resize(nn, 0.0);
            self.chol_c.resize(nn, 0.0);
            self.c_inv.resize(nn, 0.0);
        }
        if self.resid.len() < n {
            self.resid.resize(n, 0.0);
        }
    }
}

/// Reusable scratch buffers for zero-allocation Matheron reconstruction.
#[derive(Debug, Default, Clone)]
pub(super) struct DenseGpMatheronScratch {
    exp_args: Vec<f64>,
    exp_vals: Vec<f64>,
    k_prior: Vec<f64>,
    chol_k: Vec<f64>,
    chol_c: Vec<f64>,
    z1: Vec<f64>,
    work: Vec<f64>,
}

impl DenseGpMatheronScratch {
    #[inline]
    fn ensure_dims(&mut self, n: usize, n_uniq: usize) {
        if self.exp_args.len() < n_uniq {
            self.exp_args.resize(n_uniq, 0.0);
            self.exp_vals.resize(n_uniq, 0.0);
        }
        let nn = n * n;
        if self.k_prior.len() < nn {
            self.k_prior.resize(nn, 0.0);
            self.chol_k.resize(nn, 0.0);
            self.chol_c.resize(nn, 0.0);
        }
        if self.z1.len() < n {
            self.z1.resize(n, 0.0);
            self.work.resize(n, 0.0);
        }
    }
}

/// Binds one certified [`DenseGpElimination`] to concrete data, validating strict positivity
/// and finiteness of `jitter`, `X`, and `y` at bind time.
pub(super) fn bind_dense_gp_block(
    elim: &DenseGpElimination,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<DenseGpBlock, String> {
    let n = resolve_dim_len_checked(&plan.model, elim.latent_dim, &data.dim_sizes)?;

    // 1. Load Stage::Data inputs `X` (`Real[N]` or `Real[N, D]`) and precompute `sq_dist`.
    let x_vals = data
        .reals
        .get(&elim.inputs_name)
        .ok_or_else(|| format!("missing data `{}` for dense GP inputs", elim.inputs_name))?;
    let feat_dim = if n == 0 {
        if !x_vals.is_empty() {
            return Err(format!(
                "dense GP inputs `{}` len {} != 0 for empty dim `{}`",
                elim.inputs_name,
                x_vals.len(),
                elim.latent_dim_name
            ));
        }
        1
    } else if x_vals.len() == n {
        1
    } else if x_vals.len().is_multiple_of(n) {
        x_vals.len() / n
    } else {
        return Err(format!(
            "dense GP inputs `{}` len {} is not a multiple of `{}` ({n})",
            elim.inputs_name,
            x_vals.len(),
            elim.latent_dim_name
        ));
    };
    if let Some(pos) = x_vals.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "non-finite entry in dense GP inputs `{}` at index {pos}",
            elim.inputs_name
        ));
    }
    let mut sq_dist = vec![0.0_f64; n * n];
    // Bitwise-deduplicate off-diagonal squared distances so batched SIMD `vmath::exp`
    // computes each distinct distance once per evaluation (e.g. `n - 1` on a 1D uniform grid).
    let mut unique_sq = Vec::new();
    let mut bit_to_idx: HashMap<u64, usize> = HashMap::new();
    let mut pair_unique_idx = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)) / 2);
    for i in 0..n {
        for j in 0..i {
            let mut acc = 0.0_f64;
            for f in 0..feat_dim {
                let d = x_vals[i * feat_dim + f] - x_vals[j * feat_dim + f];
                acc += d * d;
            }
            sq_dist[i * n + j] = acc;
            sq_dist[j * n + i] = acc;
            let idx = *bit_to_idx.entry(acc.to_bits()).or_insert_with(|| {
                let id = unique_sq.len();
                unique_sq.push(acc);
                id
            });
            pair_unique_idx.push(idx);
        }
    }

    // 2. Load Stage::Data observations `y` (`Real[N]`).
    let y_vals = data
        .reals
        .get(&elim.obs_var_name)
        .ok_or_else(|| format!("missing data `{}` for dense GP response", elim.obs_var_name))?;
    if y_vals.len() != n {
        return Err(format!(
            "dense GP response `{}` len {} != `{}` ({n})",
            elim.obs_var_name,
            y_vals.len(),
            elim.latent_dim_name
        ));
    }
    if let Some(pos) = y_vals.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "non-finite entry in dense GP response `{}` at index {pos}",
            elim.obs_var_name
        ));
    }

    // 3. Resolve strictly positive, finite, scalar Stage::Data jitter `j` (independent of θ).
    let jitter = resolve_data_stage_jitter(plan, elim.jitter_expr, data)?;
    if !(jitter > 0.0 && jitter.is_finite()) {
        return Err(format!(
            "dense GP jitter must be strictly positive and finite, got {jitter}"
        ));
    }

    // 4. Resolve prior mean `m(θ)` and scalar hyperparameters `(alpha, ell, sigma)`.
    let prior_mean = resolve_prior_mean(plan, elim.prior_mean, n, var_c_offset_map, data)?;
    let alpha = resolve_scalar_expr(plan, elim.amplitude_expr, var_c_offset_map, data)?;
    let ell = resolve_scalar_expr(plan, elim.lengthscale_expr, var_c_offset_map, data)?;
    let sigma = resolve_scalar_expr(plan, elim.obs_sd, var_c_offset_map, data)?;

    Ok(DenseGpBlock {
        eliminated_name: elim.eliminated_name.clone(),
        n,
        sq_dist,
        unique_sq,
        pair_unique_idx,
        y: y_vals.clone(),
        jitter,
        prior_mean,
        alpha,
        ell,
        sigma,
    })
}

fn resolve_data_stage_jitter(
    plan: &CompiledPlan,
    expr: ExprId,
    data: &BoundData,
) -> Result<f64, String> {
    let d = &plan.post_constrained;
    let mut cur = expr;
    for _ in 0..32 {
        let node = d
            .exprs
            .get(cur)
            .ok_or_else(|| format!("dangling dense GP jitter expression {cur:?}"))?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } if dims.is_empty() => return Ok(*v),
            #[allow(clippy::cast_precision_loss)]
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } if dims.is_empty() => return Ok(*v as f64),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } if dims.is_empty() => {
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    let vals = data
                        .reals
                        .get(&dv.name)
                        .ok_or_else(|| format!("missing data `{}` for dense GP jitter", dv.name))?;
                    if vals.len() != 1 {
                        return Err(format!(
                            "dense GP jitter `{}` must be scalar (len 1), got len {}",
                            dv.name,
                            vals.len()
                        ));
                    }
                    return Ok(vals[0]);
                }
                if let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid)
                    && let Some(init) = det.init
                {
                    cur = init;
                    continue;
                }
                return Err(format!(
                    "dense GP jitter {vid:?} must be a Stage::Data scalar, not a parameter"
                ));
            }
            _ => {
                return Err(format!(
                    "unsupported dense GP jitter expression {cur:?}; must be a Stage::Data scalar"
                ));
            }
        }
    }
    Err("dense GP jitter resolution exceeded depth limit".into())
}

fn resolve_prior_mean(
    plan: &CompiledPlan,
    expr: ExprId,
    n: usize,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<DenseGpMeanRef, String> {
    let d = &plan.post_constrained;
    match d.exprs.get(expr).map(|node| &node.kind) {
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Real(v),
                }
                | Atom::Const(Literal::Real(v)),
            ..
        }) => {
            if !v.is_finite() {
                return Err(format!("non-finite dense GP prior mean constant {v}"));
            }
            if *v == 0.0 {
                Ok(DenseGpMeanRef::Zero)
            } else {
                Ok(DenseGpMeanRef::ConstScalar(*v))
            }
        }
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Int(v),
                }
                | Atom::Const(Literal::Int(v)),
            ..
        }) => {
            if *v == 0 {
                Ok(DenseGpMeanRef::Zero)
            } else {
                Ok(DenseGpMeanRef::ConstScalar(*v as f64))
            }
        }
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => {
            if let Some(sv) = d.state_vars.iter().find(|v| v.id == *vid) {
                let &off = var_c_offset_map
                    .get(vid)
                    .ok_or_else(|| format!("missing state offset for prior mean `{}`", sv.name))?;
                if sv.ty.dims.is_empty() {
                    return Ok(DenseGpMeanRef::StateScalar(off));
                }
                if sv.ty.dims.len() == 1 {
                    return Ok(DenseGpMeanRef::StateVec(off));
                }
            }
            if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                let vals = data
                    .reals
                    .get(&dv.name)
                    .ok_or_else(|| format!("missing data `{}` for dense GP prior mean", dv.name))?;
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(format!(
                        "non-finite entry in dense GP prior mean `{}`",
                        dv.name
                    ));
                }
                if dv.ty.dims.is_empty() && vals.len() == 1 {
                    return Ok(if vals[0] == 0.0 {
                        DenseGpMeanRef::Zero
                    } else {
                        DenseGpMeanRef::ConstScalar(vals[0])
                    });
                }
                if dv.ty.dims.len() == 1 && vals.len() == n {
                    return Ok(DenseGpMeanRef::ConstVec(vals.clone()));
                }
            }
            Err(format!(
                "unsupported dense GP prior mean variable {vid:?} (expected scalar or 1D real[N])"
            ))
        }
        _ => Err(format!(
            "unsupported dense GP prior mean expression {expr:?}"
        )),
    }
}

/// Forward-substitutes `L x = x` in place for lower-triangular `L` (`n × n`, row-major).
#[inline]
fn solve_lower_in_place(n: usize, l: &[f64], x: &mut [f64]) -> bool {
    for i in 0..n {
        let row = &l[i * n..];
        let s = x[i] - simd::dot(&row[..i], &x[..i]);
        let diag = row[i];
        if !(diag > 0.0 && diag.is_finite()) {
            return false;
        }
        x[i] = s / diag;
    }
    true
}

/// Back-substitutes `L^T x = x` in place for lower-triangular `L` (`n × n`, row-major)
/// using contiguous row-major SAXPY updates (zero strided column accesses).
#[inline]
fn solve_upper_t_in_place(n: usize, l: &[f64], x: &mut [f64]) -> bool {
    for j in (0..n).rev() {
        let row = &l[j * n..];
        let diag = row[j];
        if !(diag > 0.0 && diag.is_finite()) {
            return false;
        }
        let xj = x[j] / diag;
        x[j] = xj;
        let row_prefix = &row[..j];
        let x_prefix = &mut x[..j];
        for i in 0..j {
            x_prefix[i] -= row_prefix[i] * xj;
        }
    }
    true
}

/// Evaluates the exact marginal log-density `log N(y | m, α² R_ℓ(X) + j I + σ² I)` and
/// accumulates exact analytic gradients into `g_theta` matching `DenseGp.Model.log_marginal_deriv`.
///
/// Reuses all matrix/vector buffers from `scratch` and dispatches Cholesky + symmetric
/// inverse to `faer` (`Par::Seq` + reused `MemBuffer`) for `n >= 32` for zero steady-state
/// heap allocations.
///
/// **Contract Point 5:** `∂_α C = 2 α R_ℓ = 2 K_signal / α` differentiates ONLY the signal
/// covariance `α² R_ℓ` and strictly excludes the data-stage jitter `j I`!
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn dense_gp_block_val_grad(
    blk: &DenseGpBlock,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
    scratch: &mut DenseGpScratch,
) -> Result<f64, Outcome> {
    let alpha = blk.alpha.eval(theta);
    let ell = blk.ell.eval(theta);
    let sigma = blk.sigma.eval(theta);
    if !(alpha > 0.0
        && alpha.is_finite()
        && ell > 0.0
        && ell.is_finite()
        && sigma > 0.0
        && sigma.is_finite())
    {
        return Err(Outcome::OutsideSupport);
    }

    let n = blk.n;
    if n == 0 {
        return Ok(0.0);
    }

    let n_uniq = blk.unique_sq.len();
    let nn = n * n;
    scratch.ensure_dims(n, n_uniq);

    let a2 = alpha * alpha;
    let ell2 = ell * ell;
    let neg_inv_2ell2 = -0.5 / ell2;
    let inv_ell3 = 1.0 / (ell2 * ell);
    let diag_extra = blk.jitter + sigma * sigma;

    // 1. Batch-evaluate `exp(-0.5 * sq_dist / ell^2)` over deduplicated unique off-diagonal
    //    distances via SIMD `vmath::exp`, then scatter lower triangles of `R` and
    //    `C = α² R + (j + σ²) I` (both `cholesky_f64` paths read only the lower triangle).
    for (dst, &d) in scratch.exp_args[..n_uniq].iter_mut().zip(&blk.unique_sq) {
        *dst = neg_inv_2ell2 * d;
    }
    vmath::exp(&scratch.exp_args[..n_uniq], &mut scratch.exp_vals[..n_uniq]);

    let exp_vals = &scratch.exp_vals[..n_uniq];
    let r_mat = &mut scratch.r_mat[..nn];
    let chol_c = &mut scratch.chol_c[..nn];
    let diag_c = a2 + diag_extra;
    let mut pair = 0_usize;
    for i in 0..n {
        let row = i * n;
        r_mat[row + i] = 1.0;
        chol_c[row + i] = diag_c;
        for j in 0..i {
            let r_ij = exp_vals[blk.pair_unique_idx[pair]];
            pair += 1;
            r_mat[row + j] = r_ij;
            chol_c[row + j] = a2 * r_ij;
        }
    }

    // 1b. Tiny-jitter / extreme-amplitude SPD guard for `K = α² R_ℓ + j I`:
    //     When `j < n * α² * 1e-8`, f64 rounding can cause `K` to lose Cholesky positive
    //     definiteness even while `C = K + σ² I` remains numerically PD. Without adding any
    //     silent extra jitter (preserving the exact certified law), verify `cholesky_f64(K)`
    //     here (reusing `scratch.c_inv` before Step 4) and reject non-PD `K` as
    //     `Outcome::OutsideSupport` (-inf) during sampling so no accepted draw can ever abort
    //     post-sampling Matheron reconstruction!
    if blk.jitter < (n as f64) * a2 * 1e-8 {
        let chol_k = &mut scratch.c_inv[..nn];
        let diag_k = a2 + blk.jitter;
        for i in 0..n {
            let row = i * n;
            chol_k[row + i] = diag_k;
            for j in 0..i {
                chol_k[row + j] = a2 * r_mat[row + j];
            }
        }
        if cholesky_f64(chol_k, n).is_err() {
            return Err(Outcome::OutsideSupport);
        }
    }

    // 2. Cholesky-factorize `C = L_C L_C^T` via `faer` blocked LLT (`Par::Seq` + reused
    //    `MemBuffer` for `n >= 32`) or `simd::cholesky_in_place` (`n < 32`).
    if cholesky_f64(chol_c, n).is_err() {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: format!(
                "dense GP marginal covariance C is not positive definite for `{}`",
                blk.eliminated_name
            ),
        });
    }

    // 3. Solve `L_C u = y - m` and `L_C^T a = u` -> `a = C^{-1} (y - m)`.
    let resid = &mut scratch.resid[..n];
    for (i, dst) in resid.iter_mut().enumerate() {
        let r = blk.y[i] - blk.prior_mean.eval_at(theta, i);
        if !r.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: format!("non-finite dense GP residual at index {i}"),
            });
        }
        *dst = r;
    }
    if !solve_lower_in_place(n, chol_c, resid) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "dense GP forward solve failed".into(),
        });
    }
    let mut log_det_half = 0.0_f64;
    for i in 0..n {
        log_det_half += chol_c[i * n + i].ln();
    }
    let quad = simd::dot(resid, resid);
    let logp = -(n as f64) * HALF_LN_2PI - log_det_half - 0.5 * quad;

    if !solve_upper_t_in_place(n, chol_c, resid) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "dense GP back solve failed".into(),
        });
    }

    // 4. Compute symmetric `C^{-1} = L_C^{-T} L_C^{-1}` via `faer` blocked LLT inverse
    //    (`Par::Seq` + reused `MemBuffer` for `n >= 32`) or zero-alloc SIMD kernel (`n < 32`).
    chol_inverse_sym_with_scratch(chol_c, n, &mut scratch.li_buf, &mut scratch.c_inv[..nn]);

    // 5. Exact directional derivatives (`DenseGp.Model.log_marginal_deriv`):
    //    `d_theta log p = 0.5 * tr((a a^T - C^{-1}) d_theta C) + dm^T a`
    //    with `d_alpha C = 2 alpha R_ell` (STRICTLY WITHOUT JITTER!).
    let a = &scratch.resid[..n];
    let c_inv = &scratch.c_inv[..nn];
    let r_mat = &scratch.r_mat[..nn];
    let sq_dist = &blk.sq_dist;

    let mut sum_diag_w = 0.0_f64;
    let mut sum_off_r = 0.0_f64;
    let mut sum_off_rd = 0.0_f64;

    for i in 0..n {
        let ai = a[i];
        let row = i * n;
        // Diagonal term `(i, i)`: `R[i, i] = 1`, `sq_dist[i, i] = 0`, `d_alpha C_ii = 2*alpha`, `d_sigma C_ii = 2*sigma`.
        sum_diag_w += ai * ai - c_inv[row + i];

        // Strictly lower-triangular terms `(i, j)` with `j < i` (doubled by symmetry, cancelling `0.5`).
        let c_inv_row = &c_inv[row..row + i];
        let r_row = &r_mat[row..row + i];
        let sq_row = &sq_dist[row..row + i];
        let a_prefix = &a[..i];
        for j in 0..i {
            let off_w = ai * a_prefix[j] - c_inv_row[j];
            let r_ij = r_row[j];
            sum_off_r += off_w * r_ij;
            sum_off_rd += off_w * (r_ij * sq_row[j]);
        }
    }

    let g_alpha = alpha * (sum_diag_w + 2.0 * sum_off_r);
    let g_ell = (a2 * inv_ell3) * sum_off_rd;
    let g_sigma = sigma * sum_diag_w;

    blk.alpha.add_grad(g_alpha, g_theta);
    blk.ell.add_grad(g_ell, g_theta);
    blk.sigma.add_grad(g_sigma, g_theta);
    blk.prior_mean.add_grad(a, g_theta);

    Ok(logp)
}

/// Computes the cancellation-free, non-squaring QR factorization of the exact conditional
/// posterior `f | y, θ ~ N(mu_post, F F^T)` under `K = α² R_ℓ(X) + j I` and `S = σ² I`.
///
/// Forms `K = L_K L_K^T`, then rotates `[I_n | 0; L_K / σ | (y - m) / σ]` by orthogonal Givens
/// rotations into `[U | c; 0 | ρ]` so that `U^T U = I_n + (1/σ²) L_K^T L_K` without ever
/// squaring the condition number of `L_K / σ` or subtracting `K - V^T V`.
///
/// Returns `(mu_post, factor_f, log_det_half)` where:
/// - `mu_post = m + L_K U^{-1} c` (length `n`)
/// - `factor_f = L_K U^{-1}` (`n × n`, row-major, so `F F^T = cov_post`)
/// - `log_det_half = sum_i (ln(L_K[i, i]) - ln(U[i, i])) = 0.5 * log det(cov_post)`
pub(super) fn dense_gp_conditional_factor(
    blk: &DenseGpBlock,
    theta: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let alpha = blk.alpha.eval(theta);
    let ell = blk.ell.eval(theta);
    let sigma = blk.sigma.eval(theta);
    if !(alpha > 0.0
        && alpha.is_finite()
        && ell > 0.0
        && ell.is_finite()
        && sigma > 0.0
        && sigma.is_finite())
    {
        return Err("dense GP hyperparameters outside positive support".into());
    }
    let n = blk.n;
    if n == 0 {
        return Ok((Vec::new(), Vec::new(), 0.0));
    }

    let a2 = alpha * alpha;
    let ell2 = ell * ell;
    let inv_sigma = 1.0 / sigma;

    // 1. Exact prior `K = α² R_ℓ + j I = L_K L_K^T`.
    let neg_inv_2ell2 = -0.5 / ell2;
    let mut chol_k = vec![0.0_f64; n * n];
    for i in 0..n {
        chol_k[i * n + i] = a2 + blk.jitter;
        for j in 0..i {
            let val = a2 * (neg_inv_2ell2 * blk.sq_dist[i * n + j]).exp();
            chol_k[i * n + j] = val;
            chol_k[j * n + i] = val;
        }
    }
    cholesky_f64(&mut chol_k, n)
        .map_err(|_| "dense GP prior covariance K is not positive definite".to_owned())?;

    // 2. QR-absorb `[L_K / σ | (y - m) / σ]` into `[I_n | 0]` via Givens rotations -> `[U | c]`.
    let stride = n + 1;
    let mut top = vec![0.0_f64; n * stride];
    for i in 0..n {
        top[i * stride + i] = 1.0;
    }
    let mut row = vec![0.0_f64; stride];
    for i in 0..n {
        row.fill(0.0);
        for j in 0..=i {
            row[j] = chol_k[i * n + j] * inv_sigma;
        }
        row[n] = (blk.y[i] - blk.prior_mean.eval_at(theta, i)) * inv_sigma;
        for p in 0..n {
            let low_val = row[p];
            if low_val == 0.0 {
                continue;
            }
            let pivot = top[p * stride + p];
            let norm = pivot.hypot(low_val);
            let cos_r = pivot / norm;
            let sin_r = low_val / norm;
            let top_row = &mut top[p * stride..(p + 1) * stride];
            top_row[p] = norm;
            row[p] = 0.0;
            for col in (p + 1)..stride {
                let up = top_row[col];
                let low = row[col];
                top_row[col] = cos_r * up + sin_r * low;
                row[col] = cos_r * low - sin_r * up;
            }
        }
    }

    // Extract upper-triangular `U` and `c`, and solve `U z_star = c`.
    let mut z_star = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = top[i * stride + n];
        for j in (i + 1)..n {
            s -= top[i * stride + j] * z_star[j];
        }
        let diag = top[i * stride + i];
        if !(diag > 0.0 && diag.is_finite()) {
            return Err("dense GP QR factor U has non-positive diagonal".into());
        }
        z_star[i] = s / diag;
    }

    // 3. `mu_post = m + L_K z_star` and `log_det_half = sum_i (ln(L_K[i, i]) - ln(U[i, i]))`.
    let mut mu_post = vec![0.0_f64; n];
    let mut log_det_half = 0.0_f64;
    for i in 0..n {
        let mut s = blk.prior_mean.eval_at(theta, i);
        for j in 0..=i {
            s += chol_k[i * n + j] * z_star[j];
        }
        mu_post[i] = s;
        log_det_half += chol_k[i * n + i].ln() - top[i * stride + i].ln();
    }

    // 4. `F = L_K U^{-1}`: row `i` solves `U^T f_i = L_K[i, :]^T` (forward substitution since `U^T` is lower!).
    let mut factor_f = vec![0.0_f64; n * n];
    for i in 0..n {
        let row_f = &mut factor_f[i * n..(i + 1) * n];
        row_f[..=i].copy_from_slice(&chol_k[(i * n)..=(i * n + i)]);
        for col in 0..n {
            let mut s = row_f[col];
            for k in 0..col {
                s -= top[k * stride + col] * row_f[k];
            }
            row_f[col] = s / top[col * stride + col];
        }
    }

    Ok((mu_post, factor_f, log_det_half))
}

/// Evaluates exact conditional posterior moments `(mu_post, cov_post)` of `f | y, θ`
/// under the TRUE prior `K = α² R_ℓ(X) + j I` and observation noise `S = σ² I`:
/// - `mu_post = m + K (K + σ² I)^{-1} (y - m)`
/// - `cov_post = K - K (K + σ² I)^{-1} K = F F^T`
pub(super) fn dense_gp_conditional_moments(
    blk: &DenseGpBlock,
    theta: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (mu_post, factor_f, _) = dense_gp_conditional_factor(blk, theta)?;
    let n = blk.n;
    let mut cov_post = vec![0.0_f64; n * n];
    for i in 0..n {
        let fi = &factor_f[i * n..(i + 1) * n];
        for j in 0..=i {
            let fj = &factor_f[j * n..(j + 1) * n];
            let mut dot_ij = 0.0_f64;
            for (&x, &y) in fi.iter().zip(fj) {
                dot_ij += x * y;
            }
            cov_post[i * n + j] = dot_ij;
            cov_post[j * n + i] = dot_ij;
        }
    }
    Ok((mu_post, cov_post))
}

/// Brand-new, dedicated, non-deduplicating Matheron conditional sampler matching
/// `NumenomicsPPL.DenseGp.matheron_map` (`pudding#149`).
///
/// Draws `f | y, θ` directly from the exact conditional law of
/// `f ~ N(m, K)` (`K = α² R_ℓ(X) + j I`, `j > 0`) and `y | f ~ N(f, σ² I)`:
/// 1. Factorizes full SPD `K = L_K L_K^T` via unpivoted Cholesky (NO deduplication of
///    coincident inputs `X_i == X_j` — independent jitter `j > 0` keeps `K` strictly PD!).
/// 2. Draws `z₁ = L_K ε_f ~ N(0, K)` and `z₂ = σ ε_y ~ N(0, σ² I)` independently.
/// 3. Solves `(K + σ² I) w = y - m - (z₁ + z₂)` via `L_C`.
/// 4. Returns `f = m + z₁ + K w` using the TRUE `K = α² R_ℓ + j I` (jitter is NEVER
///    folded into `σ²`).
pub(super) fn reconstruct_dense_gp_matheron_into(
    blk: &DenseGpBlock,
    theta: &[f64],
    rng: &mut Substream,
    scratch: &mut DenseGpMatheronScratch,
    out: &mut [f64],
) -> Result<(), String> {
    let n = blk.n;
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return Ok(());
    }

    let alpha = blk.alpha.eval(theta);
    let ell = blk.ell.eval(theta);
    let sigma = blk.sigma.eval(theta);
    if !(alpha > 0.0
        && alpha.is_finite()
        && ell > 0.0
        && ell.is_finite()
        && sigma > 0.0
        && sigma.is_finite())
    {
        return Err(
            "dense GP hyperparameters outside positive support during reconstruction".into(),
        );
    }

    let a2 = alpha * alpha;
    let ell2 = ell * ell;
    let neg_inv_2ell2 = -0.5 / ell2;
    let s2 = sigma * sigma;

    let n_uniq = blk.unique_sq.len();
    let nn = n * n;
    scratch.ensure_dims(n, n_uniq);

    // 1. Construct exact prior covariance `K = α² R_ℓ(X) + j I` and marginal `C = K + σ² I`
    //    using batched SIMD `vmath::exp` over deduplicated unique off-diagonal distances.
    for (dst, &d) in scratch.exp_args[..n_uniq].iter_mut().zip(&blk.unique_sq) {
        *dst = neg_inv_2ell2 * d;
    }
    vmath::exp(&scratch.exp_args[..n_uniq], &mut scratch.exp_vals[..n_uniq]);

    let exp_vals = &scratch.exp_vals[..n_uniq];
    let diag_k = a2 + blk.jitter;
    let diag_c = diag_k + s2;
    let mut pair = 0_usize;
    for i in 0..n {
        let row = i * n;
        scratch.k_prior[row + i] = diag_k;
        scratch.chol_k[row + i] = diag_k;
        scratch.chol_c[row + i] = diag_c;
        for j in 0..i {
            let off_k = a2 * exp_vals[blk.pair_unique_idx[pair]];
            pair += 1;
            scratch.k_prior[row + j] = off_k;
            scratch.k_prior[j * n + i] = off_k;
            scratch.chol_k[row + j] = off_k;
            scratch.chol_c[row + j] = off_k;
        }
    }

    // 2. Factorize `K = L_K L_K^T` (strictly PD via positive data-stage jitter `j > 0`, NO dedup!)
    //    and `C = L_C L_C^T`.
    cholesky_f64(&mut scratch.chol_k[..nn], n).map_err(|_| {
        format!(
            "dense GP prior covariance K is not positive definite during Matheron reconstruction of `{}`",
            blk.eliminated_name
        )
    })?;
    cholesky_f64(&mut scratch.chol_c[..nn], n).map_err(|_| {
        format!(
            "dense GP marginal covariance C is not positive definite during Matheron reconstruction of `{}`",
            blk.eliminated_name
        )
    })?;

    // 3. Draw `eps_f ~ N(0, I_n)` into `work`, then compute centered prior draw `z1 = L_K * eps_f`.
    for eps in &mut scratch.work[..n] {
        *eps = rng.normal_f64();
    }
    for i in 0..n {
        let row = &scratch.chol_k[(i * n)..=(i * n + i)];
        scratch.z1[i] = simd::dot(row, &scratch.work[..=i]);
    }

    // 4. Draw `z2 = sigma * eps_y ~ N(0, sigma^2 I_n)` and form simulated residual
    //    `r = y - m - (z1 + z2)` directly in `work`.
    for i in 0..n {
        let m_i = blk.prior_mean.eval_at(theta, i);
        let z2_i = sigma * rng.normal_f64();
        scratch.work[i] = blk.y[i] - m_i - (scratch.z1[i] + z2_i);
    }

    // 5. Solve `C w = r` in place (`w = (K + sigma^2 I)^{-1} (y - m - (z1 + z2))`).
    if !solve_lower_in_place(n, &scratch.chol_c[..nn], &mut scratch.work[..n])
        || !solve_upper_t_in_place(n, &scratch.chol_c[..nn], &mut scratch.work[..n])
    {
        return Err("dense GP Matheron linear solve failed".into());
    }

    // 6. Apply Matheron update `f = m + z1 + K w` using the TRUE `K = alpha^2 R_ell + j I`.
    for (i, dst) in out.iter_mut().enumerate() {
        let row = &scratch.k_prior[i * n..i * n + n];
        let corr = simd::dot(row, &scratch.work[..n]);
        let val = blk.prior_mean.eval_at(theta, i) + scratch.z1[i] + corr;
        if !val.is_finite() {
            return Err(format!(
                "non-finite Matheron reconstruction for `{}[{i}]`: {val}",
                blk.eliminated_name
            ));
        }
        *dst = val;
    }

    Ok(())
}

/// Convenience allocating wrapper around [`reconstruct_dense_gp_matheron_into`].
pub(super) fn reconstruct_dense_gp_matheron(
    blk: &DenseGpBlock,
    theta: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    let mut scratch = DenseGpMatheronScratch::default();
    let mut out = vec![0.0_f64; blk.n];
    reconstruct_dense_gp_matheron_into(blk, theta, rng, &mut scratch, &mut out)?;
    Ok(out)
}

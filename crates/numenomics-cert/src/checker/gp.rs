//! Pass 4 Gaussian process marginalization verifiers: dense RBF GP (`DenseGp`)
//! and 2D separable Kronecker GP (`KroneckerGp`).

use super::expr_walk::{
    collect_expr_vars, dense_gp_expr_dims, expr_has_free_plate_index, expr_refs_var,
    factor_refs_var, is_algebraically_positive, is_const_num, is_const_real_val, is_direct_var_ref,
    is_plate_gather, support_bounds_ref_var, var_has_nonneg_lower_support,
};
use super::frame::{
    CertError, FrameDetVars, ensure_exprs_preserved, ensure_frame_preserved,
    ensure_fresh_factor_id, extract_raw_marginal_potential, find_factor,
};
use crate::cert::{
    CirculantGpWitness, DenseGpWitness, KERNEL_CIRCULANT_GP_WHITEN, KERNEL_DENSE_GP_MARGINAL,
    KERNEL_DENSE_GP_MATHERON, KERNEL_KRONECKER_GP_MARGINAL, KERNEL_KRONECKER_GP_RECONSTRUCT,
    KroneckerGpWitness,
};
use crate::tono::{dense_gp_positivity_obligation, replay_tono_cert};
use numenomics_core::circulant_gp::{MAX_CIRCULANT_EMBED_AXIS, MAX_CIRCULANT_EMBED_TOTAL};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, Dtype, ExprId, ExprKind, FactorKind, FactorRole,
    GpKernel, LinOp, Literal, MapOp, Size, Stage, Support, VarId, VarKind,
};
use std::collections::BTreeSet;

/// Verifies Pass 4 certified dense RBF GP elimination (`NumenomicsPPL.denseGp_sound`).
///
/// Strictly enforces Astra+Opus's 5-point Lean 4 contract (`pudding#149`):
/// 1. Strictly positive, scalar, `Stage::Data` jitter strictly outside amplitude (`K = α² R_ℓ + j I`),
///    independent of `θ` (rejects zero jitter, parameter-stage jitter, vector jitter, and `α²(R_ℓ + j I)`).
/// 2. Certified Lean subset: RBF kernel, `Stage::Data` `X` (`Real[N]` or `Real[N, D]`) and `y` (`Real[N]`),
///    1 observation per latent row (`H = I`, no offsets/scales/modifiers), and scalar observation noise `σ > 0`.
/// 3. Exhaustiveness across all surviving pre factors, deterministics, and support bounds.
/// 4. Tono Farkas positivity replay (`jitter > 0, ell > 0, sigma > 0 |- jitter + 1/ell^2 + 1/sigma^2 > 0`).
/// 5. Canonical post-density marginal (`KERNEL_DENSE_GP_MARGINAL`) and non-deduplicating Matheron
///    reconstruction (`KERNEL_DENSE_GP_MATHERON`) keeping `jitter_expr` and `obs_sd` strictly separate
///    (never folding jitter into observation noise).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_dense_gp(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &DenseGpWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidDenseGp(msg);

    // 1. Latent dim exists and eliminated_var is unconstrained Real[latent_dim] in state_vars.
    if !pre.dims.iter().any(|d| d.id == w.latent_dim) {
        return Err(invalid(format!("unknown latent_dim {:?}", w.latent_dim)));
    }
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.kind != VarKind::Param
        || elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims.as_slice() != [w.latent_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Param Real[latent_dim] with Support::Real".into(),
        ));
    }

    // 2. Frame (`dims`, `data_vars`, `deterministic_vars`, `user_odes`, `exprs`) preserved;
    //    `post.state_vars == pre \ {eliminated_var}`.
    ensure_frame_preserved(pre, post, FrameDetVars::Unchanged, invalid)?;
    let expected_surviving: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_surviving {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Prior factor matches unmodified unplated `f ~ mv_normal(prior_mean, prior_covariance)`.
    if w.prior_factor_id == w.obs_factor_id {
        return Err(invalid(
            "prior_factor_id and obs_factor_id must be distinct".into(),
        ));
    }
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("dense GP prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::MvNormal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates.is_empty()
            && args.as_slice() == [w.prior_mean, w.prior_covariance]
            && is_direct_var_ref(pre, *value, w.eliminated_var) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "dense GP prior must be unmodified unplated Latent MvNormal(prior_mean, prior_covariance) on eliminated_var"
                    .into(),
            ));
        }
    }

    // 4. Prior mean m(theta) is free of eliminated_var, plate-free, and scalar or [latent_dim].
    if expr_refs_var(pre, w.prior_mean, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if expr_has_free_plate_index(pre, w.prior_mean) {
        return Err(invalid(
            "prior_mean must not contain free plate indices".into(),
        ));
    }
    let Some(mean_dims) = dense_gp_expr_dims(pre, w.prior_mean) else {
        return Err(invalid("could not determine shape of prior_mean".into()));
    };
    if !mean_dims.is_empty() && mean_dims.as_slice() != [w.latent_dim] {
        return Err(invalid(format!(
            "prior_mean shape {mean_dims:?} must be scalar [] or [{:?}]",
            w.latent_dim
        )));
    }

    // 5. Contract Points 1 & 2: covariance K resolves strictly to top-level
    //    `LinOp::Sum([LinOp::Kernel(Rbf, X, [alpha, ell]), LinOp::Diag(j, N)])`
    //    (in either order, NEVER inside `LinOp::Scale`!).
    let cov_resolved = resolve_det_expr_acyclic(pre, w.prior_covariance)
        .ok_or_else(|| invalid("cyclic or dangling prior_covariance reference".into()))?;
    let Some(ExprKind::LinOp(LinOp::Sum(terms))) = pre.exprs.get(cov_resolved).map(|n| &n.kind)
    else {
        return Err(invalid(
            "prior_covariance must resolve to top-level LinOp::Sum([Kernel(Rbf), Diag(jitter)]) outside amplitude"
                .into(),
        ));
    };
    if terms.len() != 2 {
        return Err(invalid(format!(
            "prior_covariance LinOp::Sum must have exactly 2 terms (RBF kernel + scalar jitter diag), found {}",
            terms.len()
        )));
    }
    let matched_pair = match (&terms[0], &terms[1]) {
        (
            LinOp::Kernel {
                dim: k_dim,
                kernel: GpKernel::Rbf,
                inputs,
                params,
            },
            LinOp::Diag { dim: d_dim, diag },
        )
        | (
            LinOp::Diag { dim: d_dim, diag },
            LinOp::Kernel {
                dim: k_dim,
                kernel: GpKernel::Rbf,
                inputs,
                params,
            },
        ) => {
            *k_dim == w.latent_dim
                && *d_dim == w.latent_dim
                && *inputs == w.inputs_expr
                && params.as_slice() == [w.amplitude_expr, w.lengthscale_expr]
                && *diag == w.jitter_expr
        }
        _ => false,
    };
    if !matched_pair {
        return Err(invalid(
            "prior_covariance must be exact top-level `rbf(X, alpha, ell) + diag(j, N)` matching witness fields"
                .into(),
        ));
    }

    // 5a. Inputs X: strictly Stage::Data Real[N] or Real[N, D].
    if !is_data_stage_gp_inputs(pre, w.inputs_expr, w.latent_dim) {
        return Err(invalid(
            "inputs_expr must be Stage::Data Real[latent_dim] or Real[latent_dim, D] independent of state_vars"
                .into(),
        ));
    }

    // 5b. Jitter j: strictly positive, finite, scalar, Stage::Data (independent of theta).
    if !is_strictly_positive_scalar_data_expr(pre, w.jitter_expr) {
        return Err(invalid(
            "jitter_expr must be strictly positive, finite, scalar, Stage::Data (independent of parameters)"
                .into(),
        ));
    }

    // 5c. Amplitude alpha and length-scale ell: scalar, plate-free, free of eliminated_var, positive.
    for &(label, expr) in &[
        ("amplitude_expr", w.amplitude_expr),
        ("lengthscale_expr", w.lengthscale_expr),
    ] {
        if expr_refs_var(pre, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        if expr_has_free_plate_index(pre, expr) {
            return Err(invalid(format!(
                "{label} must not contain free plate indices"
            )));
        }
        if dense_gp_expr_dims(pre, expr).as_deref() != Some(&[]) {
            return Err(invalid(format!("{label} must be scalar")));
        }
        if !is_algebraically_positive(pre, expr) {
            return Err(CertError::UnprovedPositiveDefiniteness(expr));
        }
    }

    // 6. Observation factor: unmodified 1-to-1 `plate i in N { observe y[i] ~ normal(f[i], sigma) }`
    //    with Stage::Data `y: Real[N]` and scalar positive `sigma`.
    let obs = find_factor(&pre.factors, w.obs_factor_id).ok_or_else(|| {
        CertError::InvalidObsFactor("dense GP observation factor not found".into())
    })?;
    if !pre.data_vars.iter().any(|v| {
        v.id == w.obs_var
            && v.ty.dtype == Dtype::Real
            && v.ty.dims.as_slice() == [w.latent_dim]
            && matches!(v.ty.stage, Stage::Static | Stage::Data)
    }) {
        return Err(CertError::InvalidObsFactor(
            "obs_var must be Stage::Data Real[latent_dim] in data_vars".into(),
        ));
    }
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates.as_slice() == [w.latent_dim]
            && args.len() == 2
            && args[1] == w.obs_sd
            && is_plate_gather(pre, *value, w.obs_var, w.latent_dim)
            && is_plate_gather(pre, args[0], w.eliminated_var, w.latent_dim) => {}
        _ => {
            return Err(CertError::InvalidObsFactor(
                "dense GP observation must be unmodified 1-to-1 Observed Normal `y[i] ~ normal(f[i], sigma)` over [latent_dim]"
                    .into(),
            ));
        }
    }
    if expr_refs_var(pre, w.obs_sd, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if expr_has_free_plate_index(pre, w.obs_sd)
        || dense_gp_expr_dims(pre, w.obs_sd).as_deref() != Some(&[])
    {
        return Err(invalid(
            "obs_sd must be a scalar independent of latent_dim (heteroscedastic noise is outside DenseGp Lean subset)"
                .into(),
        ));
    }
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }

    // 7. Exhaustiveness: eliminated_var may not appear in any other factor, deterministic var, or support bound.
    if support_bounds_ref_var(pre, w.eliminated_var)
        || pre.deterministic_vars.iter().any(|dv| {
            dv.init
                .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        })
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor_id
            && factor.id != w.obs_factor_id
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 8. Replay flat word-array Tono positivity certificate (`jitter > 0, ell > 0, sigma > 0`).
    replay_tono_cert(&w.positivity_tono_cert, &dense_gp_positivity_obligation())
        .map_err(|e| CertError::TonoReplayFailed(e.to_string()))?;

    // 9. Post density replaces {prior, obs} with fresh marginal_factor_id.
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for dense GP".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.inputs_expr, &mut expected_scope);
    collect_expr_vars(pre, w.amplitude_expr, &mut expected_scope);
    collect_expr_vars(pre, w.lengthscale_expr, &mut expected_scope);
    collect_expr_vars(pre, w.jitter_expr, &mut expected_scope);
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    expected_scope.push(w.obs_var);
    expected_scope.retain(|&v| v != w.eliminated_var);
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "dense GP")?;

    // 10. Contract Point 4: Both marginal and Matheron reconstruction calls MUST keep
    //     `jitter_expr` and `obs_sd` strictly separate and identical to witness fields!
    let check_dense_gp_call = |expr_id: ExprId, expected_kernel: &str| {
        post.exprs.get(expr_id).is_some_and(|node| {
            matches!(
                &node.kind,
                ExprKind::Call { kernel, args }
                    if kernel.0 == expected_kernel
                        && args.len() == 7
                        && args[0] == w.prior_mean
                        && args[1] == w.inputs_expr
                        && args[2] == w.amplitude_expr
                        && args[3] == w.lengthscale_expr
                        && args[4] == w.jitter_expr
                        && is_direct_var_ref(post, args[5], w.obs_var)
                        && args[6] == w.obs_sd
            )
        })
    };
    if !check_dense_gp_call(marg_expr, KERNEL_DENSE_GP_MARGINAL) {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{KERNEL_DENSE_GP_MARGINAL}` with canonical un-folded witness args"
        )));
    }
    if !check_dense_gp_call(w.reconstruct_matheron, KERNEL_DENSE_GP_MATHERON) {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_matheron must call `{KERNEL_DENSE_GP_MATHERON}` with canonical un-folded witness args"
        )));
    }
    if factor_refs_var(post, marginal, w.eliminated_var)
        || expr_refs_var(post, w.reconstruct_matheron, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }

    Ok(())
}

fn resolve_det_expr_acyclic(d: &Density<Constrained>, mut expr: ExprId) -> Option<ExprId> {
    let mut visited = Vec::new();
    for _ in 0..32 {
        let node = d.exprs.get(expr)?;
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        else {
            return Some(expr);
        };
        let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
        else {
            return Some(expr);
        };
        if visited.contains(vid) {
            return None;
        }
        visited.push(*vid);
        expr = init;
    }
    None
}

/// Checks that `expr` is strictly positive, finite, scalar (`dims == []`), and `Stage::Data` /
/// `Stage::Static` (independent of all `state_vars`).
fn is_strictly_positive_scalar_data_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(node) = d.exprs.get(cur) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } => return dims.is_empty() && *v > 0.0 && v.is_finite(),
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } => return dims.is_empty() && *v > 0,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } => {
                if !dims.is_empty() || d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    return dv.ty.dtype == Dtype::Real
                        && dv.ty.dims.is_empty()
                        && matches!(dv.ty.stage, Stage::Static | Stage::Data)
                        && var_has_nonneg_lower_support(d, *vid);
                }
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
                    return false;
                };
                if !matches!(det.ty.stage, Stage::Static | Stage::Data) || !det.ty.dims.is_empty() {
                    return false;
                }
                let Some(init) = det.init else {
                    return false;
                };
                cur = init;
            }
            _ => return false,
        }
    }
    false
}

/// Checks that `expr` is strictly `Stage::Data` / `Stage::Static` with `Dtype::Real` and
/// shape `[latent_dim]` or `[latent_dim, D]`.
fn is_data_stage_gp_inputs(d: &Density<Constrained>, expr: ExprId, latent_dim: DimId) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(node) = d.exprs.get(cur) else {
            return false;
        };
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        else {
            return false;
        };
        if d.state_vars.iter().any(|v| v.id == *vid) {
            return false;
        }
        if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
            if dv.ty.dtype != Dtype::Real || !matches!(dv.ty.stage, Stage::Static | Stage::Data) {
                return false;
            }
            return match dv.ty.dims.as_slice() {
                [d0] => *d0 == latent_dim,
                [d0, d1] => *d0 == latent_dim && d.dims.iter().any(|decl| decl.id == *d1),
                _ => false,
            };
        }
        if visited.contains(vid) {
            return false;
        }
        visited.push(*vid);
        let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
            return false;
        };
        if !matches!(det.ty.stage, Stage::Static | Stage::Data) {
            return false;
        }
        let Some(init) = det.init else {
            return false;
        };
        cur = init;
    }
    false
}

/// Verifies [`THEOREM_KRONECKER_GP_MARGINAL`] (`NumenomicsPPL.KroneckerGpV010`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_kronecker_gp(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &KroneckerGpWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidKroneckerGp(msg);

    // 1. Validate dimensions and kernel families.
    if !pre.dims.iter().any(|d| d.id == w.dim1) || !pre.dims.iter().any(|d| d.id == w.dim2) {
        return Err(invalid("unknown Kronecker grid dim1 or dim2".into()));
    }
    if !is_supported_kronecker_kernel(w.kernel1) || !is_supported_kronecker_kernel(w.kernel2) {
        return Err(invalid(
            "Kronecker GP factors must use Lean-proved PSD kernels (Rbf/Matern32/Matern52/OU/Periodic)"
                .into(),
        ));
    }
    if w.params1.len() != w.kernel1.param_count() || w.params2.len() != w.kernel2.param_count() {
        return Err(invalid("kernel parameter arity mismatch".into()));
    }

    // 2. Validate Stage::Data inputs (strictly 1D for Periodic per KroneckerGpV010!).
    let inp1_ok = if w.kernel1 == GpKernel::Periodic {
        is_data_stage_1d_gp_inputs(pre, w.inputs1, w.dim1)
    } else {
        is_data_stage_gp_inputs(pre, w.inputs1, w.dim1)
    };
    let inp2_ok = if w.kernel2 == GpKernel::Periodic {
        is_data_stage_1d_gp_inputs(pre, w.inputs2, w.dim2)
    } else {
        is_data_stage_gp_inputs(pre, w.inputs2, w.dim2)
    };
    if !inp1_ok || !inp2_ok {
        return Err(invalid(
            "Kronecker GP inputs must be Stage::Data on [dim1]/[dim2] (strictly 1D for Periodic)"
                .into(),
        ));
    }

    // 3. Validate hyperparameters, optional jitters, obs_sd, and obs_var.
    for &p in w
        .params1
        .iter()
        .chain(&w.params2)
        .chain(std::iter::once(&w.obs_sd))
    {
        if expr_has_free_plate_index(pre, p) {
            return Err(invalid(
                "Kronecker GP hyperparameter has free plate index".into(),
            ));
        }
        if !is_algebraically_positive(pre, p) {
            return Err(CertError::UnprovedPositiveDefiniteness(p));
        }
        if let Some(elim) = w.eliminated_var
            && expr_refs_var(pre, p, elim)
        {
            return Err(CertError::LeakedVariableReference(elim));
        }
    }
    for j_opt in [w.jitter1, w.jitter2] {
        if let Some(j) = j_opt
            && !is_strictly_positive_scalar_data_expr(pre, j)
        {
            return Err(invalid(
                "Kronecker GP factor jitter must be strictly positive Stage::Data scalar".into(),
            ));
        }
    }
    let obs_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.obs_var)
        .ok_or_else(|| invalid("obs_var not found in pre.data_vars".into()))?;
    if obs_decl.ty.dtype != Dtype::Real
        || !matches!(obs_decl.ty.stage, Stage::Static | Stage::Data)
        || obs_decl.ty.dims.as_slice() != [w.dim1, w.dim2]
    {
        return Err(invalid(
            "obs_var must be Stage::Data Real[dim1, dim2]".into(),
        ));
    }
    if expr_has_free_plate_index(pre, w.prior_mean) {
        return Err(invalid("prior_mean must be plate-free".into()));
    }
    if let Some(elim) = w.eliminated_var
        && expr_refs_var(pre, w.prior_mean, elim)
    {
        return Err(CertError::LeakedVariableReference(elim));
    }

    // 4. Frame preservation & state_vars check.
    ensure_frame_preserved(pre, post, FrameDetVars::Unchanged, invalid)?;
    let expected_state: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| Some(v.id) != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_state {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 5. Verify pre factors for Latent vs Direct Marginalized form.
    let mut captured = BTreeSet::new();
    match (w.eliminated_var, w.prior_factor_id, w.reconstruct_expr) {
        (Some(elim_var), Some(pf_id), Some(recon_expr)) => {
            if pf_id == w.obs_factor_id {
                return Err(invalid(
                    "prior_factor_id and obs_factor_id must be distinct".into(),
                ));
            }
            let elim = pre
                .state_vars
                .iter()
                .find(|v| v.id == elim_var)
                .ok_or_else(|| {
                    CertError::InvalidEliminatedVar(elim_var, "not in pre.state_vars".into())
                })?;
            if elim.kind != VarKind::Param
                || elim.ty.dtype != Dtype::Real
                || elim.ty.support != Support::Real
                || elim.ty.dims.as_slice() != [w.dim1, w.dim2]
            {
                return Err(CertError::InvalidEliminatedVar(
                    elim_var,
                    "must be unconstrained Param Real[dim1, dim2]".into(),
                ));
            }
            if support_bounds_ref_var(pre, elim_var) {
                return Err(CertError::LeakedVariableReference(elim_var));
            }
            let prior = find_factor(&pre.factors, pf_id).ok_or_else(|| {
                CertError::InvalidPriorFactor("Kronecker GP prior factor not found".into())
            })?;
            let cov_expr = match &prior.kind {
                FactorKind::Dist {
                    family: DistFamily::MvNormal,
                    value,
                    args,
                    role: FactorRole::Latent,
                } if prior.modifier.is_none()
                    && prior.plates.is_empty()
                    && args.len() == 2
                    && args[0] == w.prior_mean
                    && is_direct_var_ref(pre, *value, elim_var) =>
                {
                    args[1]
                }
                _ => {
                    return Err(CertError::InvalidPriorFactor(
                        "Kronecker GP prior must be unmodified unplated mv_normal(mean, kron(K1, K2))"
                            .into(),
                    ));
                }
            };
            let cov_resolved = resolve_det_expr_acyclic(pre, cov_expr)
                .ok_or_else(|| invalid("cyclic or dangling covariance expr".into()))?;
            let Some(ExprKind::LinOp(LinOp::Kron(op1, op2))) =
                pre.exprs.get(cov_resolved).map(|n| &n.kind)
            else {
                return Err(invalid(
                    "Kronecker GP prior covariance must resolve to LinOp::Kron(K1, K2)".into(),
                ));
            };
            if !match_kronecker_factor_linop(
                op1, w.dim1, w.kernel1, w.inputs1, &w.params1, w.jitter1,
            ) || !match_kronecker_factor_linop(
                op2, w.dim2, w.kernel2, w.inputs2, &w.params2, w.jitter2,
            ) {
                return Err(invalid(
                    "LinOp::Kron factors do not match witness kernel/inputs/params/jitter".into(),
                ));
            }
            let obs = find_factor(&pre.factors, w.obs_factor_id).ok_or_else(|| {
                CertError::InvalidObsFactor("Kronecker GP obs factor not found".into())
            })?;
            match &obs.kind {
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    role: FactorRole::Observed,
                } if obs.modifier.is_none()
                    && (obs.plates.as_slice() == [w.dim1, w.dim2]
                        || obs.plates.as_slice() == [w.dim2, w.dim1])
                    && args.len() == 2
                    && args[1] == w.obs_sd
                    && is_2d_plate_gather(pre, *value, w.obs_var, w.dim1, w.dim2)
                    && is_2d_plate_gather(pre, args[0], elim_var, w.dim1, w.dim2) => {}
                _ => {
                    return Err(CertError::InvalidObsFactor(
                        "Kronecker GP obs must be unmodified 2D plated observe y[i, j] ~ normal(f[i, j], sigma)"
                            .into(),
                    ));
                }
            }
            captured.insert(pf_id);
            captured.insert(w.obs_factor_id);
            for f in &pre.factors {
                if !captured.contains(&f.id) && factor_refs_var(pre, f, elim_var) {
                    return Err(CertError::LeakedVariableReference(elim_var));
                }
            }
            for dv in &pre.deterministic_vars {
                if dv.init.is_some_and(|e| expr_refs_var(pre, e, elim_var)) {
                    return Err(CertError::LeakedVariableReference(elim_var));
                }
            }
            if !kronecker_gp_call_args_match(post, recon_expr, KERNEL_KRONECKER_GP_RECONSTRUCT, w) {
                return Err(invalid(
                    "reconstruct_expr must call kronecker_gp.reconstruct with exact witness arguments"
                        .into(),
                ));
            }
        }
        (None, None, None) => {
            let obs = find_factor(&pre.factors, w.obs_factor_id).ok_or_else(|| {
                CertError::InvalidObsFactor("Kronecker GP obs factor not found".into())
            })?;
            let cov_expr = match &obs.kind {
                FactorKind::Dist {
                    family: DistFamily::MvNormal,
                    value,
                    args,
                    role: FactorRole::Observed,
                } if obs.modifier.is_none()
                    && obs.plates.is_empty()
                    && args.len() == 2
                    && args[0] == w.prior_mean
                    && is_direct_var_ref(pre, *value, w.obs_var) =>
                {
                    args[1]
                }
                _ => {
                    return Err(CertError::InvalidObsFactor(
                        "direct Kronecker GP obs must be unmodified unplated observe y ~ mv_normal(mean, kron(K1, K2) + diag(sigma^2, N1, N2))"
                            .into(),
                    ));
                }
            };
            let cov_resolved = resolve_det_expr_acyclic(pre, cov_expr)
                .ok_or_else(|| invalid("cyclic or dangling covariance expr".into()))?;
            let Some(ExprKind::LinOp(LinOp::Sum(terms))) =
                pre.exprs.get(cov_resolved).map(|n| &n.kind)
            else {
                return Err(invalid(
                    "direct Kronecker GP covariance must resolve to LinOp::Sum([Kron(K1, K2), Kron(Diag(sigma^2), Diag(1))])"
                        .into(),
                ));
            };
            if terms.len() != 2 {
                return Err(invalid(
                    "direct Kronecker GP covariance sum must have 2 terms".into(),
                ));
            }
            let check_pair = |kron_term: &LinOp, noise_term: &LinOp| -> bool {
                let LinOp::Kron(op1, op2) = kron_term else {
                    return false;
                };
                if !match_kronecker_factor_linop(
                    op1, w.dim1, w.kernel1, w.inputs1, &w.params1, w.jitter1,
                ) || !match_kronecker_factor_linop(
                    op2, w.dim2, w.kernel2, w.inputs2, &w.params2, w.jitter2,
                ) {
                    return false;
                }
                let LinOp::Kron(n1, n2) = noise_term else {
                    return false;
                };
                matches!(
                    (n1.as_ref(), n2.as_ref()),
                    (
                        LinOp::Diag { dim: d1, diag: s2 },
                        LinOp::Diag { dim: d2, diag: one }
                    ) if *d1 == w.dim1
                        && *d2 == w.dim2
                        && is_squared_expr_of(pre, *s2, w.obs_sd)
                        && is_const_real_val(pre, *one, 1.0)
                )
            };
            if !check_pair(&terms[0], &terms[1]) && !check_pair(&terms[1], &terms[0]) {
                return Err(invalid(
                    "direct Kronecker GP covariance does not match K1 ⊗ K2 + sigma^2 I".into(),
                ));
            }
            captured.insert(w.obs_factor_id);
        }
        _ => {
            return Err(invalid(
                "eliminated_var, prior_factor_id, and reconstruct_expr must be all Some or all None"
                    .into(),
            ));
        }
    }

    // 6. Verify `post.factors` replaces captured factors with `marginal_factor_id`.
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let expected_len = pre.factors.len() - captured.len() + 1;
    if post.factors.len() != expected_len {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for Kronecker GP".into(),
        ));
    }
    for f in &pre.factors {
        if !captured.contains(&f.id) && !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marg = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.inputs1, &mut expected_scope);
    collect_expr_vars(pre, w.inputs2, &mut expected_scope);
    for &p in w.params1.iter().chain(&w.params2) {
        collect_expr_vars(pre, p, &mut expected_scope);
    }
    if let Some(j1) = w.jitter1 {
        collect_expr_vars(pre, j1, &mut expected_scope);
    }
    if let Some(j2) = w.jitter2 {
        collect_expr_vars(pre, j2, &mut expected_scope);
    }
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    expected_scope.push(w.obs_var);
    if let Some(elim_var) = w.eliminated_var {
        expected_scope.retain(|&v| v != elim_var);
    }
    let marg_expr = extract_raw_marginal_potential(marg, expected_scope, "Kronecker GP")?;
    if !kronecker_gp_call_args_match(post, marg_expr, KERNEL_KRONECKER_GP_MARGINAL, w) {
        return Err(invalid(
            "marginal_factor_id must be unmodified plate-free Potential calling kronecker_gp.marginal with exact witness arguments"
                .into(),
        ));
    }

    Ok(())
}

/// Checks that `expr` resolves to a 1D `Stage::Data` / `Stage::Static` real vector on `[dim]`
/// (required by `KroneckerGpV010.periodicKernel_posSemidef`; 2D+ periodic kernels are indefinite).
fn is_data_stage_1d_gp_inputs(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) = d.exprs.get(cur).map(|n| &n.kind)
        else {
            return false;
        };
        if !dims.is_empty() {
            return false;
        }
        if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
            return dv.ty.dtype == Dtype::Real
                && matches!(dv.ty.stage, Stage::Static | Stage::Data)
                && dv.ty.dims.as_slice() == [dim];
        }
        if visited.contains(vid) {
            return false;
        }
        visited.push(*vid);
        let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
            return false;
        };
        if !matches!(det.ty.stage, Stage::Static | Stage::Data) {
            return false;
        }
        let Some(init) = det.init else {
            return false;
        };
        cur = init;
    }
    false
}

fn is_supported_kronecker_kernel(k: GpKernel) -> bool {
    matches!(
        k,
        GpKernel::Rbf
            | GpKernel::Matern32
            | GpKernel::Matern52
            | GpKernel::OrnsteinUhlenbeck
            | GpKernel::Periodic
    )
}

fn match_kronecker_factor_linop(
    op: &LinOp,
    dim: DimId,
    kernel: GpKernel,
    inputs: ExprId,
    params: &[ExprId],
    jitter: Option<ExprId>,
) -> bool {
    match jitter {
        None => matches!(
            op,
            LinOp::Kernel {
                dim: d,
                kernel: k,
                inputs: inp,
                params: ps,
            } if *d == dim && *k == kernel && *inp == inputs && ps.as_slice() == params
        ),
        Some(j_expr) => {
            let LinOp::Sum(terms) = op else {
                return false;
            };
            if terms.len() != 2 {
                return false;
            }
            let check = |a: &LinOp, b: &LinOp| {
                matches!(
                    (a, b),
                    (
                        LinOp::Kernel {
                            dim: d,
                            kernel: k,
                            inputs: inp,
                            params: ps,
                        },
                        LinOp::Diag { dim: dd, diag }
                    ) if *d == dim
                        && *k == kernel
                        && *inp == inputs
                        && ps.as_slice() == params
                        && *dd == dim
                        && *diag == j_expr
                )
            };
            check(&terms[0], &terms[1]) || check(&terms[1], &terms[0])
        }
    }
}

fn is_squared_expr_of(d: &Density<Constrained>, sq_expr: ExprId, base: ExprId) -> bool {
    match d.exprs.get(sq_expr).map(|n| &n.kind) {
        Some(ExprKind::Map {
            op: MapOp::Square,
            args,
        }) => args.len() == 1 && kron_expr_structurally_eq(d, args[0], base),
        Some(ExprKind::Map {
            op: MapOp::Mul,
            args,
        }) => {
            args.len() == 2
                && kron_expr_structurally_eq(d, args[0], base)
                && kron_expr_structurally_eq(d, args[1], base)
        }
        _ => false,
    }
}

fn kron_expr_structurally_eq(d: &Density<Constrained>, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    match (
        d.exprs.get(a).map(|n| &n.kind),
        d.exprs.get(b).map(|n| &n.kind),
    ) {
        (
            Some(ExprKind::Atom { atom: a1, dims: d1 }),
            Some(ExprKind::Atom { atom: a2, dims: d2 }),
        ) => a1 == a2 && d1 == d2,
        (Some(ExprKind::Map { op: o1, args: a1 }), Some(ExprKind::Map { op: o2, args: a2 })) => {
            o1 == o2
                && a1.len() == a2.len()
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| kron_expr_structurally_eq(d, x, y))
        }
        _ => false,
    }
}

fn is_2d_plate_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    dim1: DimId,
    dim2: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source: inner,
        dim: d2,
        axis: 0,
        index: i2,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *d2 != dim2
        || !matches!(
            d.exprs.get(*i2).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim2
        )
    {
        return false;
    }
    is_plate_gather(d, *inner, var, dim1)
}

/// Verifies that `call_expr` in `post.exprs` invokes `expected_kernel` with the exact canonical
/// argument sequence committed by `KroneckerGpWitness`:
/// `[prior_mean, inputs1, inputs2, Atom::Ref(obs_var), obs_sd, ...params1, ...params2, ...j1?, ...j2?]`.
fn kronecker_gp_call_args_match(
    post: &Density<Constrained>,
    call_expr: ExprId,
    expected_kernel: &str,
    w: &KroneckerGpWitness,
) -> bool {
    let Some(ExprKind::Call { kernel, args }) = post.exprs.get(call_expr).map(|n| &n.kind) else {
        return false;
    };
    if kernel.0 != expected_kernel {
        return false;
    }
    let p1_len = w.params1.len();
    let p2_len = w.params2.len();
    let j_len = usize::from(w.jitter1.is_some()) + usize::from(w.jitter2.is_some());
    if args.len() != 5 + p1_len + p2_len + j_len {
        return false;
    }
    if args[0] != w.prior_mean
        || args[1] != w.inputs1
        || args[2] != w.inputs2
        || !is_direct_var_ref(post, args[3], w.obs_var)
        || args[4] != w.obs_sd
    {
        return false;
    }
    if args[5..5 + p1_len] != w.params1[..] {
        return false;
    }
    if args[5 + p1_len..5 + p1_len + p2_len] != w.params2[..] {
        return false;
    }
    let mut j_idx = 5 + p1_len + p2_len;
    if let Some(j1) = w.jitter1 {
        if args[j_idx] != j1 {
            return false;
        }
        j_idx += 1;
    }
    if let Some(j2) = w.jitter2
        && args[j_idx] != j2
    {
        return false;
    }
    true
}

/// Verifies Pass 5 exact 1D/2D circulant-embedding spectral whitening
/// (`NumenomicsPPL.V011CirculantSkewT.circulantWhitening_posterior_soundRewrite` /
/// `circulantWhitening2D_cov_parity`, `Numenomics/pudding@c77722fa`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_circulant_gp(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &CirculantGpWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidCirculantGp(msg);

    // 1. Validate stationary kernel family, embedding sizes, and dimensionality.
    if !is_supported_kronecker_kernel(w.kernel) {
        return Err(invalid(format!(
            "unsupported GP kernel {:?} for circulant whitening",
            w.kernel
        )));
    }
    let is_2d = w.embed_m2 != 0;
    if is_2d && w.kernel == GpKernel::Periodic {
        return Err(invalid(
            "Periodic kernel is 1D-only and forbidden for 2D circulant whitening".into(),
        ));
    }
    if w.period_expr.is_some() != (w.kernel == GpKernel::Periodic) {
        return Err(invalid(
            "period_expr must be Some iff kernel is GpKernel::Periodic".into(),
        ));
    }

    // Validate concrete physical grid extents (grid_n1, grid_n2), exact non-periodic
    // Toeplitz padding `M_k >= (2 * (N_k - 1)).next_power_of_two()`, and resource safety caps.
    let grid_n1 = w.grid_n1 as usize;
    if grid_n1 < 2 {
        return Err(invalid(format!(
            "circulant GP grid_n1 must be >= 2, got {grid_n1}"
        )));
    }
    let min_m1 = (grid_n1 - 1)
        .checked_mul(2)
        .and_then(usize::checked_next_power_of_two)
        .ok_or_else(|| invalid("1D non-periodic circulant padding overflow".into()))?;
    let (d_witness, total_m): (usize, usize) = if is_2d {
        let Some(n2_u32) = w.grid_n2 else {
            return Err(invalid(
                "2D circulant GP witness requires grid_n2 = Some(n2 >= 2)".into(),
            ));
        };
        let grid_n2 = n2_u32 as usize;
        if grid_n2 < 2 {
            return Err(invalid(format!(
                "2D circulant GP grid_n2 must be >= 2, got {grid_n2}"
            )));
        }
        let d_wit = grid_n1
            .checked_mul(grid_n2)
            .ok_or_else(|| invalid("2D circulant GP physical grid size overflow".into()))?;
        let min_m2 = (grid_n2 - 1)
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(|| invalid("2D non-periodic circulant padding overflow".into()))?;
        let m1 = w.embed_m1 as usize;
        let m2 = w.embed_m2 as usize;
        if m1 < min_m1 || !m1.is_power_of_two() || m2 < min_m2 || !m2.is_power_of_two() {
            return Err(invalid(format!(
                "2D non-periodic circulant embed dims ({m1}, {m2}) must be powers of two >= ({min_m1}, {min_m2}) for grid ({grid_n1}, {grid_n2})"
            )));
        }
        if m1 > MAX_CIRCULANT_EMBED_AXIS || m2 > MAX_CIRCULANT_EMBED_AXIS {
            return Err(invalid(format!(
                "2D circulant embed dims ({m1}, {m2}) exceed per-axis safety cap {MAX_CIRCULANT_EMBED_AXIS}"
            )));
        }
        let tot = m1
            .checked_mul(m2)
            .ok_or_else(|| invalid("2D circulant embedding size overflow".into()))?;
        if tot > MAX_CIRCULANT_EMBED_TOTAL {
            return Err(invalid(format!(
                "2D circulant total embed size {tot} exceeds safety cap {MAX_CIRCULANT_EMBED_TOTAL}"
            )));
        }
        (d_wit, tot)
    } else {
        if w.grid_n2.is_some() {
            return Err(invalid(
                "1D circulant GP witness must have grid_n2 = None".into(),
            ));
        }
        let m1 = w.embed_m1 as usize;
        if m1 < min_m1 || !m1.is_power_of_two() {
            return Err(invalid(format!(
                "1D non-periodic circulant embed dim {m1} must be a power of two >= {min_m1} for grid_n1={grid_n1}"
            )));
        }
        if m1 > MAX_CIRCULANT_EMBED_AXIS || m1 > MAX_CIRCULANT_EMBED_TOTAL {
            return Err(invalid(format!(
                "1D circulant embed dim {m1} exceeds safety cap (axis <= {MAX_CIRCULANT_EMBED_AXIS}, total <= {MAX_CIRCULANT_EMBED_TOTAL})"
            )));
        }
        (grid_n1, m1)
    };

    // 2. Validate latent_dim and fresh embed_dim in dims.
    let latent_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.latent_dim)
        .ok_or_else(|| invalid(format!("unknown latent_dim {:?}", w.latent_dim)))?;
    if let Size::Static(d) = latent_decl.size
        && d != d_witness
    {
        return Err(invalid(format!(
            "static latent_dim size D={d} does not match witness grid product {d_witness}"
        )));
    }
    if pre.dims.iter().any(|d| d.id == w.embed_dim) {
        return Err(invalid(format!(
            "embed_dim {:?} collides with an existing pre dimension",
            w.embed_dim
        )));
    }
    if post.dims.len() != pre.dims.len() + 1 {
        return Err(invalid(
            "post.dims must equal pre.dims with exactly one appended embed_dim".into(),
        ));
    }
    if post.dims[..pre.dims.len()] != pre.dims[..] {
        return Err(invalid("existing pre.dims altered by rewrite".into()));
    }
    let embed_decl = post
        .dims
        .last()
        .ok_or_else(|| invalid("missing appended embed_dim".into()))?;
    if embed_decl.id != w.embed_dim
        || embed_decl.size != Size::Static(total_m)
        || embed_decl.name.trim().is_empty()
        || pre.dims.iter().any(|d| d.name == embed_decl.name)
    {
        return Err(invalid(
            "appended embed_dim must be fresh with Size::Static(M) matching witness".into(),
        ));
    }

    // 3. Preserve data_vars, user_odes, user_algebras, and exprs prefix.
    if post.data_vars != pre.data_vars {
        return Err(invalid("post.data_vars altered by rewrite".into()));
    }
    if post.user_odes != pre.user_odes {
        return Err(invalid("post.user_odes altered by rewrite".into()));
    }
    if post.user_algebras != pre.user_algebras {
        return Err(invalid("post.user_algebras altered by rewrite".into()));
    }
    ensure_exprs_preserved(pre, post)?;

    // 4. Validate gp_var in pre.state_vars and freshness of whitened_var.
    let gp = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.gp_var)
        .ok_or_else(|| invalid("gp_var not found in pre.state_vars".into()))?;
    if gp.kind != VarKind::Param
        || gp.ty.dtype != Dtype::Real
        || gp.ty.support != Support::Real
        || gp.ty.dims.as_slice() != [w.latent_dim]
    {
        return Err(invalid(
            "gp_var must be unconstrained Param Real[latent_dim] with Support::Real".into(),
        ));
    }
    if support_bounds_ref_var(pre, w.gp_var) {
        return Err(CertError::LeakedVariableReference(w.gp_var));
    }
    if pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.whitened_var)
    {
        return Err(invalid(
            "whitened_var ID collides with an existing pre variable".into(),
        ));
    }

    // 5. Validate original centered GP prior factor `f ~ mv_normal(prior_mean, prior_covariance)`.
    let prior = find_factor(&pre.factors, w.prior_factor_id).ok_or_else(|| {
        CertError::InvalidPriorFactor("circulant GP prior factor not found".into())
    })?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::MvNormal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates.is_empty()
            && args.as_slice() == [w.prior_mean, w.prior_covariance]
            && is_direct_var_ref(pre, *value, w.gp_var) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "circulant GP prior must be unmodified unplated Latent MvNormal(prior_mean, prior_covariance) on gp_var"
                    .into(),
            ));
        }
    }

    // 6. Validate prior_mean: free of gp_var, plate-free, scalar or [latent_dim].
    if expr_refs_var(pre, w.prior_mean, w.gp_var) {
        return Err(CertError::LeakedVariableReference(w.gp_var));
    }
    if expr_has_free_plate_index(pre, w.prior_mean) {
        return Err(invalid(
            "prior_mean must not contain free plate indices".into(),
        ));
    }
    let Some(mean_dims) = dense_gp_expr_dims(pre, w.prior_mean) else {
        return Err(invalid("could not determine shape of prior_mean".into()));
    };
    if !mean_dims.is_empty() && mean_dims.as_slice() != [w.latent_dim] {
        return Err(invalid(format!(
            "prior_mean shape {mean_dims:?} must be scalar [] or [{:?}]",
            w.latent_dim
        )));
    }

    // 7. Validate prior_covariance resolves to `K(X; alpha, rho, [period]) [+ diag(j, D)]`.
    if expr_refs_var(pre, w.prior_covariance, w.gp_var) {
        return Err(CertError::LeakedVariableReference(w.gp_var));
    }
    let mut expected_params = vec![w.amplitude_expr, w.lengthscale_expr];
    if let Some(p) = w.period_expr {
        expected_params.push(p);
    }
    if !match_circulant_prior_cov(
        pre,
        w.prior_covariance,
        w.latent_dim,
        w.kernel,
        w.inputs_expr,
        &expected_params,
        w.jitter_expr,
    ) {
        return Err(invalid(
            "prior_covariance does not match stationary K(X; alpha, rho) [+ diag(j, D)] committed by witness"
                .into(),
        ));
    }

    // 7a. Validate Stage::Data inputs X with matching 1D/2D shape.
    if !is_data_stage_circulant_inputs(pre, w.inputs_expr, w.latent_dim, is_2d) {
        return Err(invalid(
            "inputs_expr must be Stage::Data Real[D] / Real[D, 1] (1D) or Real[D, 2] (2D)".into(),
        ));
    }

    // 7b. Validate optional jitter: non-negative finite scalar Stage::Data.
    if let Some(j) = w.jitter_expr
        && !is_circulant_nonneg_data_expr(pre, j)
    {
        return Err(invalid(
            "jitter_expr must be a non-negative finite scalar Stage::Data expression".into(),
        ));
    }

    // 7c. Validate hyperparameters alpha, rho, and optional period:
    //     scalar, plate-free, free of gp_var, algebraically strictly positive
    //     (and period must be Stage::Data / constant, never parameter-dependent).
    for &(label, expr) in &[
        ("amplitude_expr", w.amplitude_expr),
        ("lengthscale_expr", w.lengthscale_expr),
    ] {
        if expr_refs_var(pre, expr, w.gp_var) {
            return Err(CertError::LeakedVariableReference(w.gp_var));
        }
        if expr_has_free_plate_index(pre, expr) {
            return Err(invalid(format!(
                "{label} must not contain free plate indices"
            )));
        }
        if dense_gp_expr_dims(pre, expr).as_deref() != Some(&[]) {
            return Err(invalid(format!("{label} must be scalar")));
        }
        if !is_circulant_positive_expr(pre, expr) {
            return Err(CertError::UnprovedPositiveDefiniteness(expr));
        }
    }
    if let Some(period) = w.period_expr {
        if expr_refs_var(pre, period, w.gp_var) {
            return Err(CertError::LeakedVariableReference(w.gp_var));
        }
        if expr_has_free_plate_index(pre, period) {
            return Err(invalid(
                "period_expr must not contain free plate indices".into(),
            ));
        }
        if dense_gp_expr_dims(pre, period).as_deref() != Some(&[]) {
            return Err(invalid("period_expr must be scalar".into()));
        }
        if !is_circulant_positive_data_expr(pre, period) {
            return Err(invalid(
                "period_expr for Periodic kernel must be a strictly positive finite Stage::Data / constant scalar"
                    .into(),
            ));
        }
    }

    // 8. Validate post.state_vars replaces gp_var in-place with fresh whitened_var: Real[embed_dim].
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut saw_w = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.gp_var {
            if post_v.id != w.whitened_var
                || post_v.kind != VarKind::Param
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.dims.as_slice() != [w.embed_dim]
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre
                    .state_vars
                    .iter()
                    .chain(&pre.data_vars)
                    .chain(&pre.deterministic_vars)
                    .any(|v| v.name == post_v.name)
            {
                return Err(invalid(
                    "replacement state var must be fresh unconstrained Param Real[embed_dim]"
                        .into(),
                ));
            }
            saw_w = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !saw_w {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 9. Validate post.deterministic_vars inserts gp_var as Deterministic at a valid topological
    //    position, preserving all pre.deterministic_vars verbatim in relative order.
    if post.deterministic_vars.len() != pre.deterministic_vars.len() + 1 {
        return Err(invalid(
            "post.deterministic_vars must equal pre.deterministic_vars plus the whitened gp_var binding"
                .into(),
        ));
    }
    let Some(insert_pos) = post
        .deterministic_vars
        .iter()
        .position(|dv| dv.id == w.gp_var)
    else {
        return Err(invalid(
            "gp_var deterministic binding missing in post.deterministic_vars".into(),
        ));
    };
    for (i, pre_d) in pre.deterministic_vars.iter().enumerate() {
        let post_idx = if i < insert_pos { i } else { i + 1 };
        if &post.deterministic_vars[post_idx] != pre_d {
            return Err(invalid(
                "existing deterministic variable altered or reordered during circulant whitening"
                    .into(),
            ));
        }
        if i < insert_pos && pre_d.init.is_some_and(|e| expr_refs_var(pre, e, w.gp_var)) {
            return Err(invalid(
                "deterministic variable referencing gp_var appears before gp_var binding in post"
                    .into(),
            ));
        }
    }
    let binding = &post.deterministic_vars[insert_pos];
    if binding.id != w.gp_var
        || binding.name != gp.name
        || binding.kind != VarKind::Deterministic
        || binding.ty != gp.ty
    {
        return Err(invalid(
            "gp_var deterministic binding must preserve id, name, and type".into(),
        ));
    }
    let Some(init_expr) = binding.init else {
        return Err(invalid("gp_var deterministic binding missing init".into()));
    };
    let mut init_refs = Vec::new();
    collect_expr_vars(post, init_expr, &mut init_refs);
    if init_refs.contains(&w.gp_var) {
        return Err(CertError::LeakedVariableReference(w.gp_var));
    }
    for later in &post.deterministic_vars[(insert_pos + 1)..] {
        if init_refs.contains(&later.id) {
            return Err(invalid(format!(
                "gp_var deterministic binding references later deterministic var {:?}",
                later.id
            )));
        }
    }

    // 9a. Validate init_expr is `mu + circulant_gp.whiten_forward(...)` (or bare call for zero mean).
    let call_expr = extract_circulant_init_call(pre, post, init_expr, w.prior_mean)
        .ok_or_else(|| {
            invalid(
                "gp_var deterministic init must equal `prior_mean + circulant_gp.whiten_forward(...)` (or bare call when prior_mean is zero)"
                    .into(),
            )
        })?;
    if !circulant_whiten_call_matches(post, call_expr, w) {
        return Err(invalid(
            "circulant_gp.whiten_forward call arguments do not match CirculantGpWitness".into(),
        ));
    }

    // 10. Validate post.factors replaces prior_factor_id with fresh `w[k] ~ normal(0, 1)`
    //     and preserves all other factors verbatim.
    ensure_fresh_factor_id(pre, w.std_prior_factor_id, "std_prior_factor_id")?;
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for circulant GP whitening".into(),
        ));
    }
    for pre_f in pre.factors.iter().filter(|f| f.id != w.prior_factor_id) {
        if !post.factors.iter().any(|pf| pf == pre_f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                pre_f.id
            )));
        }
    }
    let std_prior = find_factor(&post.factors, w.std_prior_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("std_prior_factor_id not found in post.factors".into())
    })?;
    match &std_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if std_prior.modifier.is_none()
            && std_prior.plates.as_slice() == [w.embed_dim]
            && args.len() == 2
            && is_const_num(post, args[0], 0.0)
            && is_const_num(post, args[1], 1.0)
            && is_plate_gather(post, *value, w.whitened_var, w.embed_dim) => {}
        _ => {
            return Err(CertError::InvalidPostFactors(
                "std_prior must be unmodified Latent Normal(0, 1) over Gather(whitened_var, embed_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    Ok(())
}

fn match_circulant_prior_cov(
    pre: &Density<Constrained>,
    cov_expr: ExprId,
    latent_dim: DimId,
    kernel: GpKernel,
    inputs_expr: ExprId,
    expected_params: &[ExprId],
    jitter_expr: Option<ExprId>,
) -> bool {
    let Some(resolved) = resolve_det_expr_acyclic(pre, cov_expr) else {
        return false;
    };
    let Some(node) = pre.exprs.get(resolved) else {
        return false;
    };
    match &node.kind {
        ExprKind::LinOp(op) => match_kronecker_factor_linop(
            op,
            latent_dim,
            kernel,
            inputs_expr,
            expected_params,
            jitter_expr,
        ),
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            let Some(j_expr) = jitter_expr else {
                return false;
            };
            let (Some(a), Some(b)) = (
                resolve_det_expr_acyclic(pre, args[0]),
                resolve_det_expr_acyclic(pre, args[1]),
            ) else {
                return false;
            };
            let (Some(na), Some(nb)) = (pre.exprs.get(a), pre.exprs.get(b)) else {
                return false;
            };
            let check = |k_node: &ExprKind, d_node: &ExprKind| {
                matches!(
                    (k_node, d_node),
                    (
                        ExprKind::LinOp(LinOp::Kernel {
                            dim: kd,
                            kernel: k,
                            inputs,
                            params,
                        }),
                        ExprKind::LinOp(LinOp::Diag { dim: dd, diag }),
                    ) if *kd == latent_dim
                        && *k == kernel
                        && *inputs == inputs_expr
                        && params.as_slice() == expected_params
                        && *dd == latent_dim
                        && *diag == j_expr
                )
            };
            check(&na.kind, &nb.kind) || check(&nb.kind, &na.kind)
        }
        _ => false,
    }
}

fn is_data_stage_circulant_inputs(
    d: &Density<Constrained>,
    expr: ExprId,
    latent_dim: DimId,
    is_2d: bool,
) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(node) = d.exprs.get(cur) else {
            return false;
        };
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        else {
            return false;
        };
        if d.state_vars.iter().any(|v| v.id == *vid) {
            return false;
        }
        if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
            if dv.ty.dtype != Dtype::Real || !matches!(dv.ty.stage, Stage::Static | Stage::Data) {
                return false;
            }
            return match dv.ty.dims.as_slice() {
                [d0] => !is_2d && *d0 == latent_dim,
                [d0, d1] => {
                    if *d0 != latent_dim {
                        return false;
                    }
                    let Some(col_decl) = d.dims.iter().find(|decl| decl.id == *d1) else {
                        return false;
                    };
                    match col_decl.size {
                        Size::Static(cols) => cols == if is_2d { 2 } else { 1 },
                        Size::Dynamic(_) => false,
                    }
                }
                _ => false,
            };
        }
        if visited.contains(vid) {
            return false;
        }
        visited.push(*vid);
        let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
            return false;
        };
        if !matches!(det.ty.stage, Stage::Static | Stage::Data) {
            return false;
        }
        let Some(init) = det.init else {
            return false;
        };
        cur = init;
    }
    false
}

/// Trusted positivity predicate shared by Pass 5 circulant GP discovery and TCB verification.
///
/// Never trusts declared `Support` on `VarKind::Deterministic` variables; always recurses
/// acyclically into `det.init`.
#[must_use]
pub fn is_circulant_positive_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    is_algebraically_positive(d, expr)
}

/// Checks that `expr` is non-negative (`>= 0`), finite, scalar (`dims == []`), and `Stage::Data` /
/// `Stage::Static` (independent of all `state_vars`), shared between Pass 5 discovery and TCB.
#[must_use]
pub fn is_circulant_nonneg_data_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    check_circulant_scalar_data_expr(d, expr, false)
}

/// Checks that `expr` is strictly positive (`> 0`), finite, scalar (`dims == []`), and
/// `Stage::Data` / `Stage::Static` (independent of all `state_vars`), shared between Pass 5
/// discovery and TCB (used for `GpKernel::Periodic` period).
#[must_use]
pub fn is_circulant_positive_data_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    check_circulant_scalar_data_expr(d, expr, true)
}

fn check_circulant_scalar_data_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    strictly_positive: bool,
) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(node) = d.exprs.get(cur) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } => {
                return dims.is_empty()
                    && v.is_finite()
                    && if strictly_positive {
                        *v > 0.0
                    } else {
                        *v >= 0.0
                    };
            }
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } => {
                return dims.is_empty() && if strictly_positive { *v > 0 } else { *v >= 0 };
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } => {
                if !dims.is_empty() || d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    return dv.ty.dtype == Dtype::Real
                        && dv.ty.dims.is_empty()
                        && matches!(dv.ty.stage, Stage::Static | Stage::Data)
                        && var_has_nonneg_lower_support(d, *vid);
                }
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
                    return false;
                };
                if !matches!(det.ty.stage, Stage::Static | Stage::Data) || !det.ty.dims.is_empty() {
                    return false;
                }
                let Some(init) = det.init else {
                    return false;
                };
                cur = init;
            }
            _ => return false,
        }
    }
    false
}

fn is_zero_mean_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } => *v == 0.0,
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(0))
                | Atom::Fill {
                    value: Literal::Int(0),
                },
            ..
        } => true,
        _ => false,
    }
}

fn extract_circulant_init_call(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    init_expr: ExprId,
    prior_mean: ExprId,
) -> Option<ExprId> {
    let node = post.exprs.get(init_expr)?;
    match &node.kind {
        ExprKind::Call { kernel, .. }
            if kernel.0 == KERNEL_CIRCULANT_GP_WHITEN && is_zero_mean_expr(pre, prior_mean) =>
        {
            Some(init_expr)
        }
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            if args[0] == prior_mean {
                Some(args[1])
            } else if args[1] == prior_mean {
                Some(args[0])
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_const_int_val(d: &Density<Constrained>, expr: ExprId, expected: i64) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        }) if dims.is_empty() && *v == expected
    )
}

fn circulant_whiten_call_matches(
    post: &Density<Constrained>,
    call_expr: ExprId,
    w: &CirculantGpWitness,
) -> bool {
    let Some(ExprKind::Call { kernel, args }) = post.exprs.get(call_expr).map(|n| &n.kind) else {
        return false;
    };
    if kernel.0 != KERNEL_CIRCULANT_GP_WHITEN {
        return false;
    }
    let expected_len = if w.period_expr.is_some() { 11 } else { 10 };
    if args.len() != expected_len {
        return false;
    }
    let jitter_ok = match w.jitter_expr {
        Some(j) => args[4] == j,
        None => is_const_num(post, args[4], 0.0),
    };
    if !is_direct_var_ref(post, args[0], w.whitened_var)
        || args[1] != w.inputs_expr
        || args[2] != w.amplitude_expr
        || args[3] != w.lengthscale_expr
        || !jitter_ok
        || !is_const_int_val(post, args[5], i64::from(w.kernel.tag()))
        || !is_const_int_val(post, args[6], i64::from(w.embed_m1))
        || !is_const_int_val(post, args[7], i64::from(w.embed_m2))
        || !is_const_int_val(post, args[8], i64::from(w.grid_n1))
        || !is_const_int_val(post, args[9], i64::from(w.grid_n2.unwrap_or(0)))
    {
        return false;
    }
    if let Some(p) = w.period_expr
        && args[10] != p
    {
        return false;
    }
    true
}

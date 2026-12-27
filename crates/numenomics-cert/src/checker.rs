//! Minimal trusted certificate replay verifier (Gate 2 Stop Condition: tiny, pure,
//! auditable, zero `unsafe`, zero floating-point heuristics).

use crate::cert::{
    CertWitness, LogQuadBlockDiagWitness, NonCenterWitness, ObsIndexSpec, RULE_LOGQUAD_BLOCK_DIAG,
    RULE_NON_CENTER, RewriteCertificate, THEOREM_LOGQUAD_BLOCK_DIAG, THEOREM_NON_CENTER,
};
use crate::tono::{block_diag_precision_obligation, replay_tono_cert};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, Dtype, ExprId, ExprKind, Factor, FactorKind,
    FactorRole, Literal, MapOp, Support, VarId, VarKind,
};
use thiserror::Error;

/// Deterministic certificate rejection reason.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CertError {
    /// Certificate SHA-256 digest does not match its payload.
    #[error("corrupted certificate: digest mismatch")]
    DigestMismatch,
    /// Pre/post densities do not share the certified Level 1 `Model` hash.
    #[error("certificate model_hash mismatch")]
    ModelHashMismatch,
    /// Pre-rewrite density hash does not match `cert.pre_density_hash`.
    #[error("pre-rewrite density content hash mismatch")]
    PreDensityHashMismatch,
    /// Post-rewrite density hash does not match `cert.post_density_hash`.
    #[error("post-rewrite density content hash mismatch")]
    PostDensityHashMismatch,
    /// Unknown or unregistered rule/theorem pair.
    #[error("unknown rule/theorem pair: rule=`{rule}`, theorem=`{theorem}`")]
    UnknownTheorem {
        /// Claimed rule ID.
        rule: String,
        /// Claimed theorem name.
        theorem: String,
    },
    /// Constrained-frame rewrite unexpectedly carried bijector Jacobians.
    #[error("constrained-frame density must have zero bijector Jacobians")]
    UnexpectedJacobians,
    /// Eliminated variable missing or has invalid dtype/dims/support.
    #[error("invalid eliminated variable {0:?}: {1}")]
    InvalidEliminatedVar(VarId, String),
    /// Post-rewrite state variables do not equal `pre.state_vars \ {eliminated}`.
    #[error("post-rewrite surviving state variables do not match pre minus eliminated")]
    SurvivingStateMismatch,
    /// Claimed prior factor does not match `alpha[g] ~ normal(mu, tau)`.
    #[error("invalid Gaussian prior factor: {0}")]
    InvalidPriorFactor(String),
    /// Claimed observation factor does not match `observe y[...] ~ normal(alpha[...], sigma)`.
    #[error("invalid Gaussian observation factor: {0}")]
    InvalidObsFactor(String),
    /// Eliminated variable is referenced outside its certified prior and observation factors.
    #[error("unsound elimination: variable {0:?} is still referenced outside certified factors")]
    LeakedVariableReference(VarId),
    /// Scale parameter could not be algebraically proved strictly positive (`P > 0` side-condition).
    #[error("unproved strict positivity for scale expression {0:?}")]
    UnprovedPositiveDefiniteness(ExprId),
    /// Flat word-array Tono proof certificate replay failed.
    #[error("Tono precision certificate replay failed: {0}")]
    TonoReplayFailed(String),
    /// Post-rewrite factor list does not match replacing `{prior, obs}` with `marginal`.
    #[error("post-rewrite factor structure invalid: {0}")]
    InvalidPostFactors(String),
    /// Pass 5 non-centering witness or affine pushforward specification failed verification.
    #[error("invalid non-centering rewrite: {0}")]
    InvalidNonCenter(String),
}

/// Verifies `cert` against `(pre, post)` directly, rejecting any tampered or unsound rewrite.
///
/// # Errors
/// Returns a deterministic [`CertError`] if any hash, digest, side-condition,
/// exhaustiveness invariant, or positivity proof fails.
pub fn verify_certificate(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    cert: &RewriteCertificate,
) -> Result<(), CertError> {
    if cert.compute_digest() != cert.digest {
        return Err(CertError::DigestMismatch);
    }
    if pre.model_hash != cert.model_hash || post.model_hash != cert.model_hash {
        return Err(CertError::ModelHashMismatch);
    }
    if pre.content_hash() != cert.pre_density_hash {
        return Err(CertError::PreDensityHashMismatch);
    }
    if post.content_hash() != cert.post_density_hash {
        return Err(CertError::PostDensityHashMismatch);
    }
    if !pre.jacobians.is_empty() || !post.jacobians.is_empty() {
        return Err(CertError::UnexpectedJacobians);
    }

    match &cert.witness {
        CertWitness::LogQuadBlockDiag(w) => {
            if cert.rule_id != RULE_LOGQUAD_BLOCK_DIAG || cert.theorem != THEOREM_LOGQUAD_BLOCK_DIAG
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_logquad_block_diag(pre, post, w)
        }
        CertWitness::NonCenter(w) => {
            if cert.rule_id != RULE_NON_CENTER || cert.theorem != THEOREM_NON_CENTER {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_non_center(pre, post, w)
        }
    }
}

#[allow(clippy::too_many_lines)]
fn verify_logquad_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagWitness,
) -> Result<(), CertError> {
    // 1. Eliminated variable is an unconstrained real vector over `[plate_dim]`.
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state variables must equal `pre.state_vars \ {eliminated_var}`.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Prior factor matches `plate g in plate_dim { alpha[g] ~ normal(prior_mean, prior_sd) }`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.plate_dim]
            && args.as_slice() == [w.prior_mean, w.prior_sd]
            && is_plate_gather(pre, *value, w.eliminated_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent Normal over Gather(eliminated_var, plate_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    // 4. Observation factor matches `observe y[...] ~ normal(alpha[...], obs_sd)`.
    let obs = find_factor(&pre.factors, w.obs_factor_id)
        .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
    let obs_plate = match w.obs_index {
        ObsIndexSpec::DirectPlate => w.plate_dim,
        ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
    };
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates == [obs_plate]
            && args.len() == 2
            && args[1] == w.obs_sd
            && is_plate_gather(pre, *value, w.obs_var, obs_plate)
            && matches_obs_mean(pre, args[0], w) => {}
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal referencing eliminated_var via DirectPlate or IndexedMap"
                    .into(),
            ));
        }
    }

    // 5. Exhaustiveness: eliminated_var may not appear in any other factor or in scale/mean args.
    if expr_refs_var(pre, w.prior_mean, w.eliminated_var)
        || expr_refs_var(pre, w.prior_sd, w.eliminated_var)
        || expr_refs_var(pre, w.obs_sd, w.eliminated_var)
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

    // 6. Algebraic strict positivity of `prior_sd` and `obs_sd` (`P_post(g) > 0` side-condition).
    if !is_algebraically_positive(pre, w.prior_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.prior_sd));
    }
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }

    // 6b. Replay flat word-array Tono precision certificate (`1/tau^2 + n_g/sigma^2 > 0`).
    replay_tono_cert(&w.precision_tono_cert, &block_diag_precision_obligation())
        .map_err(|e| CertError::TonoReplayFailed(e.to_string()))?;

    // 7. Post factors equal surviving pre factors plus the certified marginal factor.
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch".into(),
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
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_non_center(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &NonCenterWitness,
) -> Result<(), CertError> {
    // 1. Centered variable must be an unconstrained real vector over `[plate_dim]`.
    let centered = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.centered_var)
        .ok_or_else(|| {
            CertError::InvalidNonCenter("centered_var not found in pre.state_vars".into())
        })?;
    if centered.ty.dtype != Dtype::Real
        || centered.ty.support != Support::Real
        || centered.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidNonCenter(
            "centered_var must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Non-centered variable ID must be fresh in `pre`.
    let id_exists_in_pre = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.non_centered_var);
    if id_exists_in_pre {
        return Err(CertError::InvalidNonCenter(
            "non_centered_var ID collides with an existing pre variable".into(),
        ));
    }

    // 3. Prior factor in `pre` matches unmodified `theta[g] ~ normal(loc, scale)`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.plate_dim]
            && args.as_slice() == [w.loc, w.scale]
            && is_plate_gather(pre, *value, w.centered_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent Normal over Gather(centered_var, plate_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    // 4. Acyclicity: `loc` and `scale` may not depend on `centered_var`.
    if expr_refs_var(pre, w.loc, w.centered_var) || expr_refs_var(pre, w.scale, w.centered_var) {
        return Err(CertError::LeakedVariableReference(w.centered_var));
    }

    // 5. Algebraic strict positivity of `scale` (`σ > 0` pushforward diffeomorphism).
    if !is_algebraically_positive(pre, w.scale) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.scale));
    }

    // 6. `post.state_vars` equals `pre.state_vars` with `centered_var` replaced by `non_centered_var`.
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut saw_z = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.centered_var {
            if post_v.id != w.non_centered_var
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.dims != [w.plate_dim]
            {
                return Err(CertError::InvalidNonCenter(
                    "replacement state var must be fresh Real[plate_dim] with Support::Real".into(),
                ));
            }
            saw_z = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !saw_z {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 7. `post.deterministic_vars` preserves `pre.deterministic_vars` and appends the exact
    //    affine pushforward binding `centered_var = loc + scale * non_centered_var`.
    if post.deterministic_vars.len() != pre.deterministic_vars.len() + 1 {
        return Err(CertError::InvalidNonCenter(
            "post.deterministic_vars must equal pre plus the single affine binding".into(),
        ));
    }
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d != post_d {
            return Err(CertError::InvalidNonCenter(
                "existing deterministic variable altered during non-centering".into(),
            ));
        }
    }
    let binding = post.deterministic_vars.last().ok_or_else(|| {
        CertError::InvalidNonCenter("missing affine deterministic binding".into())
    })?;
    if binding.id != w.centered_var
        || binding.kind != VarKind::Deterministic
        || binding.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidNonCenter(
            "affine binding must define centered_var as Deterministic over [plate_dim]".into(),
        ));
    }
    let Some(init_expr) = binding.init else {
        return Err(CertError::InvalidNonCenter(
            "affine binding missing init expression".into(),
        ));
    };
    if !is_affine_non_center(post, init_expr, w.loc, w.scale, w.non_centered_var) {
        return Err(CertError::InvalidNonCenter(
            "affine binding init must equal `loc + scale * non_centered_var`".into(),
        ));
    }

    // 8. `post.factors` replaces `prior_factor_id` with `z[g] ~ normal(0, 1)` and preserves all others.
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for non-centering".into(),
        ));
    }
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id)
        .collect();
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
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
            && std_prior.plates == [w.plate_dim]
            && args.len() == 2
            && is_const_num(post, args[0], 0.0)
            && is_const_num(post, args[1], 1.0)
            && is_plate_gather(post, *value, w.non_centered_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPostFactors(
                "std_prior must be unmodified Latent Normal(0, 1) over non_centered_var".into(),
            ));
        }
    }

    Ok(())
}

fn is_affine_non_center(
    d: &Density<Constrained>,
    expr: ExprId,
    loc: ExprId,
    scale: ExprId,
    z_var: VarId,
) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Add,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 2 || args[0] != loc {
        return false;
    }
    let Some(ExprKind::Map {
        op: MapOp::Mul,
        args: mul_args,
    }) = d.exprs.get(args[1]).map(|n| &n.kind)
    else {
        return false;
    };
    mul_args.len() == 2
        && mul_args[0] == scale
        && matches!(
            d.exprs.get(mul_args[1]).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) if *vid == z_var
        )
}

#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
fn is_const_num(d: &Density<Constrained>, expr: ExprId, target: f64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => *v == target,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => (*v as f64) == target,
        _ => false,
    }
}

fn find_factor(factors: &[Factor], id: numenomics_model::FactorId) -> Option<&Factor> {
    factors.iter().find(|f| f.id == id)
}

fn is_plate_gather(d: &Density<Constrained>, expr: ExprId, var: VarId, dim: DimId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = node.kind
    else {
        return false;
    };
    gdim == dim
        && matches!(
            d.exprs.get(source).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(v),
                ..
            }) if *v == var
        )
        && matches!(
            d.exprs.get(index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim
        )
}

fn matches_obs_mean(
    d: &Density<Constrained>,
    mean_expr: ExprId,
    w: &LogQuadBlockDiagWitness,
) -> bool {
    match w.obs_index {
        ObsIndexSpec::DirectPlate => is_plate_gather(d, mean_expr, w.eliminated_var, w.plate_dim),
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => {
            let Some(node) = d.exprs.get(mean_expr) else {
                return false;
            };
            let ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } = node.kind
            else {
                return false;
            };
            dim == w.plate_dim
                && matches!(
                    d.exprs.get(source).map(|n| &n.kind),
                    Some(ExprKind::Atom {
                        atom: Atom::Ref(v),
                        ..
                    }) if *v == w.eliminated_var
                )
                && is_plate_gather(d, index, index_map_var, obs_dim)
        }
    }
}

fn is_algebraically_positive(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => var_has_nonneg_lower_support(d, *vid),
        ExprKind::Gather { source, .. } => is_algebraically_positive(d, *source),
        _ => false,
    }
}

fn var_has_nonneg_lower_support(d: &Density<Constrained>, vid: VarId) -> bool {
    let var = d
        .state_vars
        .iter()
        .chain(&d.data_vars)
        .chain(&d.deterministic_vars)
        .find(|v| v.id == vid);
    let Some(v) = var else {
        return false;
    };
    match v.ty.support {
        Support::Lower(lo) | Support::Interval(lo, _) => match d.exprs.get(lo).map(|n| &n.kind) {
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Real(c)),
                ..
            }) => *c >= 0.0 && c.is_finite(),
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Int(c)),
                ..
            }) => *c >= 0,
            _ => false,
        },
        _ => false,
    }
}

fn factor_refs_var(d: &Density<Constrained>, factor: &Factor, target: VarId) -> bool {
    if factor.modifier.as_ref().is_some_and(|modifier| {
        modifier
            .exprs()
            .into_iter()
            .any(|e| expr_refs_var(d, e, target))
    }) {
        return true;
    }
    match &factor.kind {
        FactorKind::Dist { value, args, .. } => {
            expr_refs_var(d, *value, target) || args.iter().any(|&a| expr_refs_var(d, a, target))
        }
        FactorKind::LogQuad {
            block,
            precision,
            linear,
            constant,
        } => {
            let mut linop_exprs = Vec::new();
            precision.collect_exprs(&mut linop_exprs);
            block.contains(&target)
                || expr_refs_var(d, *linear, target)
                || expr_refs_var(d, *constant, target)
                || linop_exprs.iter().any(|&e| expr_refs_var(d, e, target))
        }
        FactorKind::Table {
            finite_vars,
            logits,
        } => finite_vars.contains(&target) || expr_refs_var(d, *logits, target),
        FactorKind::Potential { expr, scope } => {
            scope.contains(&target) || expr_refs_var(d, *expr, target)
        }
    }
}

fn expr_refs_var(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    let mut visited = Vec::new();
    expr_refs_var_inner(d, expr, target, &mut visited)
}

fn expr_refs_var_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    target: VarId,
    visited: &mut Vec<VarId>,
) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if *vid == target {
                return true;
            }
            if visited.contains(vid) {
                return false;
            }
            visited.push(*vid);
            d.deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
                .is_some_and(|init| expr_refs_var_inner(d, init, target, visited))
        }
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => args
            .iter()
            .any(|&a| expr_refs_var_inner(d, a, target, visited)),
        ExprKind::Reduce { arg, .. } => expr_refs_var_inner(d, *arg, target, visited),
        ExprKind::Gather { source, index, .. } => {
            expr_refs_var_inner(d, *source, target, visited)
                || expr_refs_var_inner(d, *index, target, visited)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_refs_var_inner(d, e, target, visited)),
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            exprs
                .iter()
                .any(|&e| expr_refs_var_inner(d, e, target, visited))
        }
        ExprKind::Scan { init, body, .. } => {
            expr_refs_var_inner(d, *init, target, visited)
                || expr_refs_var_inner(d, *body, target, visited)
        }
    }
}

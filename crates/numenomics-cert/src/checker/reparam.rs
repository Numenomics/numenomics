//! Pass 5 reparameterization certificate verifiers: non-centering (`NonCenter`),
//! partial centering (`PartialCenter`), and automatic thin-QR orthogonalization (`ThinQr`).

use super::expr_walk::{
    collect_expr_vars, expr_has_plate_index, expr_refs_var, is_algebraically_positive,
    is_const_num, is_direct_var_ref, is_plate_gather, modifiers_match_with_fn,
    support_bounds_ref_var,
};
use super::frame::{
    CertError, FrameDetVars, ensure_frame_preserved, ensure_fresh_factor_id,
    extract_raw_marginal_potential, find_factor,
};
use crate::cert::{NonCenterWitness, PartialCenterWitness, ThinQrWitness};
use crate::fp::zip_expr_children;
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, Dtype, ExprId, ExprKind, Factor, FactorKind,
    FactorRole, Literal, MapOp, PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL,
    PotentialRole, ReduceOp, Stage, Support, THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL,
    THIN_QR_R_AST_INV_KERNEL, VarId, VarKind,
};
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_lines)]
pub(super) fn verify_non_center(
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

    // 4. Acyclicity: `loc`, `scale`, and other variables' support bounds may not depend on `centered_var`.
    if expr_refs_var(pre, w.loc, w.centered_var)
        || expr_refs_var(pre, w.scale, w.centered_var)
        || support_bounds_ref_var(pre, w.centered_var)
    {
        return Err(CertError::LeakedVariableReference(w.centered_var));
    }

    // 5. Algebraic strict positivity of `scale` (`σ > 0` pushforward diffeomorphism).
    if !is_algebraically_positive(pre, w.scale) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.scale));
    }

    // 6. `post` preserves frame (`dims`, `data_vars`, `user_odes`, `exprs`) and `post.state_vars`
    //    equals `pre.state_vars` with `centered_var` replaced by `non_centered_var` (whose name is
    //    also fresh in `pre`).
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::VerifiedByPass,
        CertError::InvalidNonCenter,
    )?;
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
            if post_v.name.trim().is_empty() {
                return Err(CertError::InvalidNonCenter(
                    "non_centered_var name must be non-empty".into(),
                ));
            }
            let name_exists_in_pre = pre
                .state_vars
                .iter()
                .chain(&pre.data_vars)
                .chain(&pre.deterministic_vars)
                .any(|v| v.name == post_v.name);
            if name_exists_in_pre {
                return Err(CertError::InvalidNonCenter(format!(
                    "non_centered_var name `{}` collides with an existing pre variable",
                    post_v.name
                )));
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
    //    plate-free affine pushforward binding `centered_var = lifted(loc) + lifted(scale) * non_centered_var`.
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
        || binding.name != centered.name
        || binding.kind != VarKind::Deterministic
        || binding.ty != centered.ty
    {
        return Err(CertError::InvalidNonCenter(
            "affine binding must preserve centered_var name and type as Deterministic over [plate_dim]"
                .into(),
        ));
    }
    let Some(init_expr) = binding.init else {
        return Err(CertError::InvalidNonCenter(
            "affine binding missing init expression".into(),
        ));
    };
    let Some((post_loc, post_scale)) =
        extract_affine_non_center(post, init_expr, w.non_centered_var)
    else {
        return Err(CertError::InvalidNonCenter(
            "affine binding init must equal `loc + scale * non_centered_var`".into(),
        ));
    };
    if check_lifted_plate_expr(pre, post, w.loc, post_loc, w.plate_dim).is_none() {
        return Err(CertError::InvalidNonCenter(
            "affine binding location is not a valid plate-free lifting of witness `loc`".into(),
        ));
    }
    if check_lifted_plate_expr(pre, post, w.scale, post_scale, w.plate_dim).is_none() {
        return Err(CertError::InvalidNonCenter(
            "affine binding scale is not a valid plate-free lifting of witness `scale`".into(),
        ));
    }

    // 8. `post.factors` replaces `prior_factor_id` with fresh `z[g] ~ normal(0, 1)` and preserves all others.
    ensure_fresh_factor_id(pre, w.std_prior_factor_id, "std_prior_factor_id")?;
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

fn extract_affine_non_center(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
) -> Option<(ExprId, ExprId)> {
    let ExprKind::Map {
        op: MapOp::Add,
        args,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let ExprKind::Map {
        op: MapOp::Mul,
        args: mul_args,
    } = &d.exprs.get(args[1])?.kind
    else {
        return None;
    };
    if mul_args.len() != 2 {
        return None;
    }
    matches!(
        d.exprs.get(mul_args[1]).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == z_var
    )
    .then_some((args[0], mul_args[0]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiftedKind {
    Scalar,
    Vector,
}

/// Verifies that `lifted` in `post.exprs` is a sound, plate-free lifting of `raw` in `pre.exprs`
/// over `plate_dim`: either `raw` has no `PlateIndex` and `lifted == raw`, or `lifted` is a
/// plate-free 1D expression over `[plate_dim]` whose entry `g` equals `raw | PlateIndex(plate_dim)=g`.
fn check_lifted_plate_expr(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    raw: ExprId,
    lifted: ExprId,
    plate_dim: DimId,
) -> Option<LiftedKind> {
    if !expr_has_plate_index(pre, raw) {
        return (raw == lifted).then_some(LiftedKind::Scalar);
    }
    match &pre.exprs.get(raw)?.kind {
        ExprKind::Gather {
            source: raw_src,
            dim: raw_dim,
            axis: 0,
            index: raw_idx,
        } => {
            if *raw_src >= raw || *raw_idx >= raw {
                return None;
            }
            if expr_has_plate_index(pre, *raw_src) || expr_1d_dim(pre, *raw_src) != Some(*raw_dim) {
                return None;
            }
            if matches!(
                pre.exprs.get(*raw_idx).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(p),
                    ..
                }) if *p == plate_dim
            ) {
                return (*raw_dim == plate_dim && lifted == *raw_src).then_some(LiftedKind::Vector);
            }
            let ExprKind::Gather {
                source: lift_src,
                dim: lift_dim,
                axis: 0,
                index: lift_idx,
            } = &post.exprs.get(lifted)?.kind
            else {
                return None;
            };
            if *lift_src != *raw_src || *lift_dim != *raw_dim {
                return None;
            }
            (check_lifted_plate_expr(pre, post, *raw_idx, *lift_idx, plate_dim)
                == Some(LiftedKind::Vector))
            .then_some(LiftedKind::Vector)
        }
        ExprKind::Map {
            op: raw_op,
            args: raw_args,
        } if is_liftable_map_op(*raw_op) => {
            let ExprKind::Map {
                op: lift_op,
                args: lift_args,
            } = &post.exprs.get(lifted)?.kind
            else {
                return None;
            };
            if *lift_op != *raw_op || raw_args.len() != lift_args.len() {
                return None;
            }
            let mut any_vec = false;
            for (&ra, &la) in raw_args.iter().zip(lift_args) {
                if ra >= raw {
                    return None;
                }
                match check_lifted_plate_expr(pre, post, ra, la, plate_dim)? {
                    LiftedKind::Scalar => {}
                    LiftedKind::Vector => any_vec = true,
                }
            }
            any_vec.then_some(LiftedKind::Vector)
        }
        _ => None,
    }
}

fn expr_1d_dim(d: &Density<Constrained>, expr: ExprId) -> Option<DimId> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .and_then(|v| (v.ty.dims.len() == 1).then_some(v.ty.dims[0])),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => (dims.len() == 1).then_some(dims[0]),
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => (*source < expr && *index < expr && expr_1d_dim(d, *source) == Some(*dim))
            .then(|| expr_1d_dim(d, *index))?,
        ExprKind::Map { op, args } if is_liftable_map_op(*op) => {
            let mut common: Option<DimId> = None;
            for &a in args {
                if a >= expr {
                    return None;
                }
                if expr_is_scalar(d, a) {
                    continue;
                }
                let dim = expr_1d_dim(d, a)?;
                if let Some(prev) = common {
                    if prev != dim {
                        return None;
                    }
                } else {
                    common = Some(dim);
                }
            }
            common
        }
        _ => None,
    }
}

fn expr_is_scalar(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_),
            ..
        } => true,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| v.ty.dims.is_empty()),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => dims.is_empty(),
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => {
            *source < expr
                && *index < expr
                && expr_1d_dim(d, *source) == Some(*dim)
                && expr_is_scalar(d, *index)
        }
        ExprKind::Map { op, args } if is_liftable_map_op(*op) => {
            args.iter().all(|&a| a < expr && expr_is_scalar(d, a))
        }
        _ => false,
    }
}

const fn is_liftable_map_op(op: MapOp) -> bool {
    matches!(
        op,
        MapOp::Neg
            | MapOp::Exp
            | MapOp::Log
            | MapOp::Log1p
            | MapOp::Sqrt
            | MapOp::Abs
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Log1pExp
            | MapOp::Logit
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Square
            | MapOp::Inv
            | MapOp::Relu
            | MapOp::Expm1
            | MapOp::Lgamma
            | MapOp::NormalCdf
            | MapOp::PhiApprox
            | MapOp::CloglogInv
            | MapOp::Add
            | MapOp::Sub
            | MapOp::Mul
            | MapOp::Div
            | MapOp::Pow
            | MapOp::LogAddExp
            | MapOp::LogDiffExp
    )
}

/// Verifies [`THEOREM_PARTIAL_CENTER`] (`NumenomicsPPL.partialCenter_hierarchical_sound`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_partial_center(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &PartialCenterWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidPartialCenter(msg);

    // 1. Validate `alpha_bits` in `[0.0, 1.0]` and length compatibility with static `plate_dim`.
    if w.alpha_bits.is_empty() {
        return Err(invalid("alpha_bits must be non-empty".into()));
    }
    let plate_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.plate_dim)
        .ok_or_else(|| invalid("plate_dim not found in pre.dims".into()))?;
    if let numenomics_model::Size::Static(n) = plate_decl.size
        && w.alpha_bits.len() != 1
        && w.alpha_bits.len() != n
    {
        return Err(invalid(format!(
            "alpha_bits length {} does not match static plate_dim `{}` size {n} (expected 1 or {n})",
            w.alpha_bits.len(),
            plate_decl.name
        )));
    }
    for &bits in &w.alpha_bits {
        let a = f64::from_bits(bits);
        if !(a.is_finite() && (0.0..=1.0).contains(&a)) {
            return Err(invalid(format!(
                "partial-centering exponent alpha={a} must be finite and in [0, 1]"
            )));
        }
    }

    if !w.from_non_centered {
        if w.unit_leading_dim.is_some() || w.scaled_det_var.is_some() {
            return Err(invalid(
                "centered partial-center witness must have unit_leading_dim=None and scaled_det_var=None"
                    .into(),
            ));
        }
    } else if let Some(m_dim) = w.unit_leading_dim {
        if m_dim == w.plate_dim {
            return Err(invalid(
                "unit_leading_dim must be distinct from plate_dim".into(),
            ));
        }
        let m_decl = pre
            .dims
            .iter()
            .find(|d| d.id == m_dim)
            .ok_or_else(|| invalid("unit_leading_dim not found in pre.dims".into()))?;
        if let numenomics_model::Size::Static(m) = m_decl.size
            && m != 1
        {
            return Err(invalid(format!(
                "unit_leading_dim `{}` has static size {m} != 1",
                m_decl.name
            )));
        }
    }

    let expected_dims: Vec<DimId> = match w.unit_leading_dim {
        Some(m_dim) => vec![m_dim, w.plate_dim],
        None => vec![w.plate_dim],
    };

    // 2. Centered (or non-centered `z`) var must be unconstrained Real over `expected_dims`.
    let centered = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.centered_var)
        .ok_or_else(|| invalid("centered_var not found in pre.state_vars".into()))?;
    if centered.ty.dtype != Dtype::Real
        || centered.ty.support != Support::Real
        || centered.ty.dims != expected_dims
    {
        return Err(invalid(
            "centered_var must be Real[expected_dims] with Support::Real".into(),
        ));
    }

    // 3. Freshness of `partial_var`.
    if pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.partial_var)
    {
        return Err(invalid(
            "partial_var ID collides with existing pre variable".into(),
        ));
    }

    // 4. Prior factor matches unmodified `theta[g] ~ normal(loc, scale)` (centered) or
    //    `z[g] ~ normal(0, 1)` / `z[i, j] ~ normal(0, 1)` (non-centered).
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    if w.from_non_centered {
        let target_matches = |value: ExprId| match w.unit_leading_dim {
            None => is_plate_gather(pre, value, w.centered_var, w.plate_dim),
            Some(m_dim) => is_plate_gather_2d(pre, value, w.centered_var, m_dim, w.plate_dim),
        };
        match &prior.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Latent,
            } if prior.modifier.is_none()
                && prior.plates == expected_dims
                && args.len() == 2
                && is_const_num(pre, args[0], 0.0)
                && is_const_num(pre, args[1], 1.0)
                && target_matches(*value) => {}
            _ => {
                return Err(CertError::InvalidPriorFactor(
                    "non-centered partial_center prior must be unmodified Latent Normal(0, 1) over z"
                        .into(),
                ));
            }
        }
        if !is_const_num(pre, w.loc, 0.0) {
            return Err(invalid(
                "non-centered partial_center witness loc must be constant 0.0".into(),
            ));
        }
        if expr_has_plate_index(pre, w.scale) {
            return Err(invalid(
                "non-centered partial_center witness scale must be plate-free".into(),
            ));
        }
    } else {
        match &prior.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Latent,
            } if prior.modifier.is_none()
                && prior.plates.as_slice() == [w.plate_dim]
                && args.as_slice() == [w.loc, w.scale]
                && is_plate_gather(pre, *value, w.centered_var, w.plate_dim) => {}
            _ => {
                return Err(CertError::InvalidPriorFactor(
                    "must be unmodified Latent Normal over Gather(centered_var, plate_dim, PlateIndex)"
                        .into(),
                ));
            }
        }
    }

    // 5. Acyclicity & algebraic strict positivity of `scale`.
    if expr_refs_var(pre, w.loc, w.centered_var)
        || expr_refs_var(pre, w.scale, w.centered_var)
        || support_bounds_ref_var(pre, w.centered_var)
        || w.scaled_det_var
            .is_some_and(|r_vid| expr_refs_var(pre, w.scale, r_vid))
    {
        return Err(CertError::LeakedVariableReference(w.centered_var));
    }
    if !is_algebraically_positive(pre, w.scale) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.scale));
    }

    // 6. Frame & state var replacement (`centered_var -> partial_var`).
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut saw_z = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.centered_var {
            if post_v.id != w.partial_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dims != expected_dims
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre
                    .state_vars
                    .iter()
                    .chain(&pre.data_vars)
                    .chain(&pre.deterministic_vars)
                    .any(|v| v.name == post_v.name)
            {
                return Err(invalid("invalid partial_var replacement".into()));
            }
            saw_z = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !saw_z {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 7. `post.deterministic_vars` preserves `pre.deterministic_vars` (optionally simplifying
    //    `scaled_det_var = scale * z([0])` -> `partial_center.fwd(0, scale, zeta([0]), alpha...)`
    //    when `from_non_centered == true`) and appends the deterministic reconstruction binding
    //    for `centered_var`.
    if post.deterministic_vars.len() != pre.deterministic_vars.len() + 1 {
        return Err(invalid(
            "post.deterministic_vars must equal pre plus the partial-centering binding".into(),
        ));
    }
    let mut saw_scaled_det = false;
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if w.from_non_centered && Some(pre_d.id) == w.scaled_det_var {
            saw_scaled_det = true;
            if pre_d.kind != VarKind::Deterministic
                || pre_d.ty.dtype != Dtype::Real
                || pre_d.ty.dims.as_slice() != [w.plate_dim]
                || post_d.id != pre_d.id
                || post_d.name != pre_d.name
                || post_d.kind != pre_d.kind
                || post_d.ty != pre_d.ty
            {
                return Err(invalid(
                    "scaled_det_var metadata altered or invalid during non-centered partial centering"
                        .into(),
                ));
            }
            let Some(pre_init) = pre_d.init else {
                return Err(invalid("scaled_det_var missing pre init".into()));
            };
            let Some(post_init) = post_d.init else {
                return Err(invalid("scaled_det_var missing post init".into()));
            };
            if !is_scaled_z_product(pre, pre_init, w.scale, w.centered_var, w.unit_leading_dim) {
                return Err(invalid(
                    "scaled_det_var pre init must equal `scale * z` (or `scale * z[0]`)".into(),
                ));
            }
            let post_ok = matches!(
                post.exprs.get(post_init).map(|n| &n.kind),
                Some(ExprKind::Call { kernel, args })
                    if kernel.0 == PARTIAL_CENTER_FWD_KERNEL
                        && args.len() == 3 + w.alpha_bits.len()
                        && is_const_num(post, args[0], 0.0)
                        && args[1] == w.scale
                        && is_z_slice_expr(post, args[2], w.partial_var, w.unit_leading_dim)
                        && check_alpha_const_args(post, &args[3..], &w.alpha_bits)
            );
            if !post_ok {
                return Err(invalid(
                    "scaled_det_var post init must equal partial_center.fwd(0, scale, partial_var([0]), alpha...)"
                        .into(),
                ));
            }
        } else if pre_d != post_d {
            return Err(invalid(
                "existing deterministic variable altered during partial centering".into(),
            ));
        }
    }
    if w.scaled_det_var.is_some() && !saw_scaled_det {
        return Err(invalid(
            "scaled_det_var not found in pre.deterministic_vars".into(),
        ));
    }

    let binding = post
        .deterministic_vars
        .last()
        .ok_or_else(|| invalid("missing partial-centering deterministic binding".into()))?;
    if binding.id != w.centered_var
        || binding.name != centered.name
        || binding.kind != VarKind::Deterministic
        || binding.ty != centered.ty
    {
        return Err(invalid(
            "partial-centering deterministic binding must preserve centered_var id/name/type"
                .into(),
        ));
    }
    let Some(init_expr) = binding.init else {
        return Err(invalid("partial-centering binding missing init".into()));
    };
    let post_scale = if w.from_non_centered {
        let one_minus_bits: Vec<u64> = w
            .alpha_bits
            .iter()
            .map(|&b| (1.0 - f64::from_bits(b)).to_bits())
            .collect();
        let inv_scale = match post.exprs.get(init_expr).map(|n| &n.kind) {
            Some(ExprKind::Call { kernel, args })
                if kernel.0 == PARTIAL_CENTER_FWD_KERNEL
                    && args.len() == 3 + w.alpha_bits.len()
                    && is_const_num(post, args[0], 0.0)
                    && is_direct_var_ref(post, args[2], w.partial_var)
                    && check_alpha_const_args(post, &args[3..], &one_minus_bits) =>
            {
                args[1]
            }
            _ => {
                return Err(invalid(
                    "non-centered deterministic init must call partial_center.fwd(0, inv(scale), partial_var, 1-alpha...)"
                        .into(),
                ));
            }
        };
        let inv_ok = matches!(
            post.exprs.get(inv_scale).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Inv,
                args,
            }) if args.as_slice() == [w.scale]
        );
        if !inv_ok {
            return Err(invalid(
                "non-centered partial-centering binding scale must be MapOp::Inv(witness.scale)"
                    .into(),
            ));
        }
        w.scale
    } else {
        let (post_loc, post_scale) = match post.exprs.get(init_expr).map(|n| &n.kind) {
            Some(ExprKind::Call { kernel, args })
                if kernel.0 == PARTIAL_CENTER_FWD_KERNEL
                    && args.len() == 3 + w.alpha_bits.len()
                    && is_direct_var_ref(post, args[2], w.partial_var)
                    && check_alpha_const_args(post, &args[3..], &w.alpha_bits) =>
            {
                (args[0], args[1])
            }
            _ => {
                return Err(invalid(
                    "deterministic init must call partial_center.fwd(loc, scale, partial_var, alpha...)"
                        .into(),
                ));
            }
        };
        if check_lifted_plate_expr(pre, post, w.loc, post_loc, w.plate_dim).is_none() {
            return Err(invalid(
                "partial-centering loc is not a valid plate-free lifting of witness loc".into(),
            ));
        }
        if check_lifted_plate_expr(pre, post, w.scale, post_scale, w.plate_dim).is_none() {
            return Err(invalid(
                "partial-centering scale is not a valid plate-free lifting of witness scale".into(),
            ));
        }
        post_scale
    };

    // 8. `post.factors` replaces `prior_factor_id` with `partial_prior_factor_id`.
    ensure_fresh_factor_id(pre, w.partial_prior_factor_id, "partial_prior_factor_id")?;
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for partial centering".into(),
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
    let partial_prior = find_factor(&post.factors, w.partial_prior_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("partial_prior_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.partial_var];
    collect_expr_vars(post, post_scale, &mut expected_scope);
    let expr = extract_raw_marginal_potential(partial_prior, expected_scope, "partial centering")?;
    let valid = matches!(
        post.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == PARTIAL_CENTER_PRIOR_KERNEL
                && args.len() == 2 + w.alpha_bits.len()
                && is_direct_var_ref(post, args[0], w.partial_var)
                && args[1] == post_scale
                && check_alpha_const_args(post, &args[2..], &w.alpha_bits)
    );
    if !valid {
        return Err(invalid(
            "partial_prior_factor must call partial_center.prior(partial_var, scale, alpha...)"
                .into(),
        ));
    }

    Ok(())
}

fn is_plate_gather_2d(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    m_dim: DimId,
    plate_dim: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source: outer_src,
        dim: g_plate,
        axis: 0,
        index: idx_j,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *g_plate != plate_dim
        || !matches!(
            d.exprs.get(*idx_j).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == plate_dim
        )
    {
        return false;
    }
    is_plate_gather(d, *outer_src, var, m_dim)
}

fn is_z_slice_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    unit_leading_dim: Option<DimId>,
) -> bool {
    match unit_leading_dim {
        None => is_direct_var_ref(d, expr, var),
        Some(m_dim) => matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            }) if *dim == m_dim
                && is_direct_var_ref(d, *source, var)
                && is_const_num(d, *index, 0.0)
        ),
    }
}

fn is_scaled_z_product(
    d: &Density<Constrained>,
    expr: ExprId,
    scale: ExprId,
    var: VarId,
    unit_leading_dim: Option<DimId>,
) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    (args[0] == scale && is_z_slice_expr(d, args[1], var, unit_leading_dim))
        || (args[1] == scale && is_z_slice_expr(d, args[0], var, unit_leading_dim))
}

fn check_alpha_const_args(d: &Density<Constrained>, args: &[ExprId], alpha_bits: &[u64]) -> bool {
    if args.len() != alpha_bits.len() {
        return false;
    }
    args.iter().zip(alpha_bits).all(|(&e, &bits)| {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            }) if dims.is_empty() && v.to_bits() == bits
        )
    })
}

/// Verifies [`THEOREM_THIN_QR`] (`NumenomicsPPL.thinQR_soundRewrite`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_thin_qr(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &ThinQrWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidThinQr(msg);

    // 1. Validate dimensions (`N >= 2`, `1 <= P <= N` when statically known), `beta_var`,
    //    `design_var`, and freshness of `theta_var`.
    let obs_dim_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.obs_dim)
        .ok_or_else(|| invalid("obs_dim not found in pre.dims".into()))?;
    let pred_dim_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.pred_dim)
        .ok_or_else(|| invalid("pred_dim not found in pre.dims".into()))?;
    if let numenomics_model::Size::Static(n) = obs_dim_decl.size
        && n < 2
    {
        return Err(invalid(format!(
            "thin-QR requires static obs_dim N >= 2 (got {n})"
        )));
    }
    if let numenomics_model::Size::Static(p) = pred_dim_decl.size
        && p < 1
    {
        return Err(invalid(format!(
            "thin-QR requires static pred_dim P >= 1 (got {p})"
        )));
    }
    if let (numenomics_model::Size::Static(n), numenomics_model::Size::Static(p)) =
        (&obs_dim_decl.size, &pred_dim_decl.size)
        && p > n
    {
        return Err(invalid(format!(
            "thin-QR requires static pred_dim P <= obs_dim N (got P={p}, N={n})"
        )));
    }
    let beta = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.beta_var)
        .ok_or_else(|| invalid("beta_var not found in pre.state_vars".into()))?;
    if beta.kind != VarKind::Param
        || beta.ty.dtype != Dtype::Real
        || beta.ty.support != Support::Real
        || beta.ty.dims.as_slice() != [w.pred_dim]
    {
        return Err(invalid(
            "beta_var must be unconstrained Param Real[pred_dim]".into(),
        ));
    }
    let expected_design_dims = if w.transposed {
        [w.pred_dim, w.obs_dim]
    } else {
        [w.obs_dim, w.pred_dim]
    };
    let data_design = pre.data_vars.iter().find(|v| v.id == w.design_var);
    let det_design = pre.deterministic_vars.iter().find(|v| v.id == w.design_var);
    match (data_design, det_design) {
        (Some(design), None) => {
            if design.kind != VarKind::Data
                || design.ty.dtype != Dtype::Real
                || !matches!(design.ty.stage, Stage::Static | Stage::Data)
                || design.ty.dims.as_slice() != expected_design_dims
            {
                return Err(invalid(
                    "data design_var must be Stage::Data Real with expected 2D dims".into(),
                ));
            }
        }
        (None, Some(design)) => {
            if design.kind != VarKind::Deterministic
                || design.ty.dtype != Dtype::Real
                || !matches!(design.ty.stage, Stage::Static | Stage::Data)
                || design.ty.dims.as_slice() != expected_design_dims
                || design.init.is_none()
            {
                return Err(invalid(
                    "deterministic design_var must be Stage::Data Real with expected 2D dims and initializer".into(),
                ));
            }
            if !is_strictly_data_det_var(pre, w.design_var) {
                return Err(invalid(
                    "deterministic design_var must have strictly Stage::Data transitive dependencies (zero parameter/draw/free-plate/cyclic refs)".into(),
                ));
            }
        }
        (Some(_), Some(_)) => {
            return Err(invalid(
                "design_var collides between pre.data_vars and pre.deterministic_vars".into(),
            ));
        }
        (None, None) => {
            return Err(invalid(
                "design_var not found in pre.data_vars or pre.deterministic_vars".into(),
            ));
        }
    }
    if support_bounds_ref_var(pre, w.beta_var) {
        return Err(CertError::LeakedVariableReference(w.beta_var));
    }
    let id_exists_in_pre = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.theta_var);
    if id_exists_in_pre {
        return Err(invalid(
            "theta_var ID collides with an existing pre variable".into(),
        ));
    }

    // 2. Frame preservation and state variable replacement (`beta -> theta`).
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut saw_theta = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.beta_var {
            if post_v.id != w.theta_var
                || post_v.kind != VarKind::Param
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.dims.as_slice() != [w.pred_dim]
                || post_v.init.is_some()
            {
                return Err(invalid(
                    "replacement state var theta must be unconstrained Param Real[pred_dim] with Stage::Param and no init".into(),
                ));
            }
            if post_v.name.trim().is_empty()
                || pre
                    .state_vars
                    .iter()
                    .chain(&pre.data_vars)
                    .chain(&pre.deterministic_vars)
                    .any(|v| v.name == post_v.name)
            {
                return Err(invalid(format!(
                    "theta_var name `{}` is blank or collides with an existing pre variable",
                    post_v.name
                )));
            }
            saw_theta = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !saw_theta {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Verify `q_ast_expr` and `r_ast_inv_expr`.
    if !is_design_kernel_call(
        post,
        w.q_ast_expr,
        THIN_QR_Q_AST_KERNEL,
        w.design_var,
        w.transposed,
    ) {
        return Err(invalid(
            "q_ast_expr must call thin_qr.q_ast(X_eff) matching design_var and transposed flag"
                .into(),
        ));
    }
    if !is_design_kernel_call(
        post,
        w.r_ast_inv_expr,
        THIN_QR_R_AST_INV_KERNEL,
        w.design_var,
        w.transposed,
    ) {
        return Err(invalid(
            "r_ast_inv_expr must call thin_qr.r_ast_inv(X_eff) matching design_var and transposed flag"
                .into(),
        ));
    }

    // 4. Verify every rewritten site `(pre_e, post_e)` is `X_eff @ beta -> Q_ast @ theta`,
    //    `sum(X_eff * beta, P) -> Q_ast @ theta`, `dot(X_eff[i], beta) -> dot(Q_ast[i], theta)`,
    //    or `sum(X_eff[i] * beta) -> dot(Q_ast[i], theta)` (supporting both `[N, P]` and transposed
    //    `[P, N]` orientations).
    if w.rewritten_sites.is_empty() {
        return Err(invalid(
            "rewritten_sites must contain at least one X @ beta site".into(),
        ));
    }
    let mut subst = BTreeMap::new();
    for &(pre_e, post_e) in &w.rewritten_sites {
        let pre_matvec = is_matvec_contract_var(pre, pre_e, w.design_var, w.beta_var, w.transposed)
            || is_matvec_sum_mul_var(
                pre,
                pre_e,
                w.design_var,
                w.obs_dim,
                w.pred_dim,
                w.beta_var,
                w.transposed,
            );
        let pre_row_idx = is_row_dot_contract_var(
            pre,
            pre_e,
            w.design_var,
            w.obs_dim,
            w.pred_dim,
            w.beta_var,
            w.transposed,
        )
        .or_else(|| {
            is_row_sum_mul_var(
                pre,
                pre_e,
                w.design_var,
                w.obs_dim,
                w.pred_dim,
                w.beta_var,
                w.transposed,
            )
        });
        let valid_matvec =
            pre_matvec && is_matvec_contract(post, post_e, w.q_ast_expr, w.theta_var);
        let valid_row_dot = match (
            pre_row_idx,
            is_row_dot_contract(post, post_e, w.q_ast_expr, w.obs_dim, w.theta_var),
        ) {
            (Some(i1), Some(i2)) => i1 == i2,
            _ => false,
        };
        if !valid_matvec && !valid_row_dot {
            return Err(invalid(format!(
                "rewritten site ({pre_e:?} -> {post_e:?}) is not a valid X @ beta -> Q_ast @ theta rewrite"
            )));
        }
        if subst.insert(pre_e, post_e).is_some() {
            return Err(invalid(format!(
                "duplicate rewritten_sites entry for {pre_e:?}"
            )));
        }
    }

    // 5. `post.deterministic_vars` preserves `pre.deterministic_vars` (modulo `subst`) and appends
    //    `beta = R_ast^{-1} @ theta`.
    if post.deterministic_vars.len() != pre.deterministic_vars.len() + 1 {
        return Err(invalid(
            "post.deterministic_vars must equal pre plus the deterministic beta = R_ast^{-1} @ theta binding"
                .into(),
        ));
    }
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d.id != post_d.id
            || pre_d.name != post_d.name
            || pre_d.kind != post_d.kind
            || pre_d.ty != post_d.ty
        {
            return Err(invalid(
                "existing deterministic variable metadata altered during thin-QR".into(),
            ));
        }
        if pre_d.id == w.design_var && pre_d.init != post_d.init {
            return Err(invalid(
                "deterministic design_var initializer must remain unchanged during thin-QR".into(),
            ));
        }
        match (pre_d.init, post_d.init) {
            (None, None) => {}
            (Some(a), Some(b)) if exprs_match_with_subst(pre, post, a, b, &subst) => {}
            _ => {
                return Err(invalid(
                    "existing deterministic variable init altered beyond certified X @ beta substitution"
                        .into(),
                ));
            }
        }
    }
    let beta_det = post
        .deterministic_vars
        .last()
        .ok_or_else(|| invalid("missing deterministic beta reconstruction binding".into()))?;
    if beta_det.id != w.beta_var
        || beta_det.name != beta.name
        || beta_det.kind != VarKind::Deterministic
        || beta_det.ty != beta.ty
    {
        return Err(invalid(
            "deterministic beta binding must preserve original beta id, name, and type".into(),
        ));
    }
    let Some(beta_init) = beta_det.init else {
        return Err(invalid("deterministic beta binding missing init".into()));
    };
    if !is_matvec_contract(post, beta_init, w.r_ast_inv_expr, w.theta_var) {
        return Err(invalid(
            "deterministic beta binding init must equal `thin_qr.r_ast_inv(X_eff) @ theta`".into(),
        ));
    }

    // 6. `post.factors` preserves every pre factor (modulo `subst`) and appends the fresh
    //    constant log-Jacobian potential `-sum_i ln |R_ast[i, i]|`.
    ensure_fresh_factor_id(pre, w.jacobian_factor_id, "jacobian_factor_id")?;
    if post.factors.len() != pre.factors.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for thin-QR".into(),
        ));
    }
    for pre_f in &pre.factors {
        let Some(post_f) = find_factor(&post.factors, pre_f.id) else {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing in post",
                pre_f.id
            )));
        };
        if !factors_match_with_subst(pre, post, pre_f, post_f, &subst) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} altered beyond certified X @ beta substitution",
                pre_f.id
            )));
        }
    }
    let jac_f = find_factor(&post.factors, w.jacobian_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("jacobian_factor_id not found in post.factors".into())
    })?;
    match &jac_f.kind {
        FactorKind::Potential {
            expr,
            scope,
            role: PotentialRole::Raw,
        } if jac_f.plates.is_empty()
            && jac_f.modifier.is_none()
            && scope.as_slice() == [w.design_var]
            && is_design_kernel_call(
                post,
                *expr,
                THIN_QR_LOG_ABS_DET_INV_KERNEL,
                w.design_var,
                w.transposed,
            ) => {}
        _ => {
            return Err(invalid(
                "jacobian_factor_id must be unmodified plate-free Potential(thin_qr.log_abs_det_inv(X_eff))"
                    .into(),
            ));
        }
    }
    Ok(())
}

/// Transitively verifies inside the TCB that deterministic variable `root_var` depends strictly
/// on `Stage::Static | Stage::Data` inputs (zero `state_vars`, zero unknown vars, zero `_rng`
/// calls, zero unbound `PlateIndex`, and acyclic deterministic bindings).
#[allow(clippy::too_many_lines)]
fn is_strictly_data_det_var(d: &Density<Constrained>, root_var: VarId) -> bool {
    fn check_det_var(
        d: &Density<Constrained>,
        vid: VarId,
        active_dets: &mut Vec<VarId>,
        verified_dets: &mut BTreeSet<VarId>,
    ) -> bool {
        if verified_dets.contains(&vid) {
            return true;
        }
        if active_dets.contains(&vid) {
            return false;
        }
        if d.state_vars.iter().any(|v| v.id == vid) || d.data_vars.iter().any(|v| v.id == vid) {
            return false;
        }
        let Some(dv) = d.deterministic_vars.iter().find(|v| v.id == vid) else {
            return false;
        };
        if dv.kind != VarKind::Deterministic || !matches!(dv.ty.stage, Stage::Static | Stage::Data)
        {
            return false;
        }
        let Some(init) = dv.init else {
            return false;
        };
        active_dets.push(vid);
        let mut bound_plates = Vec::new();
        let mut bound_vars = Vec::new();
        let mut seen_exprs = BTreeSet::new();
        let ok = check_expr(
            d,
            init,
            &mut bound_plates,
            &mut bound_vars,
            active_dets,
            verified_dets,
            &mut seen_exprs,
        );
        active_dets.pop();
        if ok {
            verified_dets.insert(vid);
        }
        ok
    }

    #[allow(clippy::too_many_lines)]
    fn check_expr(
        d: &Density<Constrained>,
        expr: ExprId,
        bound_plates: &mut Vec<DimId>,
        bound_vars: &mut Vec<VarId>,
        active_dets: &mut Vec<VarId>,
        verified_dets: &mut BTreeSet<VarId>,
        seen_exprs: &mut BTreeSet<ExprId>,
    ) -> bool {
        if bound_plates.is_empty() && bound_vars.is_empty() && !seen_exprs.insert(expr) {
            return true;
        }
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_) | Atom::Fill { .. },
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(dim),
                ..
            } => bound_plates.contains(dim),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if bound_vars.contains(vid) {
                    return true;
                }
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    return dv.kind == VarKind::Data
                        && matches!(dv.ty.stage, Stage::Static | Stage::Data);
                }
                check_det_var(d, *vid, active_dets, verified_dets)
            }
            ExprKind::Map { args, .. } => args.iter().all(|&a| {
                check_expr(
                    d,
                    a,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                )
            }),
            ExprKind::Reduce { dims, arg, .. } => {
                let prev = bound_plates.len();
                bound_plates.extend_from_slice(dims);
                let mut inner_seen = BTreeSet::new();
                let ok = check_expr(
                    d,
                    *arg,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    &mut inner_seen,
                );
                bound_plates.truncate(prev);
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                check_expr(
                    d,
                    *source,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                ) && check_expr(
                    d,
                    *index,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                )
            }
            ExprKind::Contract { inputs, .. } => inputs.iter().all(|&(e, _)| {
                check_expr(
                    d,
                    e,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                )
            }),
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                ..
            } => {
                if !check_expr(
                    d,
                    *init,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                ) {
                    return false;
                }
                bound_plates.push(*seq_dim);
                bound_vars.push(*carry_var);
                let mut inner_seen = BTreeSet::new();
                let ok = check_expr(
                    d,
                    *body,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    &mut inner_seen,
                );
                bound_vars.pop();
                bound_plates.pop();
                ok
            }
            ExprKind::Call { kernel, args } => {
                if kernel.0.ends_with("_rng") {
                    return false;
                }
                if !args.iter().all(|&a| {
                    check_expr(
                        d,
                        a,
                        bound_plates,
                        bound_vars,
                        active_dets,
                        verified_dets,
                        seen_exprs,
                    )
                }) {
                    return false;
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0) {
                    let Some(ode) = d.user_ode(ode_id) else {
                        return false;
                    };
                    let mut ode_plates = Vec::new();
                    let mut ode_vars = vec![ode.time_var, ode.state_var];
                    let mut ode_seen = BTreeSet::new();
                    if !check_expr(
                        d,
                        ode.rhs,
                        &mut ode_plates,
                        &mut ode_vars,
                        active_dets,
                        verified_dets,
                        &mut ode_seen,
                    ) {
                        return false;
                    }
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0) {
                    let Some(alg) = d.user_algebra(alg_id) else {
                        return false;
                    };
                    let mut alg_plates = Vec::new();
                    let mut alg_vars = vec![alg.state_var];
                    let mut alg_seen = BTreeSet::new();
                    if !check_expr(
                        d,
                        alg.residual,
                        &mut alg_plates,
                        &mut alg_vars,
                        active_dets,
                        verified_dets,
                        &mut alg_seen,
                    ) {
                        return false;
                    }
                }
                true
            }
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                exprs.into_iter().all(|e| {
                    check_expr(
                        d,
                        e,
                        bound_plates,
                        bound_vars,
                        active_dets,
                        verified_dets,
                        seen_exprs,
                    )
                })
            }
        }
    }

    let mut active_dets = Vec::new();
    let mut verified_dets = BTreeSet::new();
    check_det_var(d, root_var, &mut active_dets, &mut verified_dets)
}

fn is_transpose_of_var(d: &Density<Constrained>, expr: ExprId, var: VarId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Contract { inputs, output })
            if inputs.len() == 1
                && inputs[0].1.len() == 2
                && output.len() == 2
                && inputs[0].1[0] != inputs[0].1[1]
                && output[0] == inputs[0].1[1]
                && output[1] == inputs[0].1[0]
                && is_direct_var_ref(d, inputs[0].0, var)
    )
}

fn is_design_matrix_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    transposed: bool,
) -> bool {
    if transposed {
        is_transpose_of_var(d, expr, design_var)
    } else {
        is_direct_var_ref(d, expr, design_var)
    }
}

fn is_design_kernel_call(
    d: &Density<Constrained>,
    expr: ExprId,
    expected_kernel: &str,
    design_var: VarId,
    transposed: bool,
) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == expected_kernel
                && args.len() == 1
                && is_design_matrix_expr(d, args[0], design_var, transposed)
    )
}

fn is_matvec_contract(
    d: &Density<Constrained>,
    expr: ExprId,
    mat_expr: ExprId,
    vec_var: VarId,
) -> bool {
    let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if inputs.len() != 2 || output.len() != 1 {
        return false;
    }
    let out_lbl = output[0];
    let check_pair = |(m_e, m_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
        *m_e == mat_expr
            && is_direct_var_ref(d, *v_e, vec_var)
            && m_lbls.len() == 2
            && v_lbls.len() == 1
            && m_lbls[0] == out_lbl
            && m_lbls[1] == v_lbls[0]
            && m_lbls[0] != m_lbls[1]
    };
    check_pair(&inputs[0], &inputs[1]) || check_pair(&inputs[1], &inputs[0])
}

fn is_matvec_contract_var(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    vec_var: VarId,
    transposed: bool,
) -> bool {
    let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if inputs.len() != 2 || output.len() != 1 {
        return false;
    }
    let out_lbl = output[0];
    let check_pair = |(m_e, m_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
        if !is_direct_var_ref(d, *v_e, vec_var)
            || m_lbls.len() != 2
            || v_lbls.len() != 1
            || m_lbls[0] == m_lbls[1]
        {
            return false;
        }
        if transposed {
            // `beta @ Xc` (contracting axis 0 = pred_dim, keeping axis 1 = obs_dim)
            // or `transpose(Xc) @ beta` (contracting axis 1 = pred_dim, keeping axis 0 = obs_dim).
            (is_direct_var_ref(d, *m_e, design_var)
                && m_lbls[0] == v_lbls[0]
                && m_lbls[1] == out_lbl)
                || (is_transpose_of_var(d, *m_e, design_var)
                    && m_lbls[0] == out_lbl
                    && m_lbls[1] == v_lbls[0])
        } else {
            is_direct_var_ref(d, *m_e, design_var) && m_lbls[0] == out_lbl && m_lbls[1] == v_lbls[0]
        }
    };
    check_pair(&inputs[0], &inputs[1]) || check_pair(&inputs[1], &inputs[0])
}

/// Returns `true` iff `expr` is provably scalar (0-dimensional) so `Gather { source: X, axis, index: expr }`
/// selects a single 1D row of `X_eff` (`real[P]`) rather than a 2D batch slice (`real[M, P]`).
fn is_scalar_gather_index(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::PlateIndex(_) | Atom::Fill { .. },
            dims,
        } => dims.is_empty(),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        } => {
            dims.is_empty()
                && d.state_vars
                    .iter()
                    .chain(&d.data_vars)
                    .chain(&d.deterministic_vars)
                    .find(|v| v.id == *vid)
                    .is_some_and(|v| v.ty.dims.is_empty())
        }
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => {
            let source_is_1d_dim = matches!(
                d.exprs.get(*source).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    dims,
                }) if dims.is_empty()
                    && d.state_vars
                        .iter()
                        .chain(&d.data_vars)
                        .chain(&d.deterministic_vars)
                        .find(|v| v.id == *vid)
                        .is_some_and(|v| v.ty.dims.as_slice() == [*dim])
            );
            source_is_1d_dim && is_scalar_gather_index(d, *index, depth + 1)
        }
        ExprKind::Map { op, args } if !matches!(op, MapOp::Expand(_)) => {
            !args.is_empty()
                && args
                    .iter()
                    .all(|&a| is_scalar_gather_index(d, a, depth + 1))
        }
        _ => false,
    }
}

fn match_design_row_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    obs_dim: DimId,
    pred_dim: DimId,
    transposed: bool,
) -> Option<ExprId> {
    let ExprKind::Gather {
        source,
        dim,
        axis,
        index,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if *dim != obs_dim || !is_scalar_gather_index(d, *index, 0) {
        return None;
    }
    if transposed {
        let direct_axis = usize::from(pred_dim == obs_dim);
        let direct_match = *axis == direct_axis && is_direct_var_ref(d, *source, design_var);
        let transpose_match = *axis == 0 && is_transpose_of_var(d, *source, design_var);
        (direct_match || transpose_match).then_some(*index)
    } else {
        (*axis == 0 && is_direct_var_ref(d, *source, design_var)).then_some(*index)
    }
}

fn is_row_dot_contract(
    d: &Density<Constrained>,
    expr: ExprId,
    mat_expr: ExprId,
    obs_dim: DimId,
    vec_var: VarId,
) -> Option<ExprId> {
    let ExprKind::Contract { inputs, output } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if inputs.len() != 2 || !output.is_empty() {
        return None;
    }
    let check_pair = |(r_e, r_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
        if r_lbls.len() != 1 || v_lbls.len() != 1 || r_lbls[0] != v_lbls[0] {
            return None;
        }
        if !is_direct_var_ref(d, *v_e, vec_var) {
            return None;
        }
        match &d.exprs.get(*r_e)?.kind {
            ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } if *source == mat_expr && *dim == obs_dim && is_scalar_gather_index(d, *index, 0) => {
                Some(*index)
            }
            _ => None,
        }
    };
    check_pair(&inputs[0], &inputs[1]).or_else(|| check_pair(&inputs[1], &inputs[0]))
}

fn is_row_dot_contract_var(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    obs_dim: DimId,
    pred_dim: DimId,
    vec_var: VarId,
    transposed: bool,
) -> Option<ExprId> {
    let ExprKind::Contract { inputs, output } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if inputs.len() != 2 || !output.is_empty() {
        return None;
    }
    let check_pair = |(r_e, r_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
        if r_lbls.len() != 1 || v_lbls.len() != 1 || r_lbls[0] != v_lbls[0] {
            return None;
        }
        if !is_direct_var_ref(d, *v_e, vec_var) {
            return None;
        }
        match_design_row_gather(d, *r_e, design_var, obs_dim, pred_dim, transposed)
    };
    check_pair(&inputs[0], &inputs[1]).or_else(|| check_pair(&inputs[1], &inputs[0]))
}

fn is_matvec_sum_mul_var(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    obs_dim: DimId,
    pred_dim: DimId,
    vec_var: VarId,
    transposed: bool,
) -> bool {
    let Some(ExprKind::Reduce {
        op: ReduceOp::Sum,
        dims,
        arg,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if dims.as_slice() != [pred_dim] {
        return false;
    }
    let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(*arg).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    if obs_dim == pred_dim {
        return false;
    }
    let is_design = |e: ExprId| {
        if transposed {
            is_direct_var_ref(d, e, design_var) || is_transpose_of_var(d, e, design_var)
        } else {
            is_direct_var_ref(d, e, design_var)
        }
    };
    (is_design(args[0]) && is_direct_var_ref(d, args[1], vec_var))
        || (is_design(args[1]) && is_direct_var_ref(d, args[0], vec_var))
}

fn is_row_sum_mul_var(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    obs_dim: DimId,
    pred_dim: DimId,
    vec_var: VarId,
    transposed: bool,
) -> Option<ExprId> {
    let ExprKind::Reduce {
        op: ReduceOp::Sum,
        dims,
        arg,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if dims.as_slice() != [pred_dim] {
        return None;
    }
    let ExprKind::Map {
        op: MapOp::Mul,
        args,
    } = &d.exprs.get(*arg)?.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let check_pair = |r_e: ExprId, v_e: ExprId| -> Option<ExprId> {
        if !is_direct_var_ref(d, v_e, vec_var) {
            return None;
        }
        match_design_row_gather(d, r_e, design_var, obs_dim, pred_dim, transposed)
    };
    check_pair(args[0], args[1]).or_else(|| check_pair(args[1], args[0]))
}

/// Checks that `post_e` equals `pre_e` modulo exact replacement of every `(k -> v)` in `subst`.
fn exprs_match_with_subst(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    subst: &BTreeMap<ExprId, ExprId>,
) -> bool {
    if let Some(&expected_post) = subst.get(&pre_e) {
        return post_e == expected_post;
    }
    if pre_e == post_e && pre.exprs.get(pre_e).is_some() {
        return true;
    }
    let (Some(pre_n), Some(post_n)) = (pre.exprs.get(pre_e), post.exprs.get(post_e)) else {
        return false;
    };
    let (Some(pre_ch), Some(post_ch)) = (zip_expr_children(&pre_n.kind, &post_n.kind), Some(true))
    else {
        return false;
    };
    let _ = post_ch;
    pre_ch
        .into_iter()
        .all(|(a, b)| exprs_match_with_subst(pre, post, a, b, subst))
}

fn factors_match_with_subst(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_f: &Factor,
    post_f: &Factor,
    subst: &BTreeMap<ExprId, ExprId>,
) -> bool {
    if pre_f.id != post_f.id || pre_f.plates != post_f.plates {
        return false;
    }
    if !modifiers_match_with_fn(
        pre_f.modifier.as_ref(),
        post_f.modifier.as_ref(),
        &|a, b| exprs_match_with_subst(pre, post, a, b, subst),
    ) {
        return false;
    }
    match (&pre_f.kind, &post_f.kind) {
        (
            FactorKind::Dist {
                family: f1,
                value: v1,
                args: a1,
                role: r1,
            },
            FactorKind::Dist {
                family: f2,
                value: v2,
                args: a2,
                role: r2,
            },
        ) => {
            f1 == f2
                && r1 == r2
                && a1.len() == a2.len()
                && exprs_match_with_subst(pre, post, *v1, *v2, subst)
                && a1
                    .iter()
                    .zip(a2)
                    .all(|(&x, &y)| exprs_match_with_subst(pre, post, x, y, subst))
        }
        (
            FactorKind::Potential {
                expr: e1,
                scope: s1,
                role: r1,
            },
            FactorKind::Potential {
                expr: e2,
                scope: s2,
                role: r2,
            },
        ) => r1 == r2 && s1 == s2 && exprs_match_with_subst(pre, post, *e1, *e2, subst),
        _ => pre_f == post_f,
    }
}

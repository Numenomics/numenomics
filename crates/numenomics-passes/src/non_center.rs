//! Untrusted Pass 5 automatic Gaussian non-centering discovery and
//! certificate-emitting reparameterization (`theta[g] = mu + tau * z[g]`).

use crate::logquad::{collect_expr_vars, expr_uses_var, is_positive_expr, support_bounds_use_var};
use numenomics_cert::{
    CertError, CertWitness, NonCenterWitness, RULE_NON_CENTER, RewriteCertificate,
    THEOREM_NON_CENTER, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, Dtype, Evidence,
    ExprId, ExprKind, ExprStore, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelKind,
    Literal, MapOp, Rewrite, RuleId, SourceSpan, Support, VarDecl, VarId, VarKind,
};
use std::collections::BTreeSet;

/// Discovered and certified Pass 5 Gaussian non-centering rewrite.
#[derive(Debug, Clone)]
pub struct NonCenterRewrite {
    /// Original centered hierarchical latent variable name (e.g., `"alpha"`).
    pub centered_name: String,
    /// Original centered variable ID (becomes deterministic in `post`).
    pub centered_var: VarId,
    /// Fresh standardized latent variable name (e.g., `"alpha_z"`, or `"alpha_z_1"` on collision).
    pub non_centered_name: String,
    /// Fresh standardized latent variable ID (`z ~ normal(0, 1)`).
    pub non_centered_var: VarId,
    /// Plate dimension name (e.g., `"School"`).
    pub plate_dim_name: String,
    /// Plate dimension ID.
    pub plate_dim: DimId,
    /// Prior factor ID replaced by `normal(0, 1)`.
    pub prior_factor_id: FactorId,
    /// Replacement standard-normal prior factor ID.
    pub std_prior_factor_id: FactorId,
    /// Plate-free location expression `mu` (scalar or `[plate_dim]` vector in `post.exprs`).
    pub loc: ExprId,
    /// Plate-free scale expression `tau` (scalar or `[plate_dim]` vector in `post.exprs`).
    pub scale: ExprId,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

struct Candidate {
    var_idx: usize,
    var_id: VarId,
    plate_dim: DimId,
    prior_factor_id: FactorId,
    prior_span: SourceSpan,
    raw_loc: ExprId,
    raw_scale: ExprId,
}

#[derive(Debug, Clone, Copy)]
enum VectorizedExpr {
    /// Expression is plate-free (scalar inside the plate).
    Scalar(ExprId),
    /// Expression has been rewritten into a plate-free 1D tensor over `[plate_dim]`.
    Vector(ExprId),
}

impl VectorizedExpr {
    const fn expr_id(self) -> ExprId {
        match self {
            Self::Scalar(id) | Self::Vector(id) => id,
        }
    }
}

/// Attempts Pass 5 automatic non-centering on one surviving hierarchical Gaussian
/// variable in `pre` whose scale depends on a latent parameter (funnel geometry).
///
/// Emits a [`RewriteCertificate`] and immediately replays it through the trusted
/// [`verify_certificate`] checker before returning `Evidence::Proved`.
///
/// For callers that also have model-level `emits` or eliminated variable names to avoid,
/// prefer [`non_center_one_with_reserved`].
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
pub fn non_center_one(
    pre: &Density<Constrained>,
    already_non_centered: &[VarId],
) -> Result<Option<NonCenterRewrite>, CertError> {
    non_center_one_with_reserved(pre, already_non_centered, &[])
}

/// Like [`non_center_one`], additionally guaranteeing that the freshly allocated
/// standardized auxiliary variable name does not collide with any name in `reserved_names`
/// (such as `model.vars` or `model.emits`).
///
/// When multiple hierarchical levels are eligible (e.g., `v[h] ~ normal(mu, t1)` and
/// `u[j] ~ normal(v[h[j]], t2)`), selects a parent-first candidate in topological order
/// so deterministic reconstruction bindings and downstream audits always evaluate parents
/// before children.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn non_center_one_with_reserved(
    pre: &Density<Constrained>,
    already_non_centered: &[VarId],
    reserved_names: &[&str],
) -> Result<Option<NonCenterRewrite>, CertError> {
    let mut candidates = Vec::new();
    for (var_idx, var) in pre.state_vars.iter().enumerate() {
        if already_non_centered.contains(&var.id) {
            continue;
        }
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];

        // Find matching unmodified Gaussian prior `theta[g] ~ normal(loc, scale)`.
        let Some((prior_factor, raw_loc, raw_scale)) = find_prior_normal(pre, var.id, plate_dim)
        else {
            continue;
        };

        // Ensure `loc`, `scale`, and other variables' support bounds do not reference `var.id`.
        if expr_uses_var(pre, raw_loc, var.id)
            || expr_uses_var(pre, raw_scale, var.id)
            || support_bounds_use_var(pre, var.id)
        {
            continue;
        }

        // Only fire automatically on funnel geometry: `scale` must be algebraically positive
        // AND depend on a surviving latent parameter (e.g., `tau` or `sigma_u`).
        if !is_positive_expr(pre, raw_scale) || !expr_depends_on_state_var(pre, raw_scale) {
            continue;
        }

        // Ensure any `PlateIndex(plate_dim)` in `loc` or `scale` can be lifted cleanly
        // into a plate-free 1D expression over `[plate_dim]` (and reject foreign plate indices).
        if !can_vectorize_plate_expr(pre, raw_loc, plate_dim)
            || !can_vectorize_plate_expr(pre, raw_scale, plate_dim)
        {
            continue;
        }

        candidates.push(Candidate {
            var_idx,
            var_id: var.id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            prior_span: prior_factor.span,
            raw_loc,
            raw_scale,
        });
    }

    if candidates.is_empty() {
        return Ok(None);
    }

    // Topological parent-first selection: prefer the first candidate whose `loc` and `scale`
    // do not depend on any other eligible candidate in `pre.state_vars`.
    let candidate_ids: BTreeSet<VarId> = candidates.iter().map(|c| c.var_id).collect();
    let chosen = candidates
        .iter()
        .find(|cand| {
            let mut deps = Vec::new();
            collect_expr_vars(pre, cand.raw_loc, &mut deps);
            collect_expr_vars(pre, cand.raw_scale, &mut deps);
            !deps
                .iter()
                .any(|vid| *vid != cand.var_id && candidate_ids.contains(vid))
        })
        .unwrap_or(&candidates[0]);

    let var = &pre.state_vars[chosen.var_idx];
    let plate_dim = chosen.plate_dim;
    let raw_loc = chosen.raw_loc;
    let raw_scale = chosen.raw_scale;

    // Allocate fresh `VarId`, `FactorId`, and non-colliding auxiliary name.
    let next_var_id = VarId(
        pre.state_vars
            .iter()
            .chain(&pre.data_vars)
            .chain(&pre.deterministic_vars)
            .map(|v| v.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );
    let next_factor_id = FactorId(
        pre.factors
            .iter()
            .map(|f| f.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );
    let z_name = allocate_fresh_z_name(pre, &var.name, reserved_names);
    let z_decl = VarDecl {
        id: next_var_id,
        name: z_name.clone(),
        kind: VarKind::Param,
        ty: var.ty.clone(),
        init: None,
        span: var.span,
    };

    // Construct post-rewrite `Density<Constrained>`.
    let mut post = pre.clone();
    if let Some(slot) = post.state_vars.iter_mut().find(|v| v.id == var.id) {
        *slot = z_decl;
    }

    // Lift any `PlateIndex(plate_dim)` in `raw_loc` / `raw_scale` into plate-free
    // scalar or `[plate_dim]` vector expressions in `post.exprs` (no-op when already plate-free).
    // These lifted expressions are stored directly in `post.deterministic_vars` so that
    // `post_constrained` has zero dangling `PlateIndex` nodes and `numenomics-cert` verifies them.
    let Some(vec_loc) = vectorize_plate_expr(&mut post.exprs, pre, raw_loc, plate_dim) else {
        return Ok(None);
    };
    let Some(vec_scale) = vectorize_plate_expr(&mut post.exprs, pre, raw_scale, plate_dim) else {
        return Ok(None);
    };
    let vec_loc = vec_loc.expr_id();
    let vec_scale = vec_scale.expr_id();

    let span = var.span;
    let z_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(next_var_id),
            dims: Vec::new(),
        },
        span,
    );
    let scaled_z = post.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![vec_scale, z_ref],
        },
        span,
    );
    let affine_init = post.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![vec_loc, scaled_z],
        },
        span,
    );

    let mut centered_det = var.clone();
    centered_det.kind = VarKind::Deterministic;
    centered_det.init = Some(affine_init);
    post.deterministic_vars.push(centered_det);

    // Replace `theta[g] ~ normal(loc, scale)` with `z[g] ~ normal(0, 1)`.
    let p_idx = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(plate_dim),
            dims: Vec::new(),
        },
        chosen.prior_span,
    );
    let z_g = post.exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: plate_dim,
            axis: 0,
            index: p_idx,
        },
        chosen.prior_span,
    );
    let zero = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        chosen.prior_span,
    );
    let one = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        chosen.prior_span,
    );
    post.factors.retain(|f| f.id != chosen.prior_factor_id);
    post.factors.push(Factor {
        id: next_factor_id,
        plates: vec![plate_dim],
        kind: FactorKind::Dist {
            family: DistFamily::Normal,
            value: z_g,
            args: vec![zero, one],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: chosen.prior_span,
    });

    let witness = NonCenterWitness {
        centered_var: var.id,
        non_centered_var: next_var_id,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        std_prior_factor_id: next_factor_id,
        loc: raw_loc,
        scale: raw_scale,
    };

    let cert = RewriteCertificate::seal(
        RULE_NON_CENTER,
        THEOREM_NON_CENTER,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::NonCenter(witness),
    );

    // Trusted replay verification!
    verify_certificate(pre, &post, &cert)?;

    let plate_dim_name = pre
        .dims
        .iter()
        .find(|d| d.id == plate_dim)
        .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());

    let reconstruct = Kernel::new(KernelKind::Deterministic {
        bindings: vec![(var.id, affine_init)],
    });

    let short_hash = &cert.digest.to_hex()[..6];
    let decision = Decision {
        pass: 5,
        rule: RuleId::new(RULE_NON_CENTER),
        status: DecisionStatus::Fired,
        reason: format!(
            "{}[{plate_dim_name}] = loc + scale * {z_name}, cert=Proved@{short_hash}",
            var.name
        ),
        spans: vec![chosen.prior_span],
        predicted_cost: Some(0.0),
    };

    let rewrite = Rewrite {
        post,
        reconstruct,
        rule: RuleId::new(RULE_NON_CENTER),
        evidence: Evidence::Proved {
            theorem: THEOREM_NON_CENTER.to_owned(),
            witness_hash: cert.digest,
        },
        explain: decision,
    };

    Ok(Some(NonCenterRewrite {
        centered_name: var.name.clone(),
        centered_var: var.id,
        non_centered_name: z_name,
        non_centered_var: next_var_id,
        plate_dim_name,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        std_prior_factor_id: next_factor_id,
        loc: vec_loc,
        scale: vec_scale,
        certificate: cert,
        rewrite,
    }))
}

fn allocate_fresh_z_name(
    pre: &Density<Constrained>,
    base: &str,
    reserved_names: &[&str],
) -> String {
    let mut taken: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    taken.extend(reserved_names.iter().copied());

    let primary = format!("{base}_z");
    if !taken.contains(primary.as_str()) {
        return primary;
    }
    for suffix in 1usize.. {
        let candidate = format!("{base}_z_{suffix}");
        if !taken.contains(candidate.as_str()) {
            return candidate;
        }
    }
    unreachable!("unbounded suffix iterator always yields a fresh name")
}

fn find_prior_normal(
    d: &Density<Constrained>,
    var: VarId,
    plate_dim: DimId,
) -> Option<(&Factor, ExprId, ExprId)> {
    for factor in &d.factors {
        if factor.plates != [plate_dim] || factor.modifier.is_some() {
            continue;
        }
        if let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
            && args.len() == 2
            && is_plate_gather(d, *value, var, plate_dim)
        {
            return Some((factor, args[0], args[1]));
        }
    }
    None
}

fn is_plate_gather(d: &Density<Constrained>, expr: ExprId, var: VarId, dim: DimId) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    *gdim == dim
        && matches!(
            d.exprs.get(*source).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) if *vid == var
        )
        && matches!(
            d.exprs.get(*index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim
        )
}

fn expr_depends_on_state_var(d: &Density<Constrained>, expr: ExprId) -> bool {
    let mut vars = Vec::new();
    collect_expr_vars(d, expr, &mut vars);
    vars.iter()
        .any(|vid| d.state_vars.iter().any(|sv| sv.id == *vid))
}

fn can_vectorize_plate_expr(d: &Density<Constrained>, expr: ExprId, plate_dim: DimId) -> bool {
    let mut scratch = d.exprs.clone();
    vectorize_plate_expr(&mut scratch, d, expr, plate_dim).is_some()
}

fn vectorize_plate_expr(
    exprs: &mut ExprStore,
    d: &Density<Constrained>,
    expr: ExprId,
    plate_dim: DimId,
) -> Option<VectorizedExpr> {
    if !expr_has_any_plate_index(d, expr) {
        return Some(VectorizedExpr::Scalar(expr));
    }
    let node = d.exprs.get(expr)?;
    let span = node.span;
    match &node.kind {
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => {
            if expr_has_any_plate_index(d, *source) || expr_1d_dim(d, *source) != Some(*dim) {
                return None;
            }
            if matches!(
                d.exprs.get(*index).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(p),
                    ..
                }) if *p == plate_dim
            ) {
                return (*dim == plate_dim).then_some(VectorizedExpr::Vector(*source));
            }
            let VectorizedExpr::Vector(vec_index) =
                vectorize_plate_expr(exprs, d, *index, plate_dim)?
            else {
                return None;
            };
            let lifted = exprs.push(
                ExprKind::Gather {
                    source: *source,
                    dim: *dim,
                    axis: 0,
                    index: vec_index,
                },
                span,
            );
            Some(VectorizedExpr::Vector(lifted))
        }
        ExprKind::Map { op, args } if is_vectorizable_map_op(*op) => {
            let mut vec_args = Vec::with_capacity(args.len());
            let mut any_vec = false;
            for &a in args {
                let lifted = vectorize_plate_expr(exprs, d, a, plate_dim)?;
                if matches!(lifted, VectorizedExpr::Vector(_)) {
                    any_vec = true;
                }
                vec_args.push(lifted.expr_id());
            }
            if !any_vec {
                return Some(VectorizedExpr::Scalar(expr));
            }
            let lifted = exprs.push(
                ExprKind::Map {
                    op: *op,
                    args: vec_args,
                },
                span,
            );
            Some(VectorizedExpr::Vector(lifted))
        }
        _ => None,
    }
}

fn expr_has_any_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(_),
            ..
        } => true,
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args.iter().any(|&a| expr_has_any_plate_index(d, a)),
        ExprKind::Call { kernel, args } => {
            args.iter().any(|&a| expr_has_any_plate_index(d, a))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_has_any_plate_index(d, ode.rhs))
        }
        ExprKind::Reduce { arg, .. } => expr_has_any_plate_index(d, *arg),
        ExprKind::Gather { source, index, .. } => {
            expr_has_any_plate_index(d, *source) || expr_has_any_plate_index(d, *index)
        }
        ExprKind::Contract { inputs, .. } => {
            inputs.iter().any(|&(e, _)| expr_has_any_plate_index(d, e))
        }
        ExprKind::Scan { init, body, .. } => {
            expr_has_any_plate_index(d, *init) || expr_has_any_plate_index(d, *body)
        }
        ExprKind::LinOp(lo) => {
            let mut exprs = Vec::new();
            lo.collect_exprs(&mut exprs);
            exprs.iter().any(|&e| expr_has_any_plate_index(d, e))
        }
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
        } => (expr_1d_dim(d, *source) == Some(*dim)).then(|| expr_1d_dim(d, *index))?,
        ExprKind::Map { op, args } if is_vectorizable_map_op(*op) => {
            let mut common: Option<DimId> = None;
            for &a in args {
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
        } => expr_1d_dim(d, *source) == Some(*dim) && expr_is_scalar(d, *index),
        ExprKind::Map { op, args } if is_vectorizable_map_op(*op) => {
            args.iter().all(|&a| expr_is_scalar(d, a))
        }
        _ => false,
    }
}

const fn is_vectorizable_map_op(op: MapOp) -> bool {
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

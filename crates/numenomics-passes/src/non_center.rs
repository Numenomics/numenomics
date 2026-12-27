//! Untrusted Pass 5 automatic Gaussian non-centering discovery and
//! certificate-emitting reparameterization (`theta[g] = mu + tau * z[g]`).

use crate::logquad::{collect_expr_vars, expr_uses_var, is_positive_expr, support_bounds_use_var};
use numenomics_cert::{
    CertError, CertWitness, NonCenterWitness, RULE_NON_CENTER, RewriteCertificate,
    THEOREM_NON_CENTER, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, Dtype, Evidence,
    ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelKind, Literal, MapOp,
    Rewrite, RuleId, Support, VarDecl, VarId, VarKind,
};

/// Discovered and certified Pass 5 Gaussian non-centering rewrite.
#[derive(Debug, Clone)]
pub struct NonCenterRewrite {
    /// Original centered hierarchical latent variable name (e.g., `"alpha"`).
    pub centered_name: String,
    /// Original centered variable ID (becomes deterministic in `post`).
    pub centered_var: VarId,
    /// Fresh standardized latent variable name (e.g., `"alpha_z"`).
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
    /// Location expression `mu`.
    pub loc: ExprId,
    /// Scale expression `tau`.
    pub scale: ExprId,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Attempts Pass 5 automatic non-centering on one surviving hierarchical Gaussian
/// variable in `pre` whose scale depends on a latent parameter (funnel geometry).
///
/// Emits a [`RewriteCertificate`] and immediately replays it through the trusted
/// [`verify_certificate`] checker before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn non_center_one(
    pre: &Density<Constrained>,
    already_non_centered: &[VarId],
) -> Result<Option<NonCenterRewrite>, CertError> {
    for var in &pre.state_vars {
        if already_non_centered.contains(&var.id) {
            continue;
        }
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];

        // Find matching unmodified Gaussian prior `theta[g] ~ normal(loc, scale)`.
        let Some((prior_factor, loc, scale)) = find_prior_normal(pre, var.id, plate_dim) else {
            continue;
        };

        // Ensure `loc`, `scale`, and other variables' support bounds do not reference `var.id`.
        if expr_uses_var(pre, loc, var.id)
            || expr_uses_var(pre, scale, var.id)
            || support_bounds_use_var(pre, var.id)
        {
            continue;
        }

        // Only fire automatically on funnel geometry: `scale` must be algebraically positive
        // AND depend on a surviving latent parameter (e.g., `tau` or `sigma_u`).
        if !is_positive_expr(pre, scale) || !expr_depends_on_state_var(pre, scale) {
            continue;
        }

        // Allocate fresh `VarId` and `FactorId`.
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
        let z_name = format!("{}_z", var.name);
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
                args: vec![scale, z_ref],
            },
            span,
        );
        let affine_init = post.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![loc, scaled_z],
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
            prior_factor.span,
        );
        let z_g = post.exprs.push(
            ExprKind::Gather {
                source: z_ref,
                dim: plate_dim,
                axis: 0,
                index: p_idx,
            },
            prior_factor.span,
        );
        let zero = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            prior_factor.span,
        );
        let one = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            prior_factor.span,
        );
        post.factors.retain(|f| f.id != prior_factor.id);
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
            span: prior_factor.span,
        });

        let witness = NonCenterWitness {
            centered_var: var.id,
            non_centered_var: next_var_id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            std_prior_factor_id: next_factor_id,
            loc,
            scale,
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
            spans: vec![prior_factor.span],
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

        return Ok(Some(NonCenterRewrite {
            centered_name: var.name.clone(),
            centered_var: var.id,
            non_centered_name: z_name,
            non_centered_var: next_var_id,
            plate_dim_name,
            plate_dim,
            prior_factor_id: prior_factor.id,
            std_prior_factor_id: next_factor_id,
            loc,
            scale,
            certificate: cert,
            rewrite,
        }));
    }

    Ok(None)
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

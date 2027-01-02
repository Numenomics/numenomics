//! Untrusted Pass 4 multivariate `BlockDiag(k)` varying-slopes discovery and
//! certificate-emitting elimination (`(1 + x | group)` / `radon` / Statistical Rethinking ch. 14).

use crate::logquad::{expr_uses_var, is_positive_expr, support_bounds_use_var};
use numenomics_cert::{
    CertError, CertWitness, KERNEL_LOGQUAD_MV_COND_LINEAR, KERNEL_LOGQUAD_MV_COND_PREC,
    LogQuadBlockDiagMvWitness, RULE_LOGQUAD_BLOCK_DIAG_MV, RewriteCertificate,
    THEOREM_LOGQUAD_BLOCK_DIAG_MV, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, Dtype, Evidence,
    ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId, KernelKind,
    LinOp, MapOp, Rewrite, RuleId, Support, VarId,
};

/// Discovered and certified multivariate `BlockDiag(k)` varying-slopes elimination record.
#[derive(Debug, Clone)]
pub struct BlockDiagMvElimination {
    /// Original user-facing varying-slopes variable name (e.g., `"beta"`).
    pub eliminated_name: String,
    /// Eliminated 2D `Real[group_dim, feature_dim]` variable ID.
    pub eliminated_var: VarId,
    /// Group plate dimension name (e.g., `"Group"`).
    pub group_dim_name: String,
    /// Group plate dimension ID.
    pub group_dim: DimId,
    /// Feature dimension name (e.g., `"K"`).
    pub feature_dim_name: String,
    /// Feature dimension ID.
    pub feature_dim: DimId,
    /// Observation plate dimension name (e.g., `"Obs"`).
    pub obs_dim_name: String,
    /// Observation plate dimension ID.
    pub obs_dim: DimId,
    /// Prior mean vector variable ID (`mu: real[K]`).
    pub prior_mu_var: VarId,
    /// Prior mean vector variable name.
    pub prior_mu_name: String,
    /// Optional prior scale vector variable ID (`tau: positive[K]`).
    pub prior_tau_var: Option<VarId>,
    /// Optional prior Cholesky correlation variable ID (`l_omega: chol_corr[K]`).
    pub prior_chol_corr_var: Option<VarId>,
    /// Observation scale variable ID (`sigma: positive`).
    pub obs_sigma_var: VarId,
    /// Design matrix data variable name (`X: real[Obs, K]`).
    pub design_name: String,
    /// Group index map data variable name (`group: index[Group][Obs]`).
    pub group_map_name: String,
    /// Observed response data variable name (`y: real[Obs]`).
    pub obs_y_name: String,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Attempts Pass 4 multivariate `BlockDiag(k)` varying-slopes elimination on `pre`.
///
/// Matches:
/// ```text
/// plate g in Group {
///     beta[g]: real[K] ~ mv_normal_chol(mu, L_cov)
/// }
/// plate i in Obs {
///     observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
/// }
/// ```
/// where `L_cov` is `diag(tau) @ l_omega`, `l_omega`, or `diag(tau)`.
///
/// Emits a [`RewriteCertificate`] and immediately replays it through the trusted
/// [`verify_certificate`] checker before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_block_diag_mv(
    pre: &Density<Constrained>,
) -> Result<Option<BlockDiagMvElimination>, CertError> {
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 2
        {
            continue;
        }
        let group_dim = var.ty.dims[0];
        let feature_dim = var.ty.dims[1];
        if group_dim == feature_dim {
            continue;
        }

        let Some(prior) = find_mv_prior(pre, var.id, group_dim, feature_dim) else {
            continue;
        };
        let Some(obs) = find_mv_obs(pre, var.id, group_dim, feature_dim) else {
            continue;
        };

        // Ensure strict algebraic positivity on observation scale (and tau if present).
        if !is_positive_expr(pre, obs.sigma_expr) {
            continue;
        }
        if let Some(tau_id) = prior.tau_var
            && !var_has_nonneg_lower(pre, tau_id)
        {
            continue;
        }

        // Exhaustiveness: eliminated variable must not leak into any other factor, deterministic var, modifier, or support bound.
        if support_bounds_use_var(pre, var.id)
            || pre
                .deterministic_vars
                .iter()
                .any(|dv| dv.init.is_some_and(|e| expr_uses_var(pre, e, var.id)))
            || pre.factors.iter().any(|f| {
                f.id != prior.factor.id && f.id != obs.factor.id && factor_uses_var(pre, f, var.id)
            })
        {
            continue;
        }

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != var.id);
        post.factors
            .retain(|f| f.id != prior.factor.id && f.id != obs.factor.id);

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let span = prior.factor.span.merge(obs.factor.span);
        let mut scope = vec![prior.mu_var, obs.sigma_var];
        let mut call_args = vec![
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(prior.mu_var),
                    dims: Vec::new(),
                },
                span,
            ),
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(obs.sigma_var),
                    dims: Vec::new(),
                },
                span,
            ),
        ];
        if let Some(tau_id) = prior.tau_var {
            scope.push(tau_id);
            call_args.push(post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(tau_id),
                    dims: Vec::new(),
                },
                span,
            ));
        }
        if let Some(chol_id) = prior.chol_corr_var {
            scope.push(chol_id);
            call_args.push(post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(chol_id),
                    dims: Vec::new(),
                },
                span,
            ));
        }
        scope.sort_unstable();
        scope.dedup();

        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(RULE_LOGQUAD_BLOCK_DIAG_MV),
                args: call_args,
            },
            span,
        );
        post.factors.push(Factor {
            id: next_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope,
                role: numenomics_model::PotentialRole::Raw,
            },
            modifier: None,
            span,
        });

        let obs_y_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs.obs_y_var),
                dims: Vec::new(),
            },
            span,
        );
        let obs_sigma_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs.sigma_var),
                dims: Vec::new(),
            },
            span,
        );
        let design_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs.design_var),
                dims: Vec::new(),
            },
            span,
        );
        let group_map_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs.group_map_var),
                dims: Vec::new(),
            },
            span,
        );
        let prior_mu_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(prior.mu_var),
                dims: Vec::new(),
            },
            span,
        );
        let prior_tau_ref = prior.tau_var.map(|tau_id| {
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(tau_id),
                    dims: Vec::new(),
                },
                span,
            )
        });
        let prior_chol_ref = prior.chol_corr_var.map(|chol_id| {
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(chol_id),
                    dims: Vec::new(),
                },
                span,
            )
        });

        let mut prec_args = vec![obs_sigma_ref, design_ref, group_map_ref];
        if let Some(tau_e) = prior_tau_ref {
            prec_args.push(tau_e);
        }
        if let Some(chol_e) = prior_chol_ref {
            prec_args.push(chol_e);
        }
        let reconstruct_precision = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_MV_COND_PREC),
                args: prec_args,
            },
            span,
        );

        let mut lin_args = vec![
            obs_y_ref,
            obs_sigma_ref,
            design_ref,
            group_map_ref,
            prior_mu_ref,
        ];
        if let Some(tau_e) = prior_tau_ref {
            lin_args.push(tau_e);
        }
        if let Some(chol_e) = prior_chol_ref {
            lin_args.push(chol_e);
        }
        let reconstruct_linear = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_MV_COND_LINEAR),
                args: lin_args,
            },
            span,
        );

        let witness = LogQuadBlockDiagMvWitness {
            eliminated_var: var.id,
            group_dim,
            feature_dim,
            prior_factor: prior.factor.id,
            obs_factor: obs.factor.id,
            marginal_factor: next_factor_id,
            prior_mu_var: prior.mu_var,
            prior_tau_var: prior.tau_var,
            prior_chol_corr_var: prior.chol_corr_var,
            obs_sigma_var: obs.sigma_var,
            design_var: obs.design_var,
            group_map_var: obs.group_map_var,
            obs_y_var: obs.obs_y_var,
            reconstruct_precision,
            reconstruct_linear,
        };

        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG_MV,
            THEOREM_LOGQUAD_BLOCK_DIAG_MV,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadBlockDiagMv(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

        let group_dim_name = dim_name(pre, group_dim);
        let feature_dim_name = dim_name(pre, feature_dim);
        let obs_dim_name = dim_name(pre, obs.obs_dim);
        let prior_mu_name = var_name(pre, prior.mu_var);
        let design_name = var_name(pre, obs.design_var);
        let group_map_name = var_name(pre, obs.group_map_var);
        let obs_y_name = var_name(pre, obs.obs_y_var);

        let cond_prec = LinOp::BlockDiag {
            dim: group_dim,
            block: Box::new(LinOp::Dense {
                dim: feature_dim,
                matrix: reconstruct_precision,
            }),
        };
        let reconstruct = Kernel::new(KernelKind::GaussianConditional {
            eliminated: vec![var.id],
            precision: cond_prec,
            linear: reconstruct_linear,
        });

        let short_hash = &cert.digest.to_hex()[..6];
        let decision = Decision {
            pass: 4,
            rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG_MV),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{group_dim_name}, {feature_dim_name}]: {group_dim_name}*{feature_dim_name} varying-slope coords eliminated via k×k BlockDiag Cholesky, cert=Proved@{short_hash}",
                var.name
            ),
            spans: vec![prior.factor.span, obs.factor.span],
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG_MV),
            evidence: Evidence::Proved {
                theorem: THEOREM_LOGQUAD_BLOCK_DIAG_MV.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(BlockDiagMvElimination {
            eliminated_name: var.name.clone(),
            eliminated_var: var.id,
            group_dim_name,
            group_dim,
            feature_dim_name,
            feature_dim,
            obs_dim_name,
            obs_dim: obs.obs_dim,
            prior_mu_var: prior.mu_var,
            prior_mu_name,
            prior_tau_var: prior.tau_var,
            prior_chol_corr_var: prior.chol_corr_var,
            obs_sigma_var: obs.sigma_var,
            design_name,
            group_map_name,
            obs_y_name,
            certificate: cert,
            rewrite,
        }));
    }

    Ok(None)
}

struct MvPriorMatch<'a> {
    factor: &'a Factor,
    mu_var: VarId,
    tau_var: Option<VarId>,
    chol_corr_var: Option<VarId>,
}

struct MvObsMatch<'a> {
    factor: &'a Factor,
    obs_dim: DimId,
    obs_y_var: VarId,
    design_var: VarId,
    group_map_var: VarId,
    sigma_var: VarId,
    sigma_expr: ExprId,
}

fn find_mv_prior(
    d: &Density<Constrained>,
    beta_var: VarId,
    group_dim: DimId,
    feature_dim: DimId,
) -> Option<MvPriorMatch<'_>> {
    for factor in &d.factors {
        if factor.plates != [group_dim] || factor.modifier.is_some() {
            continue;
        }
        let FactorKind::Dist {
            family: DistFamily::MvNormalChol,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
        else {
            continue;
        };
        if args.len() != 2 || !is_plate_gather(d, *value, beta_var, group_dim) {
            continue;
        }
        let Some(mu_var) = extract_var_ref(d, args[0]) else {
            continue;
        };
        let valid_mu = d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .any(|v| v.id == mu_var && v.ty.dtype == Dtype::Real && v.ty.dims == [feature_dim]);
        if !valid_mu {
            continue;
        }
        let Some((tau_var, chol_corr_var)) = parse_mv_chol_scale(d, args[1], feature_dim) else {
            continue;
        };
        return Some(MvPriorMatch {
            factor,
            mu_var,
            tau_var,
            chol_corr_var,
        });
    }
    None
}

fn find_mv_obs(
    d: &Density<Constrained>,
    beta_var: VarId,
    group_dim: DimId,
    feature_dim: DimId,
) -> Option<MvObsMatch<'_>> {
    for factor in &d.factors {
        if factor.plates.len() != 1 || factor.modifier.is_some() {
            continue;
        }
        let obs_dim = factor.plates[0];
        let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } = &factor.kind
        else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }
        let Some(obs_y_var) = extract_data_plate_gather(d, *value, obs_dim) else {
            continue;
        };
        if !d
            .data_vars
            .iter()
            .any(|v| v.id == obs_y_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_dim])
        {
            continue;
        }
        let Some(sigma_var) = extract_var_ref(d, args[1]) else {
            continue;
        };
        let valid_sigma = d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .any(|v| v.id == sigma_var && v.ty.dtype == Dtype::Real && v.ty.dims.is_empty());
        if !valid_sigma {
            continue;
        }
        let Some((design_var, group_map_var)) =
            parse_mv_dot_mean(d, args[0], beta_var, group_dim, feature_dim, obs_dim)
        else {
            continue;
        };
        return Some(MvObsMatch {
            factor,
            obs_dim,
            obs_y_var,
            design_var,
            group_map_var,
            sigma_var,
            sigma_expr: args[1],
        });
    }
    None
}

fn unwrap_deterministic(d: &Density<Constrained>, mut expr: ExprId) -> ExprId {
    let mut visited = Vec::new();
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
    {
        if visited.contains(vid) {
            break;
        }
        let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
        else {
            break;
        };
        visited.push(*vid);
        expr = init;
    }
    expr
}

fn parse_mv_chol_scale(
    d: &Density<Constrained>,
    expr: ExprId,
    feature_dim: DimId,
) -> Option<(Option<VarId>, Option<VarId>)> {
    let expr = unwrap_deterministic(d, expr);
    match d.exprs.get(expr)?.kind.clone() {
        ExprKind::Contract { inputs, output }
            if inputs.len() == 2
                && output.as_slice() == [0, 2]
                && inputs[0].1.as_slice() == [0, 1]
                && inputs[1].1.as_slice() == [1, 2] =>
        {
            let tau_var = extract_diag_var(d, inputs[0].0, feature_dim)?;
            let chol_var = extract_var_ref(d, unwrap_deterministic(d, inputs[1].0))?;
            if is_valid_tau(d, tau_var, feature_dim) && is_valid_chol(d, chol_var, feature_dim) {
                Some((Some(tau_var), Some(chol_var)))
            } else {
                None
            }
        }
        ExprKind::Map {
            op: MapOp::Mul,
            args,
        } if args.len() == 2 => {
            let tau_var = extract_var_ref(d, unwrap_deterministic(d, args[0]))?;
            let chol_var = extract_var_ref(d, unwrap_deterministic(d, args[1]))?;
            if is_valid_tau(d, tau_var, feature_dim) && is_valid_chol(d, chol_var, feature_dim) {
                Some((Some(tau_var), Some(chol_var)))
            } else {
                None
            }
        }
        ExprKind::LinOp(LinOp::Diag { dim, diag }) if dim == feature_dim => {
            let tau_var = extract_var_ref(d, diag)?;
            is_valid_tau(d, tau_var, feature_dim).then_some((Some(tau_var), None))
        }
        ExprKind::Atom {
            atom: Atom::Ref(chol_var),
            ..
        } if is_valid_chol(d, chol_var, feature_dim) => Some((None, Some(chol_var))),
        _ => None,
    }
}

fn extract_diag_var(d: &Density<Constrained>, expr: ExprId, feature_dim: DimId) -> Option<VarId> {
    let expr = unwrap_deterministic(d, expr);
    match d.exprs.get(expr)?.kind {
        ExprKind::LinOp(LinOp::Diag { dim, diag }) if dim == feature_dim => {
            extract_var_ref(d, diag)
        }
        _ => None,
    }
}

fn is_valid_tau(d: &Density<Constrained>, vid: VarId, feature_dim: DimId) -> bool {
    d.state_vars.iter().chain(&d.data_vars).any(|v| {
        v.id == vid
            && v.ty.dtype == Dtype::Real
            && v.ty.dims == [feature_dim]
            && var_has_nonneg_lower(d, vid)
    })
}

fn is_valid_chol(d: &Density<Constrained>, vid: VarId, feature_dim: DimId) -> bool {
    d.state_vars.iter().chain(&d.data_vars).any(|v| {
        v.id == vid
            && v.ty.dtype == Dtype::Real
            && v.ty.dims == [feature_dim, feature_dim]
            && (v.ty.support == Support::CholCorr(feature_dim)
                || v.ty.support == Support::CholCov(feature_dim, feature_dim)
                || v.ty.support == Support::Spd(feature_dim))
    })
}

fn var_has_nonneg_lower(d: &Density<Constrained>, vid: VarId) -> bool {
    let const_real = |e: ExprId| match d.exprs.get(e).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(c)),
            ..
        }) if c.is_finite() => Some(*c),
        Some(ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Int(c)),
            ..
        }) =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(*c as f64)
        }
        _ => None,
    };
    let Some(v) = d
        .state_vars
        .iter()
        .chain(&d.data_vars)
        .find(|v| v.id == vid)
    else {
        return false;
    };
    match v.ty.support {
        Support::Lower(lo) => const_real(lo).is_some_and(|c| c >= 0.0),
        Support::Interval(lo, hi) => matches!(
            (const_real(lo), const_real(hi)),
            (Some(a), Some(b)) if a >= 0.0 && b > a
        ),
        _ => false,
    }
}

fn parse_mv_dot_mean(
    d: &Density<Constrained>,
    expr: ExprId,
    beta_var: VarId,
    group_dim: DimId,
    feature_dim: DimId,
    obs_dim: DimId,
) -> Option<(VarId, VarId)> {
    let ExprKind::Contract { inputs, output } = d.exprs.get(expr)?.kind.clone() else {
        return None;
    };
    if inputs.len() != 2 || !output.is_empty() || inputs[0].1.len() != 1 || inputs[1].1.len() != 1 {
        return None;
    }
    if inputs[0].1[0] != inputs[1].1[0] {
        return None;
    }
    let a = inputs[0].0;
    let b = inputs[1].0;
    try_dot_pair(d, a, b, beta_var, group_dim, feature_dim, obs_dim)
        .or_else(|| try_dot_pair(d, b, a, beta_var, group_dim, feature_dim, obs_dim))
}

fn try_dot_pair(
    d: &Density<Constrained>,
    design_expr: ExprId,
    beta_expr: ExprId,
    beta_var: VarId,
    group_dim: DimId,
    feature_dim: DimId,
    obs_dim: DimId,
) -> Option<(VarId, VarId)> {
    let design_var = extract_data_plate_gather(d, design_expr, obs_dim)?;
    let valid_design = d.data_vars.iter().any(|v| {
        v.id == design_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_dim, feature_dim]
    });
    if !valid_design {
        return None;
    }
    let group_map_var = extract_indexed_beta_gather(d, beta_expr, beta_var, group_dim, obs_dim)?;
    let valid_group = d.data_vars.iter().any(|v| {
        v.id == group_map_var && v.ty.dtype == Dtype::Index(group_dim) && v.ty.dims == [obs_dim]
    });
    valid_group.then_some((design_var, group_map_var))
}

fn extract_indexed_beta_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    beta_var: VarId,
    group_dim: DimId,
    obs_dim: DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if dim != group_dim || extract_var_ref(d, source) != Some(beta_var) {
        return None;
    }
    extract_data_plate_gather(d, index, obs_dim)
}

fn extract_data_plate_gather(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if gdim != dim || !is_plate_index(d, index, dim) {
        return None;
    }
    let vid = extract_var_ref(d, source)?;
    d.data_vars.iter().any(|v| v.id == vid).then_some(vid)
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
    *gdim == dim && extract_var_ref(d, *source) == Some(var) && is_plate_index(d, *index, dim)
}

fn extract_var_ref(d: &Density<Constrained>, expr: ExprId) -> Option<VarId> {
    match d.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(vid),
        _ => None,
    }
}

fn is_plate_index(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
}

fn factor_uses_var(d: &Density<Constrained>, factor: &Factor, target: VarId) -> bool {
    if factor.modifier.as_ref().is_some_and(|modifier| {
        modifier
            .exprs()
            .into_iter()
            .any(|e| expr_uses_var(d, e, target))
    }) {
        return true;
    }
    match &factor.kind {
        FactorKind::Dist { value, args, .. } => {
            expr_uses_var(d, *value, target) || args.iter().any(|&a| expr_uses_var(d, a, target))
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
                || expr_uses_var(d, *linear, target)
                || expr_uses_var(d, *constant, target)
                || linop_exprs.iter().any(|&e| expr_uses_var(d, e, target))
        }
        FactorKind::Table {
            finite_vars,
            logits,
        } => finite_vars.contains(&target) || expr_uses_var(d, *logits, target),
        FactorKind::Potential { expr, scope, role } => {
            scope.contains(&target)
                || expr_uses_var(d, *expr, target)
                || matches!(
                    role,
                    numenomics_model::PotentialRole::FlatPrior { target: v }
                        | numenomics_model::PotentialRole::Prior { target: v, .. }
                        if *v == target
                )
                || matches!(
                    role,
                    numenomics_model::PotentialRole::Observed {
                        is_missing,
                        value,
                    } if is_missing.is_some_and(|miss| expr_uses_var(d, miss, target))
                        || value.is_some_and(|val| expr_uses_var(d, val, target))
                )
        }
    }
}

fn dim_name(d: &Density<Constrained>, did: DimId) -> String {
    d.dims
        .iter()
        .find(|dim| dim.id == did)
        .map_or_else(|| format!("dim_{}", did.0), |dim| dim.name.clone())
}

fn var_name(d: &Density<Constrained>, vid: VarId) -> String {
    d.state_vars
        .iter()
        .chain(&d.data_vars)
        .chain(&d.deterministic_vars)
        .find(|v| v.id == vid)
        .map_or_else(|| format!("var_{}", vid.0), |v| v.name.clone())
}

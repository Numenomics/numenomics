//! Untrusted Pass 2 (sufficient stats) + Pass 4 (`LogQuad`/`BlockDiag`) discovery
//! and certificate-emitting elimination.

use numenomics_cert::{
    CertError, CertWitness, KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC,
    LogQuadBlockDiagWitness, ObsIndexSpec, RULE_LOGQUAD_BLOCK_DIAG, RewriteCertificate,
    THEOREM_LOGQUAD_BLOCK_DIAG, classify_obs_scale, emit_block_diag_precision_cert,
    verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, Dtype, Evidence,
    ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelKind, LinOp, Literal,
    Rewrite, RuleId, SourceSpan, Support, VarId,
};

/// Discovered and certified block-diagonal Gaussian elimination record.
#[derive(Debug, Clone)]
pub struct BlockDiagElimination {
    /// Original user-facing variable name (e.g. `"alpha"` or `"theta.theta"`).
    pub eliminated_name: String,
    /// Eliminated variable ID.
    pub eliminated_var: VarId,
    /// Plate dimension name (e.g. `"School"`).
    pub plate_dim_name: String,
    /// Plate dimension ID.
    pub plate_dim: DimId,
    /// Observation plate dimension name (`"Obs"` or `"School"`).
    pub obs_dim_name: String,
    /// Observation indexing mode (`DirectPlate` vs. `IndexedMap`).
    pub obs_index: ObsIndexSpec,
    /// Index map variable name (when `obs_index` is `IndexedMap`).
    pub index_map_name: Option<String>,
    /// Observed response variable name (e.g. `"y"`).
    pub obs_var_name: String,
    /// Prior mean expression.
    pub prior_mean: ExprId,
    /// Prior sd expression.
    pub prior_sd: ExprId,
    /// Observation sd expression (`sigma`, `se[i]`, or `se[g[i]]`).
    pub obs_sd: ExprId,
    /// `true` when this elimination collapsed a non-centered `z ~ normal(0, 1)` block
    /// (`NumenomicsPPL.logQuad_nonCentered_blockDiag_sound`); `false` for centered `alpha ~ normal(mu, tau)`.
    pub is_non_centered: bool,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Attempts Pass 4 block-diagonal `LogQuad` elimination on `pre`.
///
/// Emits a [`RewriteCertificate`] and immediately replays it through the trusted
/// [`verify_certificate`] checker before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_block_diag_logquad(
    pre: &Density<Constrained>,
) -> Result<Option<BlockDiagElimination>, CertError> {
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];

        // Find matching Gaussian prior `alpha[g] ~ normal(mu, tau)`
        let Some((prior_factor, prior_mean, prior_sd)) = find_prior_normal(pre, var.id, plate_dim)
        else {
            continue;
        };

        // Find matching Gaussian observation `observe y[...] ~ normal(alpha[...], sigma)`
        let Some((obs_factor, obs_var, obs_sd, obs_index)) =
            find_obs_normal(pre, var.id, plate_dim)
        else {
            continue;
        };

        // Ensure no other factor, modifier, scale, support bound, or hyperparameter references `var.id`
        // (explicit GDSEM/DFLVM latent-to-scale & heteroscedastic coupling guard).
        if expr_uses_var(pre, prior_mean, var.id)
            || expr_uses_var(pre, prior_sd, var.id)
            || expr_uses_var(pre, obs_sd, var.id)
            || support_bounds_use_var(pre, var.id)
            || var_feeds_non_location_or_scale(pre, var.id)
            || pre.factors.iter().any(|f| {
                f.id != prior_factor.id && f.id != obs_factor.id && factor_uses_var(pre, f, var.id)
            })
        {
            continue;
        }

        // Prior mean and sd must be shared scalar parameters/constants bindable by Pass 4;
        // group-varying / nested hierarchical priors (e.g. `v[h[j]]`) fall through to Pass 5.
        if !is_scalar_prior_param(pre, prior_mean) || !is_scalar_prior_param(pre, prior_sd) {
            continue;
        }

        // Check algebraic positivity of prior_sd and obs_sd before proposing elimination
        if !is_positive_expr(pre, prior_sd) || !is_positive_expr(pre, obs_sd) {
            continue;
        }

        // The scale must be a scalar, `se[i]`, or `se[g[i]]` through the same index map as the mean
        if classify_obs_scale(pre, obs_sd, plate_dim, &obs_index).is_none() {
            continue;
        }

        // Construct post-rewrite `Density<Constrained>`
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != var.id);
        post.factors
            .retain(|f| f.id != prior_factor.id && f.id != obs_factor.id);

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let mut scope = Vec::new();
        collect_expr_vars(pre, prior_mean, &mut scope);
        collect_expr_vars(pre, prior_sd, &mut scope);
        collect_expr_vars(pre, obs_sd, &mut scope);
        scope.sort_unstable();
        scope.dedup();

        // Record the exact marginal log-normalizer placeholder expression node
        let span = prior_factor.span.merge(obs_factor.span);
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: numenomics_model::KernelId::new("logquad.block_diag_marginal"),
                args: vec![prior_mean, prior_sd, obs_sd],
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

        let obs_var_expr = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs_var),
                dims: Vec::new(),
            },
            span,
        );
        let index_map_expr = match obs_index {
            ObsIndexSpec::DirectPlate => None,
            ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(index_map_var),
                    dims: Vec::new(),
                },
                span,
            )),
        };

        let mut prec_args = vec![prior_sd, obs_sd];
        if let Some(idx_e) = index_map_expr {
            prec_args.push(idx_e);
        }
        let reconstruct_precision = post.exprs.push(
            ExprKind::Call {
                kernel: numenomics_model::KernelId::new(KERNEL_LOGQUAD_COND_PREC),
                args: prec_args,
            },
            span,
        );

        let mut lin_args = vec![obs_var_expr, prior_mean, prior_sd, obs_sd];
        if let Some(idx_e) = index_map_expr {
            lin_args.push(idx_e);
        }
        let reconstruct_linear = post.exprs.push(
            ExprKind::Call {
                kernel: numenomics_model::KernelId::new(KERNEL_LOGQUAD_COND_LINEAR),
                args: lin_args,
            },
            span,
        );

        let witness = LogQuadBlockDiagWitness {
            eliminated_var: var.id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            obs_factor_id: obs_factor.id,
            obs_index: obs_index.clone(),
            prior_mean,
            prior_sd,
            obs_var,
            obs_sd,
            marginal_factor_id: next_factor_id,
            precision_tono_cert: emit_block_diag_precision_cert(),
            reconstruct_precision,
            reconstruct_linear,
        };

        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadBlockDiag(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

        let plate_dim_name = pre
            .dims
            .iter()
            .find(|d| d.id == plate_dim)
            .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());
        let (obs_dim_name, index_map_name) = match obs_index {
            ObsIndexSpec::DirectPlate => (plate_dim_name.clone(), None),
            ObsIndexSpec::IndexedMap {
                obs_dim,
                index_map_var,
            } => {
                let od = pre
                    .dims
                    .iter()
                    .find(|d| d.id == obs_dim)
                    .map_or_else(|| format!("dim_{}", obs_dim.0), |d| d.name.clone());
                let im = pre
                    .data_vars
                    .iter()
                    .find(|v| v.id == index_map_var)
                    .map(|v| v.name.clone());
                (od, im)
            }
        };
        let obs_var_name = pre
            .data_vars
            .iter()
            .find(|v| v.id == obs_var)
            .map_or_else(|| format!("var_{}", obs_var.0), |v| v.name.clone());

        let cond_prec = LinOp::BlockDiag {
            dim: plate_dim,
            block: Box::new(LinOp::Diag {
                dim: plate_dim,
                diag: reconstruct_precision,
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
            rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{plate_dim_name}], solver=BlockDiag, cert=Proved@{short_hash}",
                var.name
            ),
            spans: vec![prior_factor.span, obs_factor.span],
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
            evidence: Evidence::Proved {
                theorem: THEOREM_LOGQUAD_BLOCK_DIAG.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(BlockDiagElimination {
            eliminated_name: var.name.clone(),
            eliminated_var: var.id,
            plate_dim_name,
            plate_dim,
            obs_dim_name,
            obs_index,
            index_map_name,
            obs_var_name,
            prior_mean,
            prior_sd,
            obs_sd,
            is_non_centered: false,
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
            && matches_plate_gather(d, *value, var, plate_dim)
        {
            return Some((factor, args[0], args[1]));
        }
    }
    None
}

fn find_obs_normal(
    d: &Density<Constrained>,
    var: VarId,
    plate_dim: DimId,
) -> Option<(&Factor, VarId, ExprId, ObsIndexSpec)> {
    for factor in &d.factors {
        if factor.plates.len() != 1 || factor.modifier.is_some() {
            continue;
        }
        let obs_plate = factor.plates[0];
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
        let Some(obs_var) = extract_plate_gather_var(d, *value, obs_plate) else {
            continue;
        };
        if !d
            .data_vars
            .iter()
            .any(|v| v.id == obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            continue;
        }
        if obs_plate == plate_dim && matches_plate_gather(d, args[0], var, plate_dim) {
            return Some((factor, obs_var, args[1], ObsIndexSpec::DirectPlate));
        }
        if let Some(index_map_var) = extract_indexed_gather(d, args[0], var, plate_dim, obs_plate) {
            return Some((
                factor,
                obs_var,
                args[1],
                ObsIndexSpec::IndexedMap {
                    obs_dim: obs_plate,
                    index_map_var,
                },
            ));
        }
    }
    None
}

fn matches_plate_gather(d: &Density<Constrained>, expr: ExprId, var: VarId, dim: DimId) -> bool {
    extract_plate_gather_var(d, expr, dim) == Some(var)
}

fn extract_plate_gather_var(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if gdim != dim {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = d.exprs.get(source)?.kind
    else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::PlateIndex(p),
        ..
    } = d.exprs.get(index)?.kind
    else {
        return None;
    };
    (p == dim).then_some(vid)
}

fn extract_indexed_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    plate_dim: DimId,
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
    if dim != plate_dim {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = d.exprs.get(source)?.kind
    else {
        return None;
    };
    if vid != var {
        return None;
    }
    let index_map_var = extract_plate_gather_var(d, index, obs_dim)?;
    d.data_vars
        .iter()
        .any(|v| {
            v.id == index_map_var && v.ty.dtype == Dtype::Index(plate_dim) && v.ty.dims == [obs_dim]
        })
        .then_some(index_map_var)
}

pub(crate) fn support_bounds_use_var(d: &Density<Constrained>, target: VarId) -> bool {
    d.state_vars
        .iter()
        .chain(&d.deterministic_vars)
        .filter(|v| v.id != target)
        .any(|v| {
            v.ty.support
                .bound_exprs()
                .into_iter()
                .any(|e| expr_uses_var(d, e, target))
        })
}

pub(crate) fn is_positive_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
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
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| match v.ty.support {
                Support::Lower(lo) | Support::Interval(lo, _) => {
                    matches!(
                        d.exprs.get(lo).map(|n| &n.kind),
                        Some(ExprKind::Atom {
                            atom: Atom::Const(Literal::Real(c)),
                            ..
                        }) if *c >= 0.0 && c.is_finite()
                    ) || matches!(
                        d.exprs.get(lo).map(|n| &n.kind),
                        Some(ExprKind::Atom {
                            atom: Atom::Const(Literal::Int(c)),
                            ..
                        }) if *c >= 0
                    )
                }
                _ => false,
            }),
        ExprKind::Gather { source, .. } => is_positive_expr(d, *source),
        _ => false,
    }
}

fn is_const_scalar_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(_) | Literal::Int(_)),
            ..
        }) => true,
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => is_const_scalar_expr(d, args[0]),
        _ => false,
    }
}

pub(crate) fn is_scalar_prior_param(d: &Density<Constrained>, expr: ExprId) -> bool {
    if is_const_scalar_expr(d, expr) {
        return true;
    }
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| v.ty.dims.is_empty())
    )
}

/// Reports Pass 4 skip decisions for surviving 1D Gaussian latent variables that
/// could not be eliminated, explicitly flagging GDSEM/heteroscedastic latent-to-scale
/// coupling and distribution modifiers.
pub(crate) fn skipped_logquad_decisions(d: &Density<Constrained>) -> Vec<Decision> {
    let mut decisions = Vec::new();
    for var in &d.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];
        let Some((prior_factor, prior_mean, prior_sd)) = find_prior_normal(d, var.id, plate_dim)
        else {
            if has_modified_prior_normal(d, var.id, plate_dim) {
                decisions.push(Decision {
                    pass: 4,
                    rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
                    status: DecisionStatus::Skipped,
                    reason: format!(
                        "{}: skipped: prior factor carries a distribution modifier",
                        var.name
                    ),
                    spans: vec![var.span],
                    predicted_cost: None,
                });
            }
            continue;
        };

        let feeds_scale =
            expr_uses_var(d, prior_sd, var.id) || var_feeds_non_location_or_scale(d, var.id);
        if feeds_scale {
            decisions.push(Decision {
                pass: 4,
                rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
                status: DecisionStatus::Skipped,
                reason: format!(
                    "{}: skipped: latent variable feeds into non-location/scale expression (GDSEM/heteroscedastic coupling)",
                    var.name
                ),
                spans: vec![prior_factor.span],
                predicted_cost: None,
            });
            continue;
        }

        if let Some((obs_factor, _, obs_sd, obs_index)) = find_obs_normal(d, var.id, plate_dim) {
            let reason = if expr_uses_var(d, obs_sd, var.id) {
                format!(
                    "{}: skipped: latent variable feeds into non-location/scale expression (GDSEM/heteroscedastic coupling)",
                    var.name
                )
            } else if expr_uses_var(d, prior_mean, var.id)
                || d.factors.iter().any(|f| {
                    f.id != prior_factor.id
                        && f.id != obs_factor.id
                        && factor_uses_var(d, f, var.id)
                })
            {
                format!(
                    "{}: skipped: latent variable referenced outside conjugate Normal pair",
                    var.name
                )
            } else if !is_scalar_prior_param(d, prior_mean) || !is_scalar_prior_param(d, prior_sd) {
                format!(
                    "{}: skipped: prior mean/sd is not a shared scalar parameter",
                    var.name
                )
            } else if !is_positive_expr(d, prior_sd) || !is_positive_expr(d, obs_sd) {
                format!(
                    "{}: skipped: could not prove strict positivity of scale parameter",
                    var.name
                )
            } else if classify_obs_scale(d, obs_sd, plate_dim, &obs_index).is_none() {
                format!(
                    "{}: skipped: observation scale is not a scalar, `se[i]`, or `se[g[i]]` through the index map of the mean",
                    var.name
                )
            } else {
                continue;
            };
            decisions.push(Decision {
                pass: 4,
                rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
                status: DecisionStatus::Skipped,
                reason,
                spans: vec![prior_factor.span, obs_factor.span],
                predicted_cost: None,
            });
        }
    }
    decisions
}

fn has_modified_prior_normal(d: &Density<Constrained>, var: VarId, plate_dim: DimId) -> bool {
    d.factors.iter().any(|factor| {
        factor.plates == [plate_dim]
            && factor.modifier.is_some()
            && matches!(
                &factor.kind,
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    role: FactorRole::Latent,
                } if args.len() == 2 && matches_plate_gather(d, *value, var, plate_dim)
            )
    })
}

/// Returns `true` if `target` feeds (directly or through deterministic bindings)
/// into any factor's scale/variance/rate/shape/dispersion parameter, a `DistModifier`,
/// or a `LogQuad` precision operator.
fn var_feeds_non_location_or_scale(d: &Density<Constrained>, target: VarId) -> bool {
    d.factors.iter().any(|factor| {
        if factor.modifier.as_ref().is_some_and(|modifier| {
            modifier
                .exprs()
                .into_iter()
                .any(|e| expr_uses_var(d, e, target))
        }) {
            return true;
        }
        match &factor.kind {
            FactorKind::Dist { family, args, .. } => non_location_args(*family, args)
                .iter()
                .any(|&e| expr_uses_var(d, e, target)),
            FactorKind::LogQuad { precision, .. } => {
                let mut linop_exprs = Vec::new();
                precision.collect_exprs(&mut linop_exprs);
                linop_exprs.iter().any(|&e| expr_uses_var(d, e, target))
            }
            FactorKind::Table { .. } | FactorKind::Potential { .. } => false,
        }
    })
}

fn non_location_args(family: DistFamily, args: &[ExprId]) -> &[ExprId] {
    match family {
        DistFamily::Normal
        | DistFamily::Cauchy
        | DistFamily::LogNormal
        | DistFamily::BernoulliLogit
        | DistFamily::PoissonLog => args.get(1..).unwrap_or(&[]),
        DistFamily::BinomialLogit | DistFamily::StudentT => args.get(2..).unwrap_or(&[]),
        _ => args,
    }
}

pub(crate) fn factor_uses_var(d: &Density<Constrained>, factor: &Factor, target: VarId) -> bool {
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
                        | numenomics_model::PotentialRole::Prior { target: v }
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

pub(crate) fn expr_uses_var(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    let mut vars = Vec::new();
    collect_expr_vars(d, expr, &mut vars);
    vars.contains(&target)
}

pub(crate) fn collect_expr_vars(d: &Density<Constrained>, expr: ExprId, out: &mut Vec<VarId>) {
    let mut visited = Vec::new();
    collect_expr_vars_inner(d, expr, out, &mut visited);
}

fn collect_expr_vars_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    out: &mut Vec<VarId>,
    visited: &mut Vec<VarId>,
) {
    let Some(node) = d.exprs.get(expr) else {
        return;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            out.push(*vid);
            if visited.contains(vid) {
                return;
            }
            visited.push(*vid);
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                collect_expr_vars_inner(d, init, out, visited);
            }
        }
        ExprKind::Atom { .. } => {}
        ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
            for &a in args {
                collect_expr_vars_inner(d, a, out, visited);
            }
        }
        ExprKind::Reduce { arg, .. } => collect_expr_vars_inner(d, *arg, out, visited),
        ExprKind::Gather { source, index, .. } => {
            collect_expr_vars_inner(d, *source, out, visited);
            collect_expr_vars_inner(d, *index, out, visited);
        }
        ExprKind::Contract { inputs, .. } => {
            for &(e, _) in inputs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            for e in exprs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::Scan { init, body, .. } => {
            collect_expr_vars_inner(d, *init, out, visited);
            collect_expr_vars_inner(d, *body, out, visited);
        }
    }
}

/// Helper for Pass 6 bijector derivation on surviving constrained state variables.
#[must_use]
pub fn derive_bijectors(d: &Density<Constrained>) -> Vec<numenomics_model::BijectorTerm> {
    let mut out = Vec::new();
    for var in &d.state_vars {
        let kind = match var.ty.support {
            Support::Real | Support::Finite(_) | Support::UnitVector(_) => continue,
            Support::Lower(lower) => numenomics_model::BijectorKind::LowerExp { lower },
            Support::Upper(upper) => numenomics_model::BijectorKind::UpperNegExp { upper },
            Support::Interval(lower, upper) => {
                numenomics_model::BijectorKind::IntervalLogit { lower, upper }
            }
            Support::Ordered(dim) => numenomics_model::BijectorKind::OrderedExp { dim },
            Support::Simplex(dim) => numenomics_model::BijectorKind::Simplex { dim },
            Support::ZeroSum(dim) => numenomics_model::BijectorKind::ZeroSum { dim },
            Support::CholCorr(dim) => numenomics_model::BijectorKind::CholCorr { dim },
            Support::Spd(dim) => numenomics_model::BijectorKind::SpdChol { dim },
        };
        out.push(numenomics_model::BijectorTerm {
            var: var.id,
            bijector: kind,
            span: var.span,
        });
    }
    out
}

/// Returns the span of an expression node or synthetic span.
#[must_use]
pub fn expr_span(d: &Density<Constrained>, expr: ExprId) -> SourceSpan {
    d.exprs.get(expr).map_or(SourceSpan::SYNTHETIC, |n| n.span)
}

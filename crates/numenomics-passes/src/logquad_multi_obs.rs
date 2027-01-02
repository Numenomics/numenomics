//! Untrusted Pass 4 multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)` discovery
//! and certificate-emitting elimination (`NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound`).

use crate::logquad::{
    collect_expr_vars, expr_uses_var, factor_uses_var, is_positive_expr, support_bounds_use_var,
};
use numenomics_cert::{
    CertError, CertWitness, KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR,
    KERNEL_LOGQUAD_MULTI_OBS_COND_PREC, KERNEL_LOGQUAD_MULTI_OBS_MARGINAL,
    LogQuadMultiObsBlockDiagWitness, MultiObsFactorWitness, ObsIndexSpec,
    RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG, RewriteCertificate, THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
    verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, DistModifier, Dtype,
    Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId,
    KernelKind, LinOp, Literal, MapOp, Rewrite, RuleId, SourceSpan, Support, VarId,
};

/// One certified affine-Gaussian observation factor inside [`MultiObsBlockDiagElimination`].
#[derive(Debug, Clone)]
pub struct MultiObsFactor {
    /// Factor ID of the observed Normal likelihood in `pre`.
    pub factor_id: FactorId,
    /// Direct plate vs. hierarchical `IndexMap` indexing into `eliminated_var`.
    pub obs_index: ObsIndexSpec,
    /// Observation plate dimension name.
    pub obs_dim_name: String,
    /// Index map variable name (when `obs_index` is `IndexedMap`).
    pub index_map_name: Option<String>,
    /// Observed response data variable ID.
    pub obs_var: VarId,
    /// Observed response data variable name.
    pub obs_var_name: String,
    /// Optional affine offset expression `c_{m,i}` (`None` = `0.0`).
    pub offset: Option<ExprId>,
    /// Optional affine slope magnitude expression `s_{m,i}` (`None` = `1.0`).
    pub slope: Option<ExprId>,
    /// When `true`, effective slope is `-s_{m,i}`.
    pub negate_slope: bool,
    /// Observation standard deviation expression `sigma_{m,i}`.
    pub obs_sd: ExprId,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    pub missing_mask: Option<ExprId>,
}

/// Discovered and certified Pass 4 multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)`
/// block-diagonal elimination record.
#[derive(Debug, Clone)]
pub struct MultiObsBlockDiagElimination {
    /// Original user-facing variable name (e.g. `"x_true"`).
    pub eliminated_name: String,
    /// Eliminated variable ID.
    pub eliminated_var: VarId,
    /// Plate dimension name (e.g. `"N"`).
    pub plate_dim_name: String,
    /// Plate dimension ID.
    pub plate_dim: DimId,
    /// Prior factor ID in `pre`.
    pub prior_factor_id: FactorId,
    /// Prior mean expression `mu_g`.
    pub prior_mean: ExprId,
    /// Prior standard deviation expression `tau_g`.
    pub prior_sd: ExprId,
    /// Optional `Stage::Data` missingness indicator expression on the latent prior factor.
    pub prior_missing_mask: Option<ExprId>,
    /// Certified affine-Gaussian observation factors (`M >= 1`).
    pub obs_factors: Vec<MultiObsFactor>,
    /// Replacement marginal factor ID in `post`.
    pub marginal_factor_id: FactorId,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

struct MatchedObsCandidate<'a> {
    factor: &'a Factor,
    obs_index: ObsIndexSpec,
    obs_var: VarId,
    offsets: Vec<(bool, ExprId)>,
    slope: Option<ExprId>,
    negate_slope: bool,
    obs_sd: ExprId,
    missing_mask: Option<ExprId>,
}

/// Attempts Pass 4 1D multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)` elimination.
///
/// Emits a [`RewriteCertificate`] under [`THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG`] and immediately
/// replays it through [`verify_certificate`] before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_multi_obs_block_diag_logquad(
    pre: &Density<Constrained>,
) -> Result<Option<MultiObsBlockDiagElimination>, CertError> {
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];

        let Some((prior_factor, prior_mean, prior_sd, prior_missing_mask)) =
            find_prior_normal(pre, var.id, plate_dim)
        else {
            continue;
        };

        if expr_uses_var(pre, prior_mean, var.id)
            || expr_uses_var(pre, prior_sd, var.id)
            || prior_missing_mask.is_some_and(|m| expr_uses_var(pre, m, var.id))
            || !is_positive_expr(pre, prior_sd)
            || support_bounds_use_var(pre, var.id)
            || pre
                .deterministic_vars
                .iter()
                .any(|dv| dv.init.is_some_and(|e| expr_uses_var(pre, e, var.id)))
            || !expr_plate_indices_subset(pre, prior_mean, plate_dim)
            || !expr_plate_indices_subset(pre, prior_sd, plate_dim)
        {
            continue;
        }

        // Collect EVERY factor referencing `var.id` (besides the prior); every single one must
        // match a certified affine-Gaussian observation with optional `Stage::Data` `| mi(mask)`.
        let mut matched_obs = Vec::new();
        let mut all_valid = true;
        for factor in &pre.factors {
            if factor.id == prior_factor.id {
                continue;
            }
            if !factor_uses_var(pre, factor, var.id) {
                continue;
            }
            if let Some(cand) = match_obs_candidate(pre, factor, var.id, plate_dim) {
                matched_obs.push(cand);
            } else {
                all_valid = false;
                break;
            }
        }
        if !all_valid || matched_obs.is_empty() {
            continue;
        }

        // When the prior carries a `| mi(mask)` guard, require at least one unmasked unit-slope
        // `DirectPlate` observation factor guaranteeing strictly positive posterior precision `W_g > 0`.
        if prior_missing_mask.is_some()
            && !matched_obs.iter().any(|c| {
                c.obs_index == ObsIndexSpec::DirectPlate
                    && c.missing_mask.is_none()
                    && c.slope.is_none()
            })
        {
            continue;
        }

        // Single unmasked unit-slope observations (`y ~ normal(alpha, sd)` or `alpha + offset`)
        // are owned by `eliminate_block_diag_logquad` (or intentionally fall through to Pass 5
        // for nested hierarchical priors and foreign-indexed scales). This pass handles:
        //   - M >= 2 observation factors (e.g. measurement-error models),
        //   - a `Stage::Data` `| mi(mask)` modifier on the prior or any observation factor, or
        //   - any observation factor with a non-unit affine slope (`s * alpha[idx]`).
        let needs_multi_obs_or_masked = matched_obs.len() >= 2
            || prior_missing_mask.is_some()
            || matched_obs
                .iter()
                .any(|c| c.missing_mask.is_some() || c.slope.is_some());
        if !needs_multi_obs_or_masked {
            continue;
        }

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != var.id);
        let eliminated_fids: Vec<FactorId> = std::iter::once(prior_factor.id)
            .chain(matched_obs.iter().map(|c| c.factor.id))
            .collect();
        post.factors.retain(|f| !eliminated_fids.contains(&f.id));

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let mut span = prior_factor.span;
        let mut spans = vec![prior_factor.span];
        for cand in &matched_obs {
            span = span.merge(cand.factor.span);
            spans.push(cand.factor.span);
        }

        let mut scope = Vec::new();
        collect_expr_vars(pre, prior_mean, &mut scope);
        collect_expr_vars(pre, prior_sd, &mut scope);
        if let Some(pmask) = prior_missing_mask {
            collect_expr_vars(pre, pmask, &mut scope);
        }

        let mut witness_obs = Vec::with_capacity(matched_obs.len());
        let mut wrapper_obs = Vec::with_capacity(matched_obs.len());
        let mut marg_args = vec![prior_mean, prior_sd];
        let mut prec_args = vec![prior_sd];
        let mut lin_args = vec![prior_mean, prior_sd];

        let plate_dim_name = pre
            .dims
            .iter()
            .find(|d| d.id == plate_dim)
            .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());

        for cand in &matched_obs {
            let offset = build_offset_expr(&mut post, &cand.offsets, span);
            if let Some(off) = offset {
                collect_expr_vars(&post, off, &mut scope);
            }
            if let Some(s) = cand.slope {
                collect_expr_vars(pre, s, &mut scope);
            }
            collect_expr_vars(pre, cand.obs_sd, &mut scope);
            if let Some(mask) = cand.missing_mask {
                collect_expr_vars(pre, mask, &mut scope);
            }

            let obs_var_ref = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(cand.obs_var),
                    dims: Vec::new(),
                },
                span,
            );
            let offset_arg = offset.unwrap_or_else(|| {
                post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(0.0)),
                        dims: Vec::new(),
                    },
                    span,
                )
            });
            let slope_arg = cand.slope.unwrap_or_else(|| {
                post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(1.0)),
                        dims: Vec::new(),
                    },
                    span,
                )
            });
            let negate_arg = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Bool(cand.negate_slope)),
                    dims: Vec::new(),
                },
                span,
            );
            let mask_arg = cand.missing_mask.unwrap_or_else(|| {
                post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Bool(false)),
                        dims: Vec::new(),
                    },
                    span,
                )
            });
            let idx_ref = match cand.obs_index {
                ObsIndexSpec::DirectPlate => None,
                ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(index_map_var),
                        dims: Vec::new(),
                    },
                    span,
                )),
            };

            // Marginal & linear args: [obs_var_ref, offset, slope, negate, obs_sd, mask, idx?]
            for target_args in [&mut marg_args, &mut lin_args] {
                target_args.push(obs_var_ref);
                target_args.push(offset_arg);
                target_args.push(slope_arg);
                target_args.push(negate_arg);
                target_args.push(cand.obs_sd);
                target_args.push(mask_arg);
                if let Some(ir) = idx_ref {
                    target_args.push(ir);
                }
            }
            // Precision args: [slope, obs_sd, mask, idx?]
            prec_args.push(slope_arg);
            prec_args.push(cand.obs_sd);
            prec_args.push(mask_arg);
            if let Some(ir) = idx_ref {
                prec_args.push(ir);
            }

            let (obs_dim_name, index_map_name) = match cand.obs_index {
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
                .find(|v| v.id == cand.obs_var)
                .map_or_else(|| format!("var_{}", cand.obs_var.0), |v| v.name.clone());

            witness_obs.push(MultiObsFactorWitness {
                factor_id: cand.factor.id,
                obs_index: cand.obs_index.clone(),
                obs_var: cand.obs_var,
                offset,
                slope: cand.slope,
                negate_slope: cand.negate_slope,
                obs_sd: cand.obs_sd,
                missing_mask: cand.missing_mask,
            });
            wrapper_obs.push(MultiObsFactor {
                factor_id: cand.factor.id,
                obs_index: cand.obs_index.clone(),
                obs_dim_name,
                index_map_name,
                obs_var: cand.obs_var,
                obs_var_name,
                offset,
                slope: cand.slope,
                negate_slope: cand.negate_slope,
                obs_sd: cand.obs_sd,
                missing_mask: cand.missing_mask,
            });
        }

        if let Some(pmask) = prior_missing_mask {
            marg_args.push(pmask);
            prec_args.push(pmask);
            lin_args.push(pmask);
        }

        scope.sort_unstable();
        scope.dedup();

        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_MULTI_OBS_MARGINAL),
                args: marg_args,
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

        let reconstruct_precision = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_MULTI_OBS_COND_PREC),
                args: prec_args,
            },
            span,
        );
        let reconstruct_linear = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR),
                args: lin_args,
            },
            span,
        );

        let witness = LogQuadMultiObsBlockDiagWitness {
            eliminated_var: var.id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            prior_mean,
            prior_sd,
            prior_missing_mask,
            obs_factors: witness_obs,
            marginal_factor_id: next_factor_id,
            reconstruct_precision,
            reconstruct_linear,
        };

        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
            THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadMultiObsBlockDiag(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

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
        let n_obs = wrapper_obs.len();
        let n_masked = wrapper_obs
            .iter()
            .filter(|o| o.missing_mask.is_some())
            .count();
        let mask_note = if n_masked > 0 {
            format!(", masked={n_masked}")
        } else {
            String::new()
        };
        let decision = Decision {
            pass: 4,
            rule: RuleId::new(RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{plate_dim_name}], obs_factors={n_obs}{mask_note}, solver=BlockDiag, cert=Proved@{short_hash}",
                var.name
            ),
            spans,
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG),
            evidence: Evidence::Proved {
                theorem: THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(MultiObsBlockDiagElimination {
            eliminated_name: var.name.clone(),
            eliminated_var: var.id,
            plate_dim_name,
            plate_dim,
            prior_factor_id: prior_factor.id,
            prior_mean,
            prior_sd,
            prior_missing_mask,
            obs_factors: wrapper_obs,
            marginal_factor_id: next_factor_id,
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
) -> Option<(&Factor, ExprId, ExprId, Option<ExprId>)> {
    for factor in &d.factors {
        if factor.plates != [plate_dim] {
            continue;
        }
        let prior_missing_mask = match &factor.modifier {
            None => None,
            Some(DistModifier::Mi { is_missing }) => {
                if expr_uses_var(d, *is_missing, var)
                    || !is_strictly_data_mask(d, *is_missing, plate_dim)
                {
                    continue;
                }
                Some(*is_missing)
            }
            Some(_) => continue,
        };
        if let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
            && args.len() == 2
            && extract_plate_gather_var(d, *value, plate_dim) == Some(var)
        {
            return Some((factor, args[0], args[1], prior_missing_mask));
        }
    }
    None
}

fn match_obs_candidate<'a>(
    d: &'a Density<Constrained>,
    factor: &'a Factor,
    var: VarId,
    plate_dim: DimId,
) -> Option<MatchedObsCandidate<'a>> {
    if factor.plates.len() != 1 {
        return None;
    }
    let obs_plate = factor.plates[0];

    let missing_mask = match &factor.modifier {
        None => None,
        Some(DistModifier::Mi { is_missing }) => {
            if expr_uses_var(d, *is_missing, var)
                || !is_strictly_data_mask(d, *is_missing, obs_plate)
            {
                return None;
            }
            Some(*is_missing)
        }
        Some(_) => return None,
    };

    let FactorKind::Dist {
        family: DistFamily::Normal,
        value,
        args,
        role: FactorRole::Observed,
    } = &factor.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }

    let obs_var = extract_plate_gather_var(d, *value, obs_plate)?;
    if !d
        .data_vars
        .iter()
        .any(|v| v.id == obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
    {
        return None;
    }

    let obs_sd = args[1];
    if expr_uses_var(d, obs_sd, var)
        || !is_positive_expr(d, obs_sd)
        || !expr_plate_indices_subset(d, obs_sd, obs_plate)
    {
        return None;
    }

    let (offsets, obs_index, slope, negate_slope) =
        extract_affine_mean(d, args[0], var, plate_dim, obs_plate)?;

    if offsets
        .iter()
        .any(|&(_, e)| expr_uses_var(d, e, var) || !expr_plate_indices_subset(d, e, obs_plate))
    {
        return None;
    }
    if let Some(s) = slope
        && (expr_uses_var(d, s, var) || !expr_plate_indices_subset(d, s, obs_plate))
    {
        return None;
    }

    Some(MatchedObsCandidate {
        factor,
        obs_index,
        obs_var,
        offsets,
        slope,
        negate_slope,
        obs_sd,
        missing_mask,
    })
}

#[allow(clippy::type_complexity)]
fn extract_affine_mean(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    plate_dim: DimId,
    obs_plate: DimId,
) -> Option<(Vec<(bool, ExprId)>, ObsIndexSpec, Option<ExprId>, bool)> {
    fn decompose(
        d: &Density<Constrained>,
        expr: ExprId,
        var: VarId,
        neg: bool,
        offsets: &mut Vec<(bool, ExprId)>,
        var_terms: &mut Vec<(bool, ExprId)>,
    ) {
        if !expr_uses_var(d, expr, var) {
            offsets.push((neg, expr));
            return;
        }
        let Some(node) = d.exprs.get(expr) else {
            var_terms.push((neg, expr));
            return;
        };
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                decompose(d, args[0], var, neg, offsets, var_terms);
                decompose(d, args[1], var, neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                decompose(d, args[0], var, neg, offsets, var_terms);
                decompose(d, args[1], var, !neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => {
                decompose(d, args[0], var, !neg, offsets, var_terms);
            }
            _ => var_terms.push((neg, expr)),
        }
    }

    let mut offsets = Vec::new();
    let mut var_terms = Vec::new();
    decompose(d, expr, var, false, &mut offsets, &mut var_terms);
    if var_terms.len() != 1 {
        return None;
    }
    let (var_neg, var_expr) = var_terms[0];

    if let Some(obs_index) = match_indexed_var(d, var_expr, var, plate_dim, obs_plate) {
        return Some((offsets, obs_index, None, var_neg));
    }

    let ExprKind::Map {
        op: MapOp::Mul,
        args,
    } = &d.exprs.get(var_expr)?.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    if let Some(obs_index) = match_indexed_var(d, args[0], var, plate_dim, obs_plate) {
        return Some((offsets, obs_index, Some(args[1]), var_neg));
    }
    if let Some(obs_index) = match_indexed_var(d, args[1], var, plate_dim, obs_plate) {
        return Some((offsets, obs_index, Some(args[0]), var_neg));
    }
    None
}

pub(crate) fn expr_has_any_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        bound: &mut Vec<DimId>,
        visited: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => !bound.contains(p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let has = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                    .is_some_and(|init| walk(d, init, bound, visited));
                visited.pop();
                has
            }
            ExprKind::Atom { .. } => false,
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
                args.iter().any(|&a| walk(d, a, bound, visited))
            }
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, bound, visited) || walk(d, *index, bound, visited)
            }
            ExprKind::Reduce { dims, arg, .. } => {
                let prev = bound.len();
                bound.extend_from_slice(dims);
                let has = walk(d, *arg, bound, visited);
                bound.truncate(prev);
                has
            }
            ExprKind::Contract { inputs, .. } => {
                inputs.iter().any(|&(e, _)| walk(d, e, bound, visited))
            }
            ExprKind::LinOp(op) => {
                let mut es = Vec::new();
                op.collect_exprs(&mut es);
                es.into_iter().any(|e| walk(d, e, bound, visited))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                if walk(d, *init, bound, visited) {
                    return true;
                }
                bound.push(*seq_dim);
                let has = walk(d, *body, bound, visited);
                bound.pop();
                has
            }
        }
    }
    let mut bound = Vec::new();
    let mut visited = Vec::new();
    walk(d, expr, &mut bound, &mut visited)
}

fn match_indexed_var(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    plate_dim: DimId,
    obs_plate: DimId,
) -> Option<ObsIndexSpec> {
    if obs_plate == plate_dim && extract_plate_gather_var(d, expr, plate_dim) == Some(var) {
        return Some(ObsIndexSpec::DirectPlate);
    }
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
    let index_map_var = extract_plate_gather_var(d, index, obs_plate)?;
    d.data_vars
        .iter()
        .any(|v| {
            v.id == index_map_var
                && v.ty.dtype == Dtype::Index(plate_dim)
                && v.ty.dims == [obs_plate]
        })
        .then_some(ObsIndexSpec::IndexedMap {
            obs_dim: obs_plate,
            index_map_var,
        })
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

pub(crate) fn build_offset_expr(
    post: &mut Density<Constrained>,
    offsets: &[(bool, ExprId)],
    span: SourceSpan,
) -> Option<ExprId> {
    match offsets {
        [] => None,
        [(false, single)] => Some(*single),
        [(neg0, e0), rest @ ..] => {
            let mut acc = if *neg0 {
                post.exprs.push(
                    ExprKind::Map {
                        op: MapOp::Neg,
                        args: vec![*e0],
                    },
                    span,
                )
            } else {
                *e0
            };
            for &(neg, e) in rest {
                acc = post.exprs.push(
                    ExprKind::Map {
                        op: if neg { MapOp::Sub } else { MapOp::Add },
                        args: vec![acc, e],
                    },
                    span,
                );
            }
            Some(acc)
        }
    }
}

pub(crate) fn expr_plate_indices_subset(
    d: &Density<Constrained>,
    expr: ExprId,
    allowed_plate: DimId,
) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        allowed_plate: DimId,
        bound: &mut Vec<DimId>,
        visited_vars: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => *p == allowed_plate || bound.contains(p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited_vars.contains(vid) {
                    return true;
                }
                visited_vars.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                    .is_none_or(|init| walk(d, init, allowed_plate, bound, visited_vars));
                visited_vars.pop();
                ok
            }
            ExprKind::Atom { .. } => true,
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| walk(d, a, allowed_plate, bound, visited_vars)),
            ExprKind::Call { kernel, args } => {
                args.iter()
                    .all(|&a| walk(d, a, allowed_plate, bound, visited_vars))
                    && numenomics_model::parse_user_ode_kernel(&kernel.0)
                        .and_then(|(_, ode_id)| d.user_ode(ode_id))
                        .is_none_or(|ode| walk(d, ode.rhs, allowed_plate, bound, visited_vars))
                    && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                        .and_then(|alg_id| d.user_algebra(alg_id))
                        .is_none_or(|alg| walk(d, alg.residual, allowed_plate, bound, visited_vars))
            }
            ExprKind::Reduce { dims, arg, .. } => {
                let prev = bound.len();
                bound.extend_from_slice(dims);
                let ok = walk(d, *arg, allowed_plate, bound, visited_vars);
                bound.truncate(prev);
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, allowed_plate, bound, visited_vars)
                    && walk(d, *index, allowed_plate, bound, visited_vars)
            }
            ExprKind::Contract { inputs, .. } => inputs
                .iter()
                .all(|&(e, _)| walk(d, e, allowed_plate, bound, visited_vars)),
            ExprKind::LinOp(linop) => {
                let mut es = Vec::new();
                linop.collect_exprs(&mut es);
                es.into_iter()
                    .all(|e| walk(d, e, allowed_plate, bound, visited_vars))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                let init_ok = walk(d, *init, allowed_plate, bound, visited_vars);
                bound.push(*seq_dim);
                let body_ok = walk(d, *body, allowed_plate, bound, visited_vars);
                bound.pop();
                init_ok && body_ok
            }
        }
    }
    let mut bound = Vec::new();
    let mut visited = Vec::new();
    walk(d, expr, allowed_plate, &mut bound, &mut visited)
}

pub(crate) fn is_strictly_data_mask(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
) -> bool {
    fn is_data_only(
        d: &Density<Constrained>,
        expr: ExprId,
        obs_plate: DimId,
        visited_vars: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => *p == obs_plate,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if d.data_vars.iter().any(|v| v.id == *vid) {
                    return true;
                }
                if visited_vars.contains(vid) {
                    return false;
                }
                visited_vars.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                    .is_some_and(|init| is_data_only(d, init, obs_plate, visited_vars));
                visited_vars.pop();
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                *source < expr
                    && *index < expr
                    && is_data_only(d, *source, obs_plate, visited_vars)
                    && is_data_only(d, *index, obs_plate, visited_vars)
            }
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| a < expr && is_data_only(d, a, obs_plate, visited_vars)),
            _ => false,
        }
    }

    fn is_bool_or_int_dtype(d: &Density<Constrained>, expr: ExprId) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(_) | Literal::Int(_)),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => d
                .data_vars
                .iter()
                .chain(&d.deterministic_vars)
                .find(|v| v.id == *vid)
                .is_some_and(|v| matches!(v.ty.dtype, Dtype::Bool | Dtype::Int)),
            ExprKind::Gather { source, .. } => *source < expr && is_bool_or_int_dtype(d, *source),
            ExprKind::Map {
                op: MapOp::Select,
                args,
            } if args.len() == 3 => {
                args[1] < expr
                    && args[2] < expr
                    && is_bool_or_int_dtype(d, args[1])
                    && is_bool_or_int_dtype(d, args[2])
            }
            ExprKind::Map { op, .. } => matches!(
                op,
                MapOp::Not
                    | MapOp::And
                    | MapOp::Or
                    | MapOp::Eq
                    | MapOp::Ne
                    | MapOp::Lt
                    | MapOp::Le
                    | MapOp::Gt
                    | MapOp::Ge
            ),
            _ => false,
        }
    }

    let mut visited = Vec::new();
    is_data_only(d, expr, obs_plate, &mut visited) && is_bool_or_int_dtype(d, expr)
}

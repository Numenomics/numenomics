//! Untrusted Pass 4 2D non-centered `BlockDiag(M)` Gaussian elimination discovery and
//! certificate emission (`z: real[M, G] ~ normal(0, 1)` with uncorrelated `r_k = sd_k * z[k]`
//! or Cholesky-correlated `r = transpose((diag(sd) @ L) @ z)`, arbitrary `z`-free fixed-effects
//! offset, per-observation `Stage::Data` covariates, and optional `Stage::Data` `| mi(mask)`).

use crate::logquad::{
    collect_expr_vars, expr_uses_var, factor_uses_var, is_positive_expr, support_bounds_use_var,
};
use crate::logquad_multi_obs::{
    build_offset_expr, expr_has_any_plate_index, expr_plate_indices_subset, is_strictly_data_mask,
};
use numenomics_cert::{
    CertError, CertWitness, KERNEL_LOGQUAD_NC_2D_COND_LINEAR, KERNEL_LOGQUAD_NC_2D_COND_PREC,
    KERNEL_LOGQUAD_NC_2D_MARGINAL, LogQuadNonCentered2dBlockDiagWitness, NonCentered2dCoupling,
    NonCentered2dTermWitness, ObsIndexSpec, RULE_LOGQUAD_NC_2D_BLOCK_DIAG, RewriteCertificate,
    THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, DistModifier, Dtype,
    Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId,
    KernelKind, LinOp, Literal, MapOp, Rewrite, RuleId, Stage, Support, VarId,
};
use std::collections::BTreeSet;

/// One certified additive random-effect term inside [`BlockDiagNc2dElimination`].
#[derive(Debug, Clone)]
pub struct NonCentered2dTerm {
    /// Constant 0-based feature index along `feature_dim`.
    pub row_idx: usize,
    /// For [`NonCentered2dCoupling::Uncorrelated`]: optional plate-free scalar scale expression.
    pub sd_expr: Option<ExprId>,
    /// Optional per-observation `Stage::Data` covariate variable ID (`Real[obs_dim]`).
    pub covariate_var: Option<VarId>,
    /// Optional per-observation `Stage::Data` covariate variable name.
    pub covariate_name: Option<String>,
    /// When `true`, the term is subtracted (`- r_k[idx] * Z_k[i]`).
    pub negate: bool,
}

/// Discovered and certified Pass 4 2D non-centered `BlockDiag(M)` elimination record.
#[derive(Debug, Clone)]
pub struct BlockDiagNc2dElimination {
    /// Original user-facing standardized 2D variable name (e.g. `"z_1"`).
    pub eliminated_name: String,
    /// Eliminated 2D `Real[feature_dim, group_dim]` variable ID.
    pub eliminated_var: VarId,
    /// Feature (random-effect count) dimension name (e.g. `"M_1"`).
    pub feature_dim_name: String,
    /// Feature dimension ID.
    pub feature_dim: DimId,
    /// Group plate dimension name (e.g. `"N_1"`).
    pub group_dim_name: String,
    /// Group plate dimension ID.
    pub group_dim: DimId,
    /// Observation plate dimension name (e.g. `"N"`).
    pub obs_dim_name: String,
    /// Direct plate vs. hierarchical `IndexMap` indexing into `group_dim`.
    pub obs_index: ObsIndexSpec,
    /// Index map variable name (when `obs_index` is `IndexedMap`).
    pub index_map_name: Option<String>,
    /// Observed response variable ID (`Y: Real[obs_dim]`).
    pub obs_var: VarId,
    /// Observed response variable name.
    pub obs_var_name: String,
    /// Optional fixed-effects base offset expression `c_i(theta)` (`None` = `0.0`).
    pub base_offset: Option<ExprId>,
    /// Observation standard deviation expression (`sigma`, `se[i]`, etc.).
    pub obs_sd: ExprId,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    pub missing_mask: Option<ExprId>,
    /// Uncorrelated vs. Cholesky-correlated coupling across `feature_dim`.
    pub coupling: NonCentered2dCoupling,
    /// Certified additive random-effect terms (`>= 1`).
    pub terms: Vec<NonCentered2dTerm>,
    /// Dead deterministic variables depending on `eliminated_var` pruned from `post`.
    pub pruned_det_vars: Vec<VarId>,
    /// Replacement marginal factor ID in `post`.
    pub marginal_factor_id: FactorId,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Attempts Pass 4 2D non-centered `BlockDiag(M)` Gaussian elimination on `pre`.
///
/// Matches `z: real[M, G] ~ normal(0, 1)` (uncorrelated `r_k = sd_k * z[k]` or correlated
/// `r = transpose((diag(sd) @ L) @ z)`, `r_k = transpose(r)[k]`) entering a single Gaussian
/// observation plate `observe Y[i] ~ normal(base_offset[i] + sum_t ± r_t[J[i]] * Z_t[i], sd[i])`
/// with optional `Stage::Data` `| mi(mask)`.
///
/// Emits a [`RewriteCertificate`] under [`THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG`] and immediately
/// replays it through [`verify_certificate`].
///
/// # Errors
/// Returns [`CertError`] if the emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_non_centered_2d_block_diag(
    pre: &Density<Constrained>,
) -> Result<Option<BlockDiagNc2dElimination>, CertError> {
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 2
        {
            continue;
        }
        let feature_dim = var.ty.dims[0];
        let group_dim = var.ty.dims[1];
        if feature_dim == group_dim {
            continue;
        }

        let Some(prior_factor) = find_std_normal_2d_prior(pre, var.id, feature_dim, group_dim)
        else {
            continue;
        };

        // Collect all deterministic vars transitively depending on `var.id`.
        let pruned_det_vars: Vec<VarId> = pre
            .deterministic_vars
            .iter()
            .filter(|dv| dv.init.is_some_and(|e| expr_uses_var(pre, e, var.id)))
            .map(|dv| dv.id)
            .collect();

        if support_bounds_use_var(pre, var.id)
            || pruned_det_vars
                .iter()
                .any(|&det_id| support_bounds_use_var(pre, det_id))
        {
            continue;
        }

        // Find the unique non-prior factor referencing `var.id` or any pruned det var.
        let mut touching_factors = Vec::new();
        for f in &pre.factors {
            if f.id == prior_factor.id {
                continue;
            }
            if factor_uses_var(pre, f, var.id)
                || pruned_det_vars
                    .iter()
                    .any(|&det_id| factor_uses_var(pre, f, det_id))
            {
                touching_factors.push(f);
            }
        }
        if touching_factors.len() != 1 {
            continue;
        }
        let obs_factor = touching_factors[0];
        if obs_factor.plates.len() != 1 {
            continue;
        }
        let obs_plate = obs_factor.plates[0];

        let missing_mask = match &obs_factor.modifier {
            None => None,
            Some(DistModifier::Mi { is_missing }) => {
                if expr_uses_var(pre, *is_missing, var.id)
                    || pruned_det_vars
                        .iter()
                        .any(|&det_id| expr_uses_var(pre, *is_missing, det_id))
                    || !is_strictly_data_mask(pre, *is_missing, obs_plate)
                {
                    continue;
                }
                Some(*is_missing)
            }
            Some(_) => continue,
        };

        let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } = &obs_factor.kind
        else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }

        let Some(obs_var) = extract_plate_gather_var(pre, *value, obs_plate) else {
            continue;
        };
        if !pre
            .data_vars
            .iter()
            .any(|v| v.id == obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            continue;
        }

        let obs_sd = args[1];
        if expr_uses_var(pre, obs_sd, var.id)
            || pruned_det_vars
                .iter()
                .any(|&det_id| expr_uses_var(pre, obs_sd, det_id))
            || !is_positive_expr(pre, obs_sd)
            || !expr_plate_indices_subset(pre, obs_sd, obs_plate)
        {
            continue;
        }

        let Some(parsed) = parse_nc_2d_obs_mean(
            pre,
            args[0],
            var.id,
            feature_dim,
            group_dim,
            obs_plate,
            &pruned_det_vars,
        ) else {
            continue;
        };

        if parsed.offsets.iter().any(|&(_, e)| {
            expr_uses_var(pre, e, var.id)
                || pruned_det_vars
                    .iter()
                    .any(|&det_id| expr_uses_var(pre, e, det_id))
                || !expr_plate_indices_subset(pre, e, obs_plate)
        }) {
            continue;
        }

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != var.id);
        post.deterministic_vars
            .retain(|v| !pruned_det_vars.contains(&v.id));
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

        let span = prior_factor.span.merge(obs_factor.span);
        let base_offset = build_offset_expr(&mut post, &parsed.offsets, span);

        let mut scope = Vec::new();
        collect_expr_vars(pre, obs_sd, &mut scope);
        if let Some(off) = base_offset {
            collect_expr_vars(&post, off, &mut scope);
        }
        if let Some(mask) = missing_mask {
            collect_expr_vars(pre, mask, &mut scope);
        }
        match parsed.coupling {
            NonCentered2dCoupling::Uncorrelated => {
                for t in &parsed.terms {
                    if let Some(sd_e) = t.sd_expr {
                        collect_expr_vars(pre, sd_e, &mut scope);
                    }
                }
            }
            NonCentered2dCoupling::Correlated { sd_var, chol_var } => {
                if let Some(v) = sd_var {
                    scope.push(v);
                }
                if let Some(v) = chol_var {
                    scope.push(v);
                }
            }
        }
        scope.sort_unstable();
        scope.dedup();

        let obs_var_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs_var),
                dims: Vec::new(),
            },
            span,
        );
        let base_offset_arg = base_offset.unwrap_or_else(|| {
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                span,
            )
        });
        let mask_arg = missing_mask.unwrap_or_else(|| {
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Bool(false)),
                    dims: Vec::new(),
                },
                span,
            )
        });
        let const_one = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            span,
        );
        let idx_ref = match parsed.obs_index {
            ObsIndexSpec::DirectPlate => None,
            ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(index_map_var),
                    dims: Vec::new(),
                },
                span,
            )),
        };

        let mut coupling_refs = Vec::new();
        if let NonCentered2dCoupling::Correlated { sd_var, chol_var } = parsed.coupling {
            if let Some(sd_id) = sd_var {
                coupling_refs.push(post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(sd_id),
                        dims: Vec::new(),
                    },
                    span,
                ));
            }
            if let Some(chol_id) = chol_var {
                coupling_refs.push(post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(chol_id),
                        dims: Vec::new(),
                    },
                    span,
                ));
            }
        }

        let mut marg_args = vec![obs_var_ref, base_offset_arg, obs_sd, mask_arg];
        let mut prec_args = vec![obs_sd, mask_arg];
        let mut lin_args = vec![obs_var_ref, base_offset_arg, obs_sd, mask_arg];
        marg_args.extend(&coupling_refs);
        prec_args.extend(&coupling_refs);
        lin_args.extend(&coupling_refs);

        let mut witness_terms = Vec::with_capacity(parsed.terms.len());
        let mut wrapper_terms = Vec::with_capacity(parsed.terms.len());
        for t in &parsed.terms {
            let Ok(row_i64) = i64::try_from(t.row_idx) else {
                return Ok(None);
            };
            let row_const = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Int(row_i64)),
                    dims: Vec::new(),
                },
                span,
            );
            let sd_arg = t.sd_expr.unwrap_or(const_one);
            let cov_arg = match t.covariate_var {
                Some(cv) => post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(cv),
                        dims: Vec::new(),
                    },
                    span,
                ),
                None => const_one,
            };
            let neg_arg = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Bool(t.negate)),
                    dims: Vec::new(),
                },
                span,
            );
            for target_args in [&mut marg_args, &mut lin_args] {
                target_args.push(row_const);
                target_args.push(sd_arg);
                target_args.push(cov_arg);
                target_args.push(neg_arg);
            }
            prec_args.push(row_const);
            prec_args.push(sd_arg);
            prec_args.push(cov_arg);

            witness_terms.push(NonCentered2dTermWitness {
                row_idx: t.row_idx,
                sd_expr: t.sd_expr,
                covariate_var: t.covariate_var,
                negate: t.negate,
            });
            wrapper_terms.push(NonCentered2dTerm {
                row_idx: t.row_idx,
                sd_expr: t.sd_expr,
                covariate_var: t.covariate_var,
                covariate_name: t.covariate_var.map(|cv| var_name(pre, cv)),
                negate: t.negate,
            });
        }
        if let Some(ir) = idx_ref {
            marg_args.push(ir);
            prec_args.push(ir);
            lin_args.push(ir);
        }

        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_NC_2D_MARGINAL),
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
                kernel: KernelId::new(KERNEL_LOGQUAD_NC_2D_COND_PREC),
                args: prec_args,
            },
            span,
        );
        let reconstruct_linear = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_NC_2D_COND_LINEAR),
                args: lin_args,
            },
            span,
        );

        let witness = LogQuadNonCentered2dBlockDiagWitness {
            eliminated_var: var.id,
            feature_dim,
            group_dim,
            prior_factor_id: prior_factor.id,
            obs_factor_id: obs_factor.id,
            obs_index: parsed.obs_index.clone(),
            obs_var,
            base_offset,
            obs_sd,
            missing_mask,
            coupling: parsed.coupling.clone(),
            terms: witness_terms,
            pruned_det_vars: pruned_det_vars.clone(),
            marginal_factor_id: next_factor_id,
            reconstruct_precision,
            reconstruct_linear,
        };

        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_NC_2D_BLOCK_DIAG,
            THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadNonCentered2dBlockDiag(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

        let feature_dim_name = dim_name(pre, feature_dim);
        let group_dim_name = dim_name(pre, group_dim);
        let (obs_dim_name, index_map_name) = match parsed.obs_index {
            ObsIndexSpec::DirectPlate => (group_dim_name.clone(), None),
            ObsIndexSpec::IndexedMap {
                obs_dim,
                index_map_var,
            } => (dim_name(pre, obs_dim), Some(var_name(pre, index_map_var))),
        };
        let obs_var_name = var_name(pre, obs_var);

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
        let mode_label = match parsed.coupling {
            NonCentered2dCoupling::Uncorrelated => "uncorrelated",
            NonCentered2dCoupling::Correlated { .. } => "correlated",
        };
        let decision = Decision {
            pass: 4,
            rule: RuleId::new(RULE_LOGQUAD_NC_2D_BLOCK_DIAG),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{feature_dim_name}, {group_dim_name}]: 2D non-centered BlockDiag ({mode_label}, terms={}), cert=Proved@{short_hash}",
                var.name,
                wrapper_terms.len()
            ),
            spans: vec![prior_factor.span, obs_factor.span],
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_LOGQUAD_NC_2D_BLOCK_DIAG),
            evidence: Evidence::Proved {
                theorem: THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(BlockDiagNc2dElimination {
            eliminated_name: var.name.clone(),
            eliminated_var: var.id,
            feature_dim_name,
            feature_dim,
            group_dim_name,
            group_dim,
            obs_dim_name,
            obs_index: parsed.obs_index,
            index_map_name,
            obs_var,
            obs_var_name,
            base_offset,
            obs_sd,
            missing_mask,
            coupling: parsed.coupling,
            terms: wrapper_terms,
            pruned_det_vars,
            marginal_factor_id: next_factor_id,
            certificate: cert,
            rewrite,
        }));
    }

    Ok(None)
}

struct ParsedNc2dMean {
    offsets: Vec<(bool, ExprId)>,
    obs_index: ObsIndexSpec,
    coupling: NonCentered2dCoupling,
    terms: Vec<ParsedNc2dTerm>,
}

struct ParsedNc2dTerm {
    row_idx: usize,
    sd_expr: Option<ExprId>,
    covariate_var: Option<VarId>,
    negate: bool,
}

fn find_std_normal_2d_prior(
    d: &Density<Constrained>,
    var: VarId,
    feature_dim: DimId,
    group_dim: DimId,
) -> Option<&Factor> {
    d.factors.iter().find(|factor| {
        let plates_ok = factor.plates.as_slice() == [feature_dim, group_dim]
            || factor.plates.as_slice() == [group_dim, feature_dim];
        if !plates_ok || factor.modifier.is_some() {
            return false;
        }
        let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
        else {
            return false;
        };
        if args.len() != 2 || !is_exact_zero(d, args[0]) || !is_exact_one(d, args[1]) {
            return false;
        }
        let Some(ExprKind::Gather {
            source: inner,
            dim: d2,
            axis: 0,
            index: idx2,
        }) = d.exprs.get(*value).map(|n| &n.kind)
        else {
            return false;
        };
        *d2 == group_dim
            && matches!(
                d.exprs.get(*idx2).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(p),
                    ..
                }) if *p == group_dim
            )
            && extract_plate_gather_var(d, *inner, feature_dim) == Some(var)
    })
}

#[allow(clippy::too_many_lines)]
fn parse_nc_2d_obs_mean(
    d: &Density<Constrained>,
    mean_expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    group_dim: DimId,
    obs_plate: DimId,
    pruned_det_vars: &[VarId],
) -> Option<ParsedNc2dMean> {
    fn decompose(
        d: &Density<Constrained>,
        expr: ExprId,
        target: VarId,
        neg: bool,
        offsets: &mut Vec<(bool, ExprId)>,
        var_terms: &mut Vec<(bool, ExprId)>,
    ) {
        if !expr_uses_var(d, expr, target) {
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
                decompose(d, args[0], target, neg, offsets, var_terms);
                decompose(d, args[1], target, neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                decompose(d, args[0], target, neg, offsets, var_terms);
                decompose(d, args[1], target, !neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => {
                decompose(d, args[0], target, !neg, offsets, var_terms);
            }
            _ => var_terms.push((neg, expr)),
        }
    }

    let mut offsets = Vec::new();
    let mut var_terms = Vec::new();
    decompose(d, mean_expr, z_var, false, &mut offsets, &mut var_terms);
    if var_terms.is_empty() {
        return None;
    }

    let mut shared_obs_index: Option<ObsIndexSpec> = None;
    let mut shared_coupling: Option<NonCentered2dCoupling> = None;
    let mut seen_uncorr_rows = BTreeSet::new();
    let mut terms = Vec::with_capacity(var_terms.len());

    for (neg, term_expr) in var_terms {
        let (cov_var, effect_expr) = split_optional_data_covariate(d, term_expr, obs_plate);
        let (coupling, row_idx, sd_expr, obs_index) = parse_effect_expr(
            d,
            effect_expr,
            z_var,
            feature_dim,
            group_dim,
            obs_plate,
            pruned_det_vars,
        )?;
        match &shared_obs_index {
            None => shared_obs_index = Some(obs_index),
            Some(oi) if *oi != obs_index => return None,
            Some(_) => {}
        }
        match &shared_coupling {
            None => shared_coupling = Some(coupling.clone()),
            Some(c) if *c != coupling => return None,
            Some(_) => {}
        }
        if matches!(coupling, NonCentered2dCoupling::Uncorrelated)
            && !seen_uncorr_rows.insert(row_idx)
        {
            return None;
        }
        terms.push(ParsedNc2dTerm {
            row_idx,
            sd_expr,
            covariate_var: cov_var,
            negate: neg,
        });
    }

    Some(ParsedNc2dMean {
        offsets,
        obs_index: shared_obs_index?,
        coupling: shared_coupling?,
        terms,
    })
}

fn split_optional_data_covariate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
) -> (Option<VarId>, ExprId) {
    if let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && args.len() == 2
    {
        if let Some(cov) = extract_stage_data_covariate(d, args[0], obs_plate) {
            return (Some(cov), args[1]);
        }
        if let Some(cov) = extract_stage_data_covariate(d, args[1], obs_plate) {
            return (Some(cov), args[0]);
        }
    }
    (None, expr)
}

fn extract_stage_data_covariate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
) -> Option<VarId> {
    let vid = extract_plate_gather_var(d, expr, obs_plate)?;
    d.data_vars
        .iter()
        .any(|v| {
            v.id == vid
                && v.ty.dtype == Dtype::Real
                && v.ty.dims == [obs_plate]
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
        })
        .then_some(vid)
}

fn parse_effect_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    group_dim: DimId,
    obs_plate: DimId,
    pruned_det_vars: &[VarId],
) -> Option<(NonCentered2dCoupling, usize, Option<ExprId>, ObsIndexSpec)> {
    // 1. Try correlated coupling first (`r_k[idx]` or `r_1[idx, k]`).
    if let Some((sd_var, chol_var, row_idx, obs_index)) = parse_correlated_effect(
        d,
        expr,
        z_var,
        feature_dim,
        group_dim,
        obs_plate,
        pruned_det_vars,
    ) {
        return Some((
            NonCentered2dCoupling::Correlated { sd_var, chol_var },
            row_idx,
            None,
            obs_index,
        ));
    }

    // 2. Try uncorrelated coupling (`r_k[idx]` where `r_k = sd * z[k]`, or direct `sd * z[k, idx]`).
    if let Some((row_idx, sd_expr, obs_index)) = parse_uncorrelated_effect(
        d,
        expr,
        z_var,
        feature_dim,
        group_dim,
        obs_plate,
        pruned_det_vars,
    ) {
        return Some((
            NonCentered2dCoupling::Uncorrelated,
            row_idx,
            sd_expr,
            obs_index,
        ));
    }
    None
}

fn parse_group_index(
    d: &Density<Constrained>,
    idx_expr: ExprId,
    group_dim: DimId,
    obs_plate: DimId,
) -> Option<ObsIndexSpec> {
    if obs_plate == group_dim
        && matches!(
            d.exprs.get(idx_expr).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == group_dim
        )
    {
        return Some(ObsIndexSpec::DirectPlate);
    }
    let index_map_var = extract_plate_gather_var(d, idx_expr, obs_plate)?;
    d.data_vars
        .iter()
        .any(|v| {
            v.id == index_map_var
                && v.ty.dtype == Dtype::Index(group_dim)
                && v.ty.dims == [obs_plate]
        })
        .then_some(ObsIndexSpec::IndexedMap {
            obs_dim: obs_plate,
            index_map_var,
        })
}

fn unwrap_pruned_det(d: &Density<Constrained>, mut expr: ExprId, pruned: &[VarId]) -> ExprId {
    let mut visited = Vec::new();
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
    {
        if visited.contains(vid) || !pruned.contains(vid) {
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

fn unwrap_any_det(d: &Density<Constrained>, mut expr: ExprId) -> ExprId {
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

fn const_usize(d: &Density<Constrained>, expr: ExprId) -> Option<usize> {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        }) if dims.is_empty() => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn extract_var_ref(d: &Density<Constrained>, expr: ExprId) -> Option<VarId> {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => Some(*vid),
        _ => None,
    }
}

fn is_transpose_of(d: &Density<Constrained>, expr: ExprId) -> Option<ExprId> {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Contract { inputs, output })
            if inputs.len() == 1
                && inputs[0].1.as_slice() == [0, 1]
                && output.as_slice() == [1, 0] =>
        {
            Some(inputs[0].0)
        }
        _ => None,
    }
}

fn parse_l0_matrix(
    d: &Density<Constrained>,
    expr: ExprId,
    feature_dim: DimId,
    z_var: VarId,
) -> Option<(Option<VarId>, Option<VarId>)> {
    let expr = unwrap_any_det(d, expr);
    let extract_diag = |e: ExprId| -> Option<VarId> {
        let e = unwrap_any_det(d, e);
        match d.exprs.get(e).map(|n| &n.kind) {
            Some(ExprKind::LinOp(LinOp::Diag { dim, diag })) if *dim == feature_dim => {
                extract_var_ref(d, *diag)
            }
            _ => None,
        }
    };
    let valid_sd = |vid: VarId| {
        vid != z_var
            && d.state_vars
                .iter()
                .chain(&d.data_vars)
                .any(|v| v.id == vid && v.ty.dtype == Dtype::Real && v.ty.dims == [feature_dim])
    };
    let valid_chol = |vid: VarId| {
        vid != z_var
            && d.state_vars.iter().chain(&d.data_vars).any(|v| {
                v.id == vid && v.ty.dtype == Dtype::Real && v.ty.dims == [feature_dim, feature_dim]
            })
    };

    match d.exprs.get(expr)?.kind.clone() {
        ExprKind::Contract { inputs, output }
            if inputs.len() == 2
                && output.as_slice() == [0, 2]
                && inputs[0].1.as_slice() == [0, 1]
                && inputs[1].1.as_slice() == [1, 2] =>
        {
            let sd = extract_diag(inputs[0].0)?;
            let chol = extract_var_ref(d, unwrap_any_det(d, inputs[1].0))?;
            (valid_sd(sd) && valid_chol(chol)).then_some((Some(sd), Some(chol)))
        }
        ExprKind::Map {
            op: MapOp::Mul,
            args,
        } if args.len() == 2 => {
            let sd = extract_var_ref(d, unwrap_any_det(d, args[0]))?;
            let chol = extract_var_ref(d, unwrap_any_det(d, args[1]))?;
            (valid_sd(sd) && valid_chol(chol)).then_some((Some(sd), Some(chol)))
        }
        ExprKind::LinOp(LinOp::Diag { dim, diag }) if dim == feature_dim => {
            let sd = extract_var_ref(d, diag)?;
            valid_sd(sd).then_some((Some(sd), None))
        }
        ExprKind::Atom {
            atom: Atom::Ref(chol),
            ..
        } if valid_chol(chol) => Some((None, Some(chol))),
        _ => None,
    }
}

fn parse_l0_times_z(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    pruned: &[VarId],
) -> Option<(Option<VarId>, Option<VarId>)> {
    let expr = unwrap_pruned_det(d, expr, pruned);
    let ExprKind::Contract { inputs, output } = d.exprs.get(expr)?.kind.clone() else {
        return None;
    };
    if inputs.len() != 2
        || output.as_slice() != [0, 2]
        || inputs[0].1.as_slice() != [0, 1]
        || inputs[1].1.as_slice() != [1, 2]
    {
        return None;
    }
    if extract_var_ref(d, inputs[1].0) != Some(z_var) {
        return None;
    }
    parse_l0_matrix(d, inputs[0].0, feature_dim, z_var)
}

fn parse_transposed_l0_times_z(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    pruned: &[VarId],
) -> Option<(Option<VarId>, Option<VarId>)> {
    let expr = unwrap_pruned_det(d, expr, pruned);
    let inner = is_transpose_of(d, expr)?;
    parse_l0_times_z(d, inner, z_var, feature_dim, pruned)
}

fn parse_correlated_row_vec(
    d: &Density<Constrained>,
    vec_expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    pruned: &[VarId],
) -> Option<(Option<VarId>, Option<VarId>, usize)> {
    let expr = unwrap_pruned_det(d, vec_expr, pruned);
    let ExprKind::Gather {
        source,
        dim,
        axis,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if dim != feature_dim {
        return None;
    }
    let row_idx = const_usize(d, index)?;
    if axis == 0 {
        if let Some((sd, chol)) = parse_l0_times_z(d, source, z_var, feature_dim, pruned) {
            return Some((sd, chol, row_idx));
        }
        let src_unwrapped = unwrap_pruned_det(d, source, pruned);
        if let Some(t_inner) = is_transpose_of(d, src_unwrapped)
            && let Some((sd, chol)) =
                parse_transposed_l0_times_z(d, t_inner, z_var, feature_dim, pruned)
        {
            return Some((sd, chol, row_idx));
        }
    } else if axis == 1
        && let Some((sd, chol)) = parse_transposed_l0_times_z(d, source, z_var, feature_dim, pruned)
    {
        return Some((sd, chol, row_idx));
    }
    None
}

fn parse_correlated_effect(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    group_dim: DimId,
    obs_plate: DimId,
    pruned: &[VarId],
) -> Option<(Option<VarId>, Option<VarId>, usize, ObsIndexSpec)> {
    // Form A: `r_k[idx]` where `r_k` is a correlated row slice (e.g. `transpose(r_1)[k]`).
    if let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && *dim == group_dim
        && let Some(obs_index) = parse_group_index(d, *index, group_dim, obs_plate)
        && let Some((sd, chol, row_idx)) =
            parse_correlated_row_vec(d, *source, z_var, feature_dim, pruned)
    {
        return Some((sd, chol, row_idx, obs_index));
    }
    // Form B: `r_1[idx, k]` where `r_1 = transpose(L_0 @ z)`.
    if let Some(ExprKind::Gather {
        source: outer_src,
        dim: d_feat,
        axis: 0,
        index: feat_idx,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && *d_feat == feature_dim
        && let Some(row_idx) = const_usize(d, *feat_idx)
        && let Some(ExprKind::Gather {
            source: mat_src,
            dim: d_grp,
            axis: 0,
            index: grp_idx,
        }) = d.exprs.get(*outer_src).map(|n| &n.kind)
        && *d_grp == group_dim
        && let Some(obs_index) = parse_group_index(d, *grp_idx, group_dim, obs_plate)
        && let Some((sd, chol)) =
            parse_transposed_l0_times_z(d, *mat_src, z_var, feature_dim, pruned)
    {
        return Some((sd, chol, row_idx, obs_index));
    }
    None
}

fn parse_z_row_slice(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
) -> Option<usize> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if dim != feature_dim || extract_var_ref(d, source) != Some(z_var) {
        return None;
    }
    const_usize(d, index)
}

fn valid_uncorr_sd(d: &Density<Constrained>, sd: ExprId, z_var: VarId, pruned: &[VarId]) -> bool {
    !expr_has_any_plate_index(d, sd)
        && !expr_uses_var(d, sd, z_var)
        && !pruned.iter().any(|&det_id| expr_uses_var(d, sd, det_id))
}

fn parse_uncorrelated_effect(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    group_dim: DimId,
    obs_plate: DimId,
    pruned: &[VarId],
) -> Option<(usize, Option<ExprId>, ObsIndexSpec)> {
    let parse_direct_z_elem = |e: ExprId| -> Option<(usize, ObsIndexSpec)> {
        let ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } = d.exprs.get(e)?.kind
        else {
            return None;
        };
        if dim != group_dim {
            return None;
        }
        let obs_index = parse_group_index(d, index, group_dim, obs_plate)?;
        let row_idx = parse_z_row_slice(d, source, z_var, feature_dim)?;
        Some((row_idx, obs_index))
    };

    // Form A1: direct `z[row_idx, idx]`.
    if let Some((row_idx, obs_index)) = parse_direct_z_elem(expr) {
        return Some((row_idx, None, obs_index));
    }
    // Form A2: direct `sd * z[row_idx, idx]`.
    if let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && args.len() == 2
    {
        if let Some((row_idx, obs_index)) = parse_direct_z_elem(args[1])
            && valid_uncorr_sd(d, args[0], z_var, pruned)
        {
            return Some((row_idx, Some(args[0]), obs_index));
        }
        if let Some((row_idx, obs_index)) = parse_direct_z_elem(args[0])
            && valid_uncorr_sd(d, args[1], z_var, pruned)
        {
            return Some((row_idx, Some(args[1]), obs_index));
        }
    }

    // Form B: `det[idx]` where `det` is a pruned det var `sd * z[row_idx]` or `z[row_idx]`.
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if dim != group_dim {
        return None;
    }
    let obs_index = parse_group_index(d, index, group_dim, obs_plate)?;
    let vec_def = unwrap_pruned_det(d, source, pruned);
    if let Some(row_idx) = parse_z_row_slice(d, vec_def, z_var, feature_dim) {
        return Some((row_idx, None, obs_index));
    }
    let ExprKind::Map {
        op: MapOp::Mul,
        args,
    } = d.exprs.get(vec_def)?.kind.clone()
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    if let Some(row_idx) = parse_z_row_slice(d, args[1], z_var, feature_dim)
        && valid_uncorr_sd(d, args[0], z_var, pruned)
    {
        return Some((row_idx, Some(args[0]), obs_index));
    }
    if let Some(row_idx) = parse_z_row_slice(d, args[0], z_var, feature_dim)
        && valid_uncorr_sd(d, args[1], z_var, pruned)
    {
        return Some((row_idx, Some(args[1]), obs_index));
    }
    None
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
    matches!(
        d.exprs.get(index).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
    .then_some(vid)
}

fn is_exact_zero(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => *v == 0.0,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => *v == 0,
        _ => false,
    }
}

fn is_exact_one(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => (*v - 1.0).abs() == 0.0,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => *v == 1,
        _ => false,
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

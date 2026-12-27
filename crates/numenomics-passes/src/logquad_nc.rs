//! Untrusted Pass 4 non-centered Gaussian elimination (1D and multivariate multi-block
//! `BlockDiag(k)`) emitting certificates replayed against `NumenomicsPPL.LogQuadNonCentered`.

use crate::logquad::{
    BlockDiagElimination, collect_expr_vars, expr_uses_var, factor_uses_var, is_positive_expr,
    is_scalar_prior_param, support_bounds_use_var,
};
use numenomics_cert::{
    CertError, CertWitness, KERNEL_LOGQUAD_NC_COND_LINEAR, KERNEL_LOGQUAD_NC_COND_PREC,
    KERNEL_LOGQUAD_NC_MV_COND_LINEAR, KERNEL_LOGQUAD_NC_MV_COND_PREC,
    LogQuadNonCenteredBlockDiagMvWitness, LogQuadNonCenteredBlockDiagWitness,
    NonCenteredMvTermWitness, ObsIndexSpec, RULE_LOGQUAD_NC_BLOCK_DIAG,
    RULE_LOGQUAD_NC_BLOCK_DIAG_MV, RewriteCertificate, THEOREM_LOGQUAD_NC_BLOCK_DIAG,
    THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV, classify_obs_scale, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, Dtype, Evidence,
    ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId, KernelKind,
    LinOp, Literal, MapOp, Rewrite, RuleId, Support, VarId,
};

/// One eliminated standardized random-effect component inside [`BlockDiagNcMvElimination`].
#[derive(Debug, Clone)]
pub struct NonCenteredMvTerm {
    /// Original user-facing standardized variable name (e.g., `"alpha_raw"` or `"beta_raw"`).
    pub eliminated_name: String,
    /// Eliminated variable ID.
    pub eliminated_var: VarId,
    /// Optional scalar prior location expression `mu_r` (`None` = `0.0`).
    pub prior_mean: Option<ExprId>,
    /// Optional scalar prior scale expression `tau_r` (`None` = `1.0`).
    pub prior_sd: Option<ExprId>,
    /// Optional per-observation covariate data variable name (`None` = intercept `1.0`).
    pub covariate_name: Option<String>,
}

/// Discovered and certified multivariate `BlockDiag(k)` non-centered multi-block elimination.
#[derive(Debug, Clone)]
pub struct BlockDiagNcMvElimination {
    /// Coupled standardized group random-effect blocks (`K >= 2`), in additive term order.
    pub terms: Vec<NonCenteredMvTerm>,
    /// Shared group plate dimension name (e.g., `"J"`).
    pub group_dim_name: String,
    /// Shared group plate dimension ID.
    pub group_dim: DimId,
    /// Observation plate dimension name (e.g., `"N"`).
    pub obs_dim_name: String,
    /// Observation indexing mode (`DirectPlate` vs. `IndexedMap`).
    pub obs_index: ObsIndexSpec,
    /// Index map variable name (when `obs_index` is `IndexedMap`).
    pub index_map_name: Option<String>,
    /// Observed response variable name (e.g., `"log_radon"`).
    pub obs_var_name: String,
    /// Observation sd expression (`sigma_y`, `se[i]`, or `se[g[i]]`).
    pub obs_sd: ExprId,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Attempts Pass 4 1D non-centered `BlockDiag` Gaussian elimination on `pre`.
///
/// Matches:
/// ```text
/// plate g in Group {
///     z[g] ~ normal(0, 1)
/// }
/// // either direct affine mean `mu + tau * z[idx]` or via `alpha = mu + tau * z`:
/// plate i in Obs {
///     observe y[i] ~ normal(alpha[idx[i]], sigma)
/// }
/// ```
///
/// Emits a [`RewriteCertificate`] under [`THEOREM_LOGQUAD_NC_BLOCK_DIAG`] and immediately
/// replays it through [`verify_certificate`].
///
/// # Errors
/// Returns [`CertError`] if the emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_non_centered_block_diag_logquad(
    pre: &Density<Constrained>,
) -> Result<Option<BlockDiagElimination>, CertError> {
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];

        let Some(prior_factor) = find_std_normal_prior(pre, var.id, plate_dim) else {
            continue;
        };

        let Some(obs) = find_nc_obs_1d(pre, var.id, plate_dim) else {
            continue;
        };

        if !is_positive_expr(pre, obs.obs_sd)
            || classify_obs_scale(pre, obs.obs_sd, plate_dim, &obs.obs_index).is_none()
        {
            continue;
        }

        if obs
            .prior_mean
            .is_some_and(|e| expr_uses_var(pre, e, var.id))
            || obs.prior_sd.is_some_and(|e| expr_uses_var(pre, e, var.id))
            || expr_uses_var(pre, obs.obs_sd, var.id)
            || support_bounds_use_var(pre, var.id)
        {
            continue;
        }

        let eliminated = [var.id];
        let eliminated_factors = [prior_factor.id, obs.factor.id];
        let Some(pruned_det_vars) =
            collect_prunable_det_vars(pre, &eliminated, &eliminated_factors)
        else {
            continue;
        };

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != var.id);
        post.deterministic_vars
            .retain(|v| !pruned_det_vars.contains(&v.id));
        post.factors
            .retain(|f| f.id != prior_factor.id && f.id != obs.factor.id);

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let mut scope = Vec::new();
        collect_expr_vars(pre, obs.obs_sd, &mut scope);
        if let Some(mu) = obs.prior_mean {
            collect_expr_vars(pre, mu, &mut scope);
        }
        if let Some(tau) = obs.prior_sd {
            collect_expr_vars(pre, tau, &mut scope);
        }
        scope.sort_unstable();
        scope.dedup();

        let span = prior_factor.span.merge(obs.factor.span);
        let mut call_args = vec![obs.obs_sd];
        if let Some(mu) = obs.prior_mean {
            call_args.push(mu);
        }
        if let Some(tau) = obs.prior_sd {
            call_args.push(tau);
        }
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new("logquad.non_centered_block_diag_marginal"),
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

        let resolved_prior_mean = obs.prior_mean.unwrap_or_else(|| {
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                span,
            )
        });
        let resolved_prior_sd = obs.prior_sd.unwrap_or_else(|| {
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(1.0)),
                    dims: Vec::new(),
                },
                span,
            )
        });

        let obs_var_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs.obs_var),
                dims: Vec::new(),
            },
            span,
        );
        let index_map_ref = match obs.obs_index {
            ObsIndexSpec::DirectPlate => None,
            ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(index_map_var),
                    dims: Vec::new(),
                },
                span,
            )),
        };
        let mut prec_args = vec![resolved_prior_sd, obs.obs_sd];
        let mut lin_args = vec![
            obs_var_ref,
            resolved_prior_mean,
            resolved_prior_sd,
            obs.obs_sd,
        ];
        if let Some(idx_ref) = index_map_ref {
            prec_args.push(idx_ref);
            lin_args.push(idx_ref);
        }
        let reconstruct_precision = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_NC_COND_PREC),
                args: prec_args,
            },
            span,
        );
        let reconstruct_linear = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_NC_COND_LINEAR),
                args: lin_args,
            },
            span,
        );

        let witness = LogQuadNonCenteredBlockDiagWitness {
            eliminated_var: var.id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            obs_factor_id: obs.factor.id,
            obs_index: obs.obs_index.clone(),
            prior_mean: obs.prior_mean,
            prior_sd: obs.prior_sd,
            obs_var: obs.obs_var,
            obs_sd: obs.obs_sd,
            pruned_det_vars,
            marginal_factor_id: next_factor_id,
            reconstruct_precision,
            reconstruct_linear,
        };

        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_NC_BLOCK_DIAG,
            THEOREM_LOGQUAD_NC_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadNonCenteredBlockDiag(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

        let plate_dim_name = dim_name(pre, plate_dim);
        let (obs_dim_name, index_map_name) = match obs.obs_index {
            ObsIndexSpec::DirectPlate => (plate_dim_name.clone(), None),
            ObsIndexSpec::IndexedMap {
                obs_dim,
                index_map_var,
            } => (dim_name(pre, obs_dim), Some(var_name(pre, index_map_var))),
        };
        let obs_var_name = var_name(pre, obs.obs_var);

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
            rule: RuleId::new(RULE_LOGQUAD_NC_BLOCK_DIAG),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{plate_dim_name}], solver=NonCenteredBlockDiag, cert=Proved@{short_hash}",
                var.name
            ),
            spans: vec![prior_factor.span, obs.factor.span],
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_LOGQUAD_NC_BLOCK_DIAG),
            evidence: Evidence::Proved {
                theorem: THEOREM_LOGQUAD_NC_BLOCK_DIAG.to_owned(),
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
            obs_index: obs.obs_index,
            index_map_name,
            obs_var_name,
            prior_mean: resolved_prior_mean,
            prior_sd: resolved_prior_sd,
            obs_sd: obs.obs_sd,
            is_non_centered: true,
            certificate: cert,
            rewrite,
        }));
    }

    Ok(None)
}

/// Attempts Pass 4 multivariate `BlockDiag(k)` non-centered multi-block Gaussian elimination on `pre`.
///
/// Matches `K >= 2` distinct independent `z_r[g] ~ normal(0, 1)` latents over a shared `group_dim`
/// coupled inside a single observed Gaussian factor:
/// ```text
/// plate g in Group { z_0[g] ~ normal(0, 1); z_1[g] ~ normal(0, 1); ... }
/// alpha = mu_0 + tau_0 * z_0
/// beta  = mu_1 + tau_1 * z_1
/// plate i in Obs {
///     observe y[i] ~ normal(alpha[idx[i]] + x[i] * beta[idx[i]], sigma)
/// }
/// ```
///
/// Emits a [`RewriteCertificate`] under [`THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV`] and immediately
/// replays it through [`verify_certificate`].
///
/// # Errors
/// Returns [`CertError`] if the emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_non_centered_block_diag_mv(
    pre: &Density<Constrained>,
) -> Result<Option<BlockDiagNcMvElimination>, CertError> {
    for obs_factor in &pre.factors {
        if obs_factor.plates.len() != 1 || obs_factor.modifier.is_some() {
            continue;
        }
        let obs_plate = obs_factor.plates[0];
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
        let Some(obs_var) = extract_data_plate_gather(pre, *value, obs_plate) else {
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
        if !is_positive_expr(pre, obs_sd) {
            continue;
        }

        let mut summands = Vec::new();
        flatten_add_tree(pre, args[0], &mut summands);
        if summands.len() < 2 {
            continue;
        }

        let Some((group_dim, obs_index, parsed_terms)) =
            parse_nc_mv_summands(pre, &summands, obs_plate)
        else {
            continue;
        };

        if classify_obs_scale(pre, obs_sd, group_dim, &obs_index).is_none() {
            continue;
        }

        let eliminated_vars: Vec<VarId> = parsed_terms.iter().map(|t| t.eliminated_var).collect();
        let mut eliminated_factors: Vec<FactorId> =
            parsed_terms.iter().map(|t| t.prior_factor_id).collect();
        eliminated_factors.push(obs_factor.id);

        // Ensure no eliminated var leaks into obs_sd, any term's mu/tau, or any support bound.
        let mut leaks = false;
        for &vid in &eliminated_vars {
            if expr_uses_var(pre, obs_sd, vid) || support_bounds_use_var(pre, vid) {
                leaks = true;
                break;
            }
            for term in &parsed_terms {
                if term.prior_mean.is_some_and(|e| expr_uses_var(pre, e, vid))
                    || term.prior_sd.is_some_and(|e| expr_uses_var(pre, e, vid))
                {
                    leaks = true;
                    break;
                }
            }
            if leaks {
                break;
            }
        }
        if leaks {
            continue;
        }

        let Some(pruned_det_vars) =
            collect_prunable_det_vars(pre, &eliminated_vars, &eliminated_factors)
        else {
            continue;
        };

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| !eliminated_vars.contains(&v.id));
        post.deterministic_vars
            .retain(|v| !pruned_det_vars.contains(&v.id));
        post.factors.retain(|f| !eliminated_factors.contains(&f.id));

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let mut span = obs_factor.span;
        let mut scope = Vec::new();
        collect_expr_vars(pre, obs_sd, &mut scope);
        let mut call_args = vec![obs_sd];
        let mut term_witnesses = Vec::with_capacity(parsed_terms.len());
        let mut term_records = Vec::with_capacity(parsed_terms.len());
        let mut spans = Vec::with_capacity(parsed_terms.len() + 1);

        for t in &parsed_terms {
            span = span.merge(t.prior_span);
            spans.push(t.prior_span);
            if let Some(mu) = t.prior_mean {
                collect_expr_vars(pre, mu, &mut scope);
                call_args.push(mu);
            }
            if let Some(tau) = t.prior_sd {
                collect_expr_vars(pre, tau, &mut scope);
                call_args.push(tau);
            }
            term_witnesses.push(NonCenteredMvTermWitness {
                eliminated_var: t.eliminated_var,
                prior_factor_id: t.prior_factor_id,
                prior_mean: t.prior_mean,
                prior_sd: t.prior_sd,
                covariate_var: t.covariate_var,
            });
            term_records.push(NonCenteredMvTerm {
                eliminated_name: var_name(pre, t.eliminated_var),
                eliminated_var: t.eliminated_var,
                prior_mean: t.prior_mean,
                prior_sd: t.prior_sd,
                covariate_name: t.covariate_var.map(|cv| var_name(pre, cv)),
            });
        }
        spans.push(obs_factor.span);
        scope.sort_unstable();
        scope.dedup();

        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new("logquad.non_centered_block_diag_mv_marginal"),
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

        let obs_var_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs_var),
                dims: Vec::new(),
            },
            span,
        );
        let const_zero = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            span,
        );
        let const_one = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            span,
        );
        let mut mv_prec_args = Vec::with_capacity(1 + 2 * term_witnesses.len() + 1);
        mv_prec_args.push(obs_sd);
        let mut mv_lin_args = Vec::with_capacity(2 + 3 * term_witnesses.len() + 1);
        mv_lin_args.push(obs_var_ref);
        mv_lin_args.push(obs_sd);
        for tw in &term_witnesses {
            let mu_expr = tw.prior_mean.unwrap_or(const_zero);
            let tau_expr = tw.prior_sd.unwrap_or(const_one);
            let cov_expr = match tw.covariate_var {
                Some(cv) => post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(cv),
                        dims: Vec::new(),
                    },
                    span,
                ),
                None => const_one,
            };
            mv_prec_args.push(tau_expr);
            mv_prec_args.push(cov_expr);
            mv_lin_args.push(mu_expr);
            mv_lin_args.push(tau_expr);
            mv_lin_args.push(cov_expr);
        }
        if let ObsIndexSpec::IndexedMap { index_map_var, .. } = obs_index {
            let idx_ref = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(index_map_var),
                    dims: Vec::new(),
                },
                span,
            );
            mv_prec_args.push(idx_ref);
            mv_lin_args.push(idx_ref);
        }
        let reconstruct_precision = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_NC_MV_COND_PREC),
                args: mv_prec_args,
            },
            span,
        );
        let reconstruct_linear = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_LOGQUAD_NC_MV_COND_LINEAR),
                args: mv_lin_args,
            },
            span,
        );

        let witness = LogQuadNonCenteredBlockDiagMvWitness {
            terms: term_witnesses,
            group_dim,
            obs_factor_id: obs_factor.id,
            obs_index: obs_index.clone(),
            obs_var,
            obs_sd,
            pruned_det_vars,
            marginal_factor_id: next_factor_id,
            reconstruct_precision,
            reconstruct_linear,
        };

        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_NC_BLOCK_DIAG_MV,
            THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadNonCenteredBlockDiagMv(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

        let group_dim_name = dim_name(pre, group_dim);
        let (obs_dim_name, index_map_name) = match obs_index {
            ObsIndexSpec::DirectPlate => (group_dim_name.clone(), None),
            ObsIndexSpec::IndexedMap {
                obs_dim,
                index_map_var,
            } => (dim_name(pre, obs_dim), Some(var_name(pre, index_map_var))),
        };
        let obs_var_name = var_name(pre, obs_var);
        let names_joined = term_records
            .iter()
            .map(|t| t.eliminated_name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let k = term_records.len();

        let cond_prec = LinOp::BlockDiag {
            dim: group_dim,
            block: Box::new(LinOp::Dense {
                dim: group_dim,
                matrix: reconstruct_precision,
            }),
        };
        let reconstruct = Kernel::new(KernelKind::GaussianConditional {
            eliminated: eliminated_vars,
            precision: cond_prec,
            linear: reconstruct_linear,
        });

        let short_hash = &cert.digest.to_hex()[..6];
        let decision = Decision {
            pass: 4,
            rule: RuleId::new(RULE_LOGQUAD_NC_BLOCK_DIAG_MV),
            status: DecisionStatus::Fired,
            reason: format!(
                "[{names_joined}][{group_dim_name}]: {k}×{k} non-centered BlockDiag QR elimination, cert=Proved@{short_hash}"
            ),
            spans,
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_LOGQUAD_NC_BLOCK_DIAG_MV),
            evidence: Evidence::Proved {
                theorem: THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(BlockDiagNcMvElimination {
            terms: term_records,
            group_dim_name,
            group_dim,
            obs_dim_name,
            obs_index,
            index_map_name,
            obs_var_name,
            obs_sd,
            certificate: cert,
            rewrite,
        }));
    }

    Ok(None)
}

struct NcObs1dMatch<'a> {
    factor: &'a Factor,
    obs_var: VarId,
    obs_sd: ExprId,
    obs_index: ObsIndexSpec,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
}

struct ParsedNcMvTerm {
    eliminated_var: VarId,
    prior_factor_id: FactorId,
    prior_span: numenomics_model::SourceSpan,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
    covariate_var: Option<VarId>,
}

fn find_std_normal_prior(
    d: &Density<Constrained>,
    var: VarId,
    plate_dim: DimId,
) -> Option<&Factor> {
    d.factors.iter().find(|factor| {
        factor.plates == [plate_dim]
            && factor.modifier.is_none()
            && matches!(
                &factor.kind,
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    role: FactorRole::Latent,
                } if args.len() == 2
                    && matches_plate_gather(d, *value, var, plate_dim)
                    && is_exact_zero(d, args[0])
                    && is_exact_one(d, args[1])
            )
    })
}

fn find_nc_obs_1d(
    d: &Density<Constrained>,
    z_var: VarId,
    plate_dim: DimId,
) -> Option<NcObs1dMatch<'_>> {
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
        let Some(obs_var) = extract_data_plate_gather(d, *value, obs_plate) else {
            continue;
        };
        if !d
            .data_vars
            .iter()
            .any(|v| v.id == obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            continue;
        }
        let Some((obs_index, prior_mean, prior_sd)) =
            parse_nc_affine_for_var(d, args[0], z_var, plate_dim, obs_plate)
        else {
            continue;
        };
        return Some(NcObs1dMatch {
            factor,
            obs_var,
            obs_sd: args[1],
            obs_index,
            prior_mean,
            prior_sd,
        });
    }
    None
}

struct ParsedNcAffine {
    z_var: VarId,
    plate_dim: DimId,
    obs_index: ObsIndexSpec,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
}

fn parse_nc_mv_summands(
    d: &Density<Constrained>,
    summands: &[ExprId],
    obs_plate: DimId,
) -> Option<(DimId, ObsIndexSpec, Vec<ParsedNcMvTerm>)> {
    let mut shared_group_dim: Option<DimId> = None;
    let mut shared_obs_index: Option<ObsIndexSpec> = None;
    let mut out = Vec::with_capacity(summands.len());
    let mut seen_vars = Vec::with_capacity(summands.len());

    for &summand in summands {
        let (cov_var, affine_expr) = split_optional_covariate(d, summand, obs_plate);
        let parsed = parse_nc_affine_any_var(d, affine_expr, obs_plate)?;

        if seen_vars.contains(&parsed.z_var) {
            return None;
        }
        match shared_group_dim {
            None => shared_group_dim = Some(parsed.plate_dim),
            Some(gd) if gd != parsed.plate_dim => return None,
            Some(_) => {}
        }
        match &shared_obs_index {
            None => shared_obs_index = Some(parsed.obs_index.clone()),
            Some(oi) if *oi != parsed.obs_index => return None,
            Some(_) => {}
        }
        let prior_factor = find_std_normal_prior(d, parsed.z_var, parsed.plate_dim)?;
        seen_vars.push(parsed.z_var);
        out.push(ParsedNcMvTerm {
            eliminated_var: parsed.z_var,
            prior_factor_id: prior_factor.id,
            prior_span: prior_factor.span,
            prior_mean: parsed.prior_mean,
            prior_sd: parsed.prior_sd,
            covariate_var: cov_var,
        });
    }

    Some((shared_group_dim?, shared_obs_index?, out))
}

fn split_optional_covariate(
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
        if let Some(cov) = extract_real_data_plate_gather(d, args[0], obs_plate) {
            return (Some(cov), args[1]);
        }
        if let Some(cov) = extract_real_data_plate_gather(d, args[1], obs_plate) {
            return (Some(cov), args[0]);
        }
    }
    (None, expr)
}

fn parse_nc_affine_for_var(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    plate_dim: DimId,
    obs_plate: DimId,
) -> Option<(ObsIndexSpec, Option<ExprId>, Option<ExprId>)> {
    let parsed = parse_nc_affine_any_var(d, expr, obs_plate)?;
    (parsed.z_var == z_var && parsed.plate_dim == plate_dim).then_some((
        parsed.obs_index,
        parsed.prior_mean,
        parsed.prior_sd,
    ))
}

/// Parses either a direct indexed affine expression `mu + tau * z[idx]` or a gathered
/// deterministic variable `det[idx]` where `det = mu + tau * z` and `z` is a 1D `Support::Real`
/// state variable.
fn parse_nc_affine_any_var(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
) -> Option<ParsedNcAffine> {
    // Form B: gathered deterministic variable `det[idx]` whose init is `mu + tau * z`.
    if let Some((det_vid, plate_dim, obs_index)) = parse_indexed_var_gather(d, expr, obs_plate)
        && let Some(det) = d.deterministic_vars.iter().find(|v| v.id == det_vid)
        && det.ty.dtype == Dtype::Real
        && det.ty.dims == [plate_dim]
        && let Some(mut cur_expr) = det.init
    {
        let mut visited = vec![det_vid];
        while let Some(ExprKind::Atom {
            atom: Atom::Ref(alias_vid),
            ..
        }) = d.exprs.get(cur_expr).map(|n| &n.kind)
        {
            if visited.contains(alias_vid) {
                break;
            }
            let Some(next_init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *alias_vid && v.ty.dims == [plate_dim])
                .and_then(|v| v.init)
            else {
                break;
            };
            visited.push(*alias_vid);
            cur_expr = next_init;
        }
        if let Some((z_var, prior_mean, prior_sd)) = parse_vector_affine(d, cur_expr, plate_dim) {
            return Some(ParsedNcAffine {
                z_var,
                plate_dim,
                obs_index,
                prior_mean,
                prior_sd,
            });
        }
    }

    // Form A: direct indexed affine expression `mu + tau * z[idx]`.
    if let Some(parsed) = parse_direct_indexed_affine(d, expr, obs_plate) {
        // Avoid colliding with centered Pass 4 when there is neither shift nor scale
        // (plain `z[idx]` is already handled by centered `eliminate_block_diag_logquad`).
        if parsed.prior_mean.is_some() || parsed.prior_sd.is_some() {
            return Some(parsed);
        }
    }
    None
}

fn parse_vector_affine(
    d: &Density<Constrained>,
    expr: ExprId,
    plate_dim: DimId,
) -> Option<(VarId, Option<ExprId>, Option<ExprId>)> {
    let as_z = |e: ExprId| -> Option<VarId> {
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = d.exprs.get(e)?.kind
        else {
            return None;
        };
        is_nc_state_var(d, vid, plate_dim).then_some(vid)
    };
    let as_scaled_z = |e: ExprId| -> Option<(VarId, ExprId)> {
        let ExprKind::Map {
            op: MapOp::Mul,
            args,
        } = d.exprs.get(e)?.kind.clone()
        else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        if is_scalar_prior_param(d, args[0])
            && let Some(z) = as_z(args[1])
        {
            return Some((z, args[0]));
        }
        if is_scalar_prior_param(d, args[1])
            && let Some(z) = as_z(args[0])
        {
            return Some((z, args[1]));
        }
        None
    };

    if let Some(z) = as_z(expr) {
        return Some((z, None, None));
    }
    if let Some((z, tau)) = as_scaled_z(expr) {
        return Some((z, None, Some(tau)));
    }
    let ExprKind::Map {
        op: MapOp::Add,
        args,
    } = d.exprs.get(expr)?.kind.clone()
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    if is_scalar_prior_param(d, args[0]) {
        if let Some((z, tau)) = as_scaled_z(args[1]) {
            return Some((z, Some(args[0]), Some(tau)));
        }
        if let Some(z) = as_z(args[1]) {
            return Some((z, Some(args[0]), None));
        }
    }
    if is_scalar_prior_param(d, args[1]) {
        if let Some((z, tau)) = as_scaled_z(args[0]) {
            return Some((z, Some(args[1]), Some(tau)));
        }
        if let Some(z) = as_z(args[0]) {
            return Some((z, Some(args[1]), None));
        }
    }
    None
}

fn parse_direct_indexed_affine(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
) -> Option<ParsedNcAffine> {
    let as_z_gather = |e: ExprId| -> Option<(VarId, DimId, ObsIndexSpec)> {
        let (vid, plate_dim, obs_index) = parse_indexed_var_gather(d, e, obs_plate)?;
        is_nc_state_var(d, vid, plate_dim).then_some((vid, plate_dim, obs_index))
    };
    let as_scaled_z = |e: ExprId| -> Option<(VarId, DimId, ObsIndexSpec, ExprId)> {
        let ExprKind::Map {
            op: MapOp::Mul,
            args,
        } = d.exprs.get(e)?.kind.clone()
        else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        if is_scalar_prior_param(d, args[0])
            && let Some((z, pd, oi)) = as_z_gather(args[1])
        {
            return Some((z, pd, oi, args[0]));
        }
        if is_scalar_prior_param(d, args[1])
            && let Some((z, pd, oi)) = as_z_gather(args[0])
        {
            return Some((z, pd, oi, args[1]));
        }
        None
    };

    if let Some((z_var, plate_dim, obs_index)) = as_z_gather(expr) {
        return Some(ParsedNcAffine {
            z_var,
            plate_dim,
            obs_index,
            prior_mean: None,
            prior_sd: None,
        });
    }
    if let Some((z_var, plate_dim, obs_index, tau)) = as_scaled_z(expr) {
        return Some(ParsedNcAffine {
            z_var,
            plate_dim,
            obs_index,
            prior_mean: None,
            prior_sd: Some(tau),
        });
    }
    let ExprKind::Map {
        op: MapOp::Add,
        args,
    } = d.exprs.get(expr)?.kind.clone()
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    if is_scalar_prior_param(d, args[0]) {
        if let Some((z_var, plate_dim, obs_index, tau)) = as_scaled_z(args[1]) {
            return Some(ParsedNcAffine {
                z_var,
                plate_dim,
                obs_index,
                prior_mean: Some(args[0]),
                prior_sd: Some(tau),
            });
        }
        if let Some((z_var, plate_dim, obs_index)) = as_z_gather(args[1]) {
            return Some(ParsedNcAffine {
                z_var,
                plate_dim,
                obs_index,
                prior_mean: Some(args[0]),
                prior_sd: None,
            });
        }
    }
    if is_scalar_prior_param(d, args[1]) {
        if let Some((z_var, plate_dim, obs_index, tau)) = as_scaled_z(args[0]) {
            return Some(ParsedNcAffine {
                z_var,
                plate_dim,
                obs_index,
                prior_mean: Some(args[1]),
                prior_sd: Some(tau),
            });
        }
        if let Some((z_var, plate_dim, obs_index)) = as_z_gather(args[0]) {
            return Some(ParsedNcAffine {
                z_var,
                plate_dim,
                obs_index,
                prior_mean: Some(args[1]),
                prior_sd: None,
            });
        }
    }
    None
}

fn parse_indexed_var_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
) -> Option<(VarId, DimId, ObsIndexSpec)> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = d.exprs.get(source)?.kind
    else {
        return None;
    };
    if dim == obs_plate
        && matches!(
            d.exprs.get(index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == obs_plate
        )
    {
        return Some((vid, dim, ObsIndexSpec::DirectPlate));
    }
    let index_map_var = extract_data_plate_gather(d, index, obs_plate)?;
    let valid_map = d.data_vars.iter().any(|v| {
        v.id == index_map_var && v.ty.dtype == Dtype::Index(dim) && v.ty.dims == [obs_plate]
    });
    valid_map.then_some((
        vid,
        dim,
        ObsIndexSpec::IndexedMap {
            obs_dim: obs_plate,
            index_map_var,
        },
    ))
}

/// Computes the transitive closure of `pre.deterministic_vars` that depend on `eliminated_vars`,
/// and returns `Some(pruned_det_vars)` iff NO surviving factor or support bound references any
/// variable in `eliminated_vars ∪ pruned_det_vars`.
fn collect_prunable_det_vars(
    pre: &Density<Constrained>,
    eliminated_vars: &[VarId],
    eliminated_factors: &[FactorId],
) -> Option<Vec<VarId>> {
    // Check surviving pre factors directly against eliminated_vars (transitively via dets).
    for factor in &pre.factors {
        if eliminated_factors.contains(&factor.id) {
            continue;
        }
        for &vid in eliminated_vars {
            if factor_uses_var(pre, factor, vid) {
                return None;
            }
        }
    }
    // Collect every deterministic variable that transitively depends on any eliminated_var.
    let mut pruned = Vec::new();
    for dv in &pre.deterministic_vars {
        if let Some(init) = dv.init
            && eliminated_vars.iter().any(|&v| expr_uses_var(pre, init, v))
        {
            pruned.push(dv.id);
        }
    }
    // Verify no surviving factor or support bound references any pruned deterministic var.
    for &det_id in &pruned {
        if support_bounds_use_var(pre, det_id) {
            return None;
        }
        for factor in &pre.factors {
            if !eliminated_factors.contains(&factor.id) && factor_uses_var(pre, factor, det_id) {
                return None;
            }
        }
    }
    Some(pruned)
}

fn is_nc_state_var(d: &Density<Constrained>, vid: VarId, plate_dim: DimId) -> bool {
    d.state_vars.iter().any(|v| {
        v.id == vid
            && v.ty.dtype == Dtype::Real
            && v.ty.support == Support::Real
            && v.ty.dims == [plate_dim]
    })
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
    matches!(
        d.exprs.get(index).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
    .then_some(vid)
}

fn extract_data_plate_gather(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> Option<VarId> {
    let vid = extract_plate_gather_var(d, expr, dim)?;
    d.data_vars.iter().any(|v| v.id == vid).then_some(vid)
}

fn extract_real_data_plate_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    dim: DimId,
) -> Option<VarId> {
    let vid = extract_plate_gather_var(d, expr, dim)?;
    d.data_vars
        .iter()
        .any(|v| v.id == vid && v.ty.dtype == Dtype::Real && v.ty.dims == [dim])
        .then_some(vid)
}

fn flatten_add_tree(d: &Density<Constrained>, expr: ExprId, out: &mut Vec<ExprId>) {
    if let Some(ExprKind::Map {
        op: MapOp::Add,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && args.len() == 2
    {
        flatten_add_tree(d, args[0], out);
        flatten_add_tree(d, args[1], out);
        return;
    }
    out.push(expr);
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

//! Untrusted Pass 3 exact discrete marginalization for 1D `Finite(State)` HMMs
//! over ordered `Seq` dimensions (forward algorithm + FFBS reconstruction).

use crate::logquad::{expr_uses_var, is_positive_expr, support_bounds_use_var};
use numenomics_cert::{
    CertError, CertWitness, HmmMarginalWitness, RULE_HMM_MARGINAL, RewriteCertificate,
    THEOREM_HMM_MARGINAL, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DimKind, DistFamily, Dtype,
    Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId,
    KernelKind, Literal, MapOp, Rewrite, RuleId, Support, VarId,
};

/// Discovered and certified Pass 3 HMM forward marginalization record.
#[derive(Debug, Clone)]
pub struct HmmMarginalElimination {
    /// Name of the eliminated discrete state sequence variable (e.g., `"z"`).
    pub discrete_name: String,
    /// Eliminated discrete state sequence variable ID.
    pub discrete_var: VarId,
    /// Ordered sequence dimension name (e.g., `"Time"`).
    pub time_dim_name: String,
    /// Ordered sequence dimension ID.
    pub time_dim: DimId,
    /// Discrete state dimension name (e.g., `"State"`).
    pub state_dim_name: String,
    /// Discrete state dimension ID.
    pub state_dim: DimId,
    /// Initial state simplex variable name (e.g., `"pi"`).
    pub init_probs_name: String,
    /// Initial state simplex variable ID.
    pub init_probs_var: VarId,
    /// Transition matrix variable name (e.g., `"trans"`).
    pub trans_name: String,
    /// Transition matrix variable ID.
    pub trans_var: VarId,
    /// Emission mean vector variable name (e.g., `"mu"`).
    pub emission_mu_name: String,
    /// Emission mean vector variable ID.
    pub emission_mu_var: VarId,
    /// Emission standard deviation variable name (e.g., `"sigma"`).
    pub emission_sigma_name: String,
    /// Emission standard deviation variable ID.
    pub emission_sigma_var: VarId,
    /// `true` if `sigma` is indexed per state (`sigma[z[t]]`), `false` if scalar shared.
    pub emission_sigma_per_state: bool,
    /// Observed response variable name (e.g., `"y"`).
    pub obs_var_name: String,
    /// Observed response variable ID.
    pub obs_var: VarId,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Attempts Pass 3 exact HMM forward discrete marginalization on `pre`.
///
/// Emits a [`RewriteCertificate`] and immediately replays it through the trusted
/// [`verify_certificate`] checker before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_hmm_marginal(
    pre: &Density<Constrained>,
) -> Result<Option<HmmMarginalElimination>, CertError> {
    for z_var in &pre.state_vars {
        if z_var.ty.dtype != Dtype::Int || z_var.ty.dims.len() != 1 {
            continue;
        }
        let Support::Finite(state_dim) = z_var.ty.support else {
            continue;
        };
        let time_dim = z_var.ty.dims[0];
        let Some(time_decl) = pre.dims.iter().find(|d| d.id == time_dim) else {
            continue;
        };
        if time_decl.kind != DimKind::Seq {
            continue;
        }

        // Find matching unmodified Markov transition factor:
        // `z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))`
        // (or `select(t > 0, trans[z[t - 1]], pi)`).
        let Some((trans_factor, init_probs_var, trans_var)) =
            find_hmm_transition(pre, z_var.id, time_dim, state_dim)
        else {
            continue;
        };

        // Validate `pi: simplex[State]` and `trans: simplex[State][State]`.
        let Some(init_decl) = pre.state_vars.iter().find(|v| v.id == init_probs_var) else {
            continue;
        };
        if init_decl.ty.dtype != Dtype::Real
            || init_decl.ty.support != Support::Simplex(state_dim)
            || init_decl.ty.dims != [state_dim]
        {
            continue;
        }
        let Some(trans_decl) = pre.state_vars.iter().find(|v| v.id == trans_var) else {
            continue;
        };
        if trans_decl.ty.dtype != Dtype::Real
            || trans_decl.ty.support != Support::Simplex(state_dim)
            || trans_decl.ty.dims != [state_dim, state_dim]
        {
            continue;
        }

        // Find matching unmodified Observed Normal emission factor:
        // `observe y[t] ~ normal(mu[z[t]], sigma)` or `normal(mu[z[t]], sigma[z[t]])`.
        let Some((emit_factor, obs_var, emission_mu_var, emission_sigma_var, sigma_arg, per_state)) =
            find_hmm_emission(pre, z_var.id, time_dim, state_dim)
        else {
            continue;
        };

        if !is_positive_expr(pre, sigma_arg) {
            continue;
        }

        // Exhaustiveness: `z_var` must not appear in any other factor, modifier, or support bound.
        if support_bounds_use_var(pre, z_var.id)
            || pre.factors.iter().any(|f| {
                f.id != trans_factor.id
                    && f.id != emit_factor.id
                    && factor_uses_var(pre, f, z_var.id)
            })
        {
            continue;
        }

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != z_var.id);
        post.factors
            .retain(|f| f.id != trans_factor.id && f.id != emit_factor.id);

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let span = trans_factor.span.merge(emit_factor.span);
        let pi_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(init_probs_var),
                dims: Vec::new(),
            },
            span,
        );
        let trans_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(trans_var),
                dims: Vec::new(),
            },
            span,
        );
        let mu_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(emission_mu_var),
                dims: Vec::new(),
            },
            span,
        );
        let sigma_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(emission_sigma_var),
                dims: Vec::new(),
            },
            span,
        );
        let obs_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs_var),
                dims: Vec::new(),
            },
            span,
        );
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(RULE_HMM_MARGINAL),
                args: vec![pi_ref, trans_ref, mu_ref, sigma_ref, obs_ref],
            },
            span,
        );
        let mut scope = vec![
            init_probs_var,
            trans_var,
            emission_mu_var,
            emission_sigma_var,
            obs_var,
        ];
        scope.sort_unstable();
        scope.dedup();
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

        let witness = HmmMarginalWitness {
            discrete_var: z_var.id,
            time_dim,
            state_dim,
            transition_factor: trans_factor.id,
            emission_factor: emit_factor.id,
            init_probs_var,
            trans_var,
            emission_mu_var,
            emission_sigma_var,
            obs_var,
            marginal_factor: next_factor_id,
        };

        let cert = RewriteCertificate::seal(
            RULE_HMM_MARGINAL,
            THEOREM_HMM_MARGINAL,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::HmmMarginal(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

        let time_dim_name = time_decl.name.clone();
        let state_dim_name = pre
            .dims
            .iter()
            .find(|d| d.id == state_dim)
            .map_or_else(|| format!("dim_{}", state_dim.0), |d| d.name.clone());
        let mu_name = var_name(pre, emission_mu_var);
        let sigma_name = var_name(pre, emission_sigma_var);
        let obs_var_name = pre
            .data_vars
            .iter()
            .find(|v| v.id == obs_var)
            .map_or_else(|| format!("var_{}", obs_var.0), |v| v.name.clone());

        let reconstruct = Kernel::new(KernelKind::ForwardBackward {
            seq_dim: time_dim,
            state_dim,
            eliminated: z_var.id,
        });

        let short_hash = &cert.digest.to_hex()[..6];
        let decision = Decision {
            pass: 3,
            rule: RuleId::new(RULE_HMM_MARGINAL),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{time_dim_name}]: finite[{state_dim_name}] eliminated via Pass 3 exact forward algorithm; reconstructed via FFBS, cert=Proved@{short_hash}",
                z_var.name
            ),
            spans: vec![trans_factor.span, emit_factor.span],
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_HMM_MARGINAL),
            evidence: Evidence::Proved {
                theorem: THEOREM_HMM_MARGINAL.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(HmmMarginalElimination {
            discrete_name: z_var.name.clone(),
            discrete_var: z_var.id,
            time_dim_name,
            time_dim,
            state_dim_name,
            state_dim,
            init_probs_name: init_decl.name.clone(),
            init_probs_var,
            trans_name: trans_decl.name.clone(),
            trans_var,
            emission_mu_name: mu_name,
            emission_mu_var,
            emission_sigma_name: sigma_name,
            emission_sigma_var,
            emission_sigma_per_state: per_state,
            obs_var_name,
            obs_var,
            certificate: cert,
            rewrite,
        }));
    }

    Ok(None)
}

fn find_hmm_transition(
    d: &Density<Constrained>,
    z_var: VarId,
    time_dim: DimId,
    state_dim: DimId,
) -> Option<(&Factor, VarId, VarId)> {
    for factor in &d.factors {
        if factor.plates != [time_dim] || factor.modifier.is_some() {
            continue;
        }
        let FactorKind::Dist {
            family: DistFamily::Categorical,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
        else {
            continue;
        };
        if args.len() != 1 || !is_plate_gather(d, *value, z_var, time_dim) {
            continue;
        }
        if let Some((pi_var, trans_var)) = parse_hmm_select(d, args[0], z_var, time_dim, state_dim)
        {
            return Some((factor, pi_var, trans_var));
        }
    }
    None
}

fn find_hmm_emission(
    d: &Density<Constrained>,
    z_var: VarId,
    time_dim: DimId,
    state_dim: DimId,
) -> Option<(&Factor, VarId, VarId, VarId, ExprId, bool)> {
    for factor in &d.factors {
        if factor.plates != [time_dim] || factor.modifier.is_some() {
            continue;
        }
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
        let Some(obs_var) = extract_data_plate_gather(d, *value, time_dim) else {
            continue;
        };
        let Some(mu_var) = extract_state_indexed_by_z(d, args[0], z_var, time_dim, state_dim)
        else {
            continue;
        };
        if !d
            .state_vars
            .iter()
            .any(|v| v.id == mu_var && v.ty.dtype == Dtype::Real && v.ty.dims == [state_dim])
        {
            continue;
        }

        if let Some(sigma_var) = extract_state_indexed_by_z(d, args[1], z_var, time_dim, state_dim)
        {
            let valid_sigma = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .any(|v| v.id == sigma_var && v.ty.dims == [state_dim]);
            if valid_sigma {
                return Some((factor, obs_var, mu_var, sigma_var, args[1], true));
            }
        } else if let Some(sigma_var) = extract_var_ref(d, args[1]) {
            let valid_sigma = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .any(|v| v.id == sigma_var && v.ty.dims.is_empty());
            if valid_sigma {
                return Some((factor, obs_var, mu_var, sigma_var, args[1], false));
            }
        }
    }
    None
}

fn parse_hmm_select(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    time_dim: DimId,
    state_dim: DimId,
) -> Option<(VarId, VarId)> {
    let ExprKind::Map {
        op: MapOp::Select,
        args,
    } = d.exprs.get(expr)?.kind.clone()
    else {
        return None;
    };
    if args.len() != 3 {
        return None;
    }
    let (cond, then_e, else_e) = (args[0], args[1], args[2]);
    if is_time_eq_zero(d, cond, time_dim) {
        let pi_var = extract_var_ref(d, then_e)?;
        let trans_var = extract_trans_prev_gather(d, else_e, z_var, time_dim, state_dim)?;
        Some((pi_var, trans_var))
    } else if is_time_gt_zero(d, cond, time_dim) {
        let trans_var = extract_trans_prev_gather(d, then_e, z_var, time_dim, state_dim)?;
        let pi_var = extract_var_ref(d, else_e)?;
        Some((pi_var, trans_var))
    } else {
        None
    }
}

fn extract_trans_prev_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    time_dim: DimId,
    state_dim: DimId,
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
    if dim != state_dim {
        return None;
    }
    let trans_var = extract_var_ref(d, source)?;
    let ExprKind::Gather {
        source: z_src,
        dim: z_dim,
        axis: 0,
        index: z_idx,
    } = d.exprs.get(index)?.kind
    else {
        return None;
    };
    if z_dim != time_dim || extract_var_ref(d, z_src) != Some(z_var) {
        return None;
    }
    is_time_minus_one(d, z_idx, time_dim).then_some(trans_var)
}

fn extract_state_indexed_by_z(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    time_dim: DimId,
    state_dim: DimId,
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
    if dim != state_dim || !is_plate_gather(d, index, z_var, time_dim) {
        return None;
    }
    extract_var_ref(d, source)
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
    d.data_vars
        .iter()
        .any(|v| v.id == vid && v.ty.dtype == Dtype::Real && v.ty.dims == [dim])
        .then_some(vid)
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

fn is_int_const(d: &Density<Constrained>, expr: ExprId, target: i64) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) if *v == target
    )
}

fn is_time_eq_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Eq,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2
        && ((is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0))
            || (is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim)))
}

fn is_time_gt_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Gt => is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0),
        MapOp::Lt => is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim),
        MapOp::Ne => {
            (is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0))
                || (is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim))
        }
        _ => false,
    }
}

fn is_time_minus_one(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Sub,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2 && is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 1)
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

fn var_name(d: &Density<Constrained>, vid: VarId) -> String {
    d.state_vars
        .iter()
        .chain(&d.data_vars)
        .chain(&d.deterministic_vars)
        .find(|v| v.id == vid)
        .map_or_else(|| format!("var_{}", vid.0), |v| v.name.clone())
}

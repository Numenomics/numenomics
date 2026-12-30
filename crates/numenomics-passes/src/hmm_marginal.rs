//! Untrusted Pass 3 exact discrete marginalization for 1D `Finite(State)` HMMs
//! over ordered `Seq` dimensions (forward algorithm + FFBS reconstruction).
//!
//! Backed by `NumenomicsPPL.hmm_marginal_sound` (`HmmMarginal.lean`) and
//! `NumenomicsPPL.hmm_timeVarying_marginal_sound` (`HmmTimeVarying.lean`) for
//! arbitrary nonnegative emissions `e : Fin T -> Fin S -> ENNReal` and optional
//! `| mi(mask)` missing-observation masking.

use crate::dynamic_block::is_strictly_data_mask_dynamic;
use crate::logquad::{collect_expr_vars, expr_uses_var, is_positive_expr, support_bounds_use_var};
use numenomics_cert::{
    CertError, CertWitness, HmmEmissionArg, HmmMarginalWitness, RULE_HMM_MARGINAL,
    RewriteCertificate, THEOREM_HMM_MARGINAL, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DimKind, DistFamily, DistModifier,
    Dtype, Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId,
    KernelKind, Literal, MapOp, PotentialRole, Rewrite, RuleId, Stage, Support, VarId,
};

/// Resolved Pass 3 HMM emission argument descriptor mirroring [`HmmEmissionArg`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HmmEmissionArgSpec {
    /// Constant scalar numeric literal in `pre.exprs`.
    Const {
        /// Expression ID of the literal in `pre.exprs`.
        expr: ExprId,
    },
    /// Scalar parameter or data variable (`dims == []`).
    Scalar {
        /// Variable ID in `pre.state_vars` or `pre.data_vars`.
        var: VarId,
        /// Variable name.
        name: String,
    },
    /// Per-state 1D parameter or data variable (`dims == [state_dim]`).
    PerState {
        /// Variable ID in `pre.state_vars` or `pre.data_vars`.
        var: VarId,
        /// Variable name.
        name: String,
    },
    /// Per-state 2D vector parameter or data variable (`dims == [state_dim, event_dim]`).
    PerStateVec {
        /// Variable ID in `pre.state_vars` or `pre.data_vars`.
        var: VarId,
        /// Variable name.
        name: String,
        /// Event / vocabulary dimension ID.
        event_dim: DimId,
        /// Event / vocabulary dimension name.
        event_dim_name: String,
    },
    /// Per-time 1D `Stage::Data` variable (`dims == [time_dim]`), e.g. Binomial trials `n[t]`.
    PerTimeData {
        /// Data variable ID in `pre.data_vars`.
        var: VarId,
        /// Variable name.
        name: String,
    },
}

impl HmmEmissionArgSpec {
    /// Returns the referenced variable ID, or `None` for constant literals.
    #[must_use]
    pub const fn var(&self) -> Option<VarId> {
        match *self {
            Self::Const { .. } => None,
            Self::Scalar { var, .. }
            | Self::PerState { var, .. }
            | Self::PerStateVec { var, .. }
            | Self::PerTimeData { var, .. } => Some(var),
        }
    }

    /// Converts this wrapper spec to its canonical certificate witness representation.
    #[must_use]
    pub const fn to_witness_arg(&self) -> HmmEmissionArg {
        match *self {
            Self::Const { expr } => HmmEmissionArg::Const(expr),
            Self::Scalar { var, .. } => HmmEmissionArg::Scalar { var },
            Self::PerState { var, .. } => HmmEmissionArg::PerState { var },
            Self::PerStateVec { var, event_dim, .. } => {
                HmmEmissionArg::PerStateVec { var, event_dim }
            }
            Self::PerTimeData { var, .. } => HmmEmissionArg::PerTimeData { var },
        }
    }
}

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
    /// Observed emission distribution family (`Normal`, `Poisson`, `Categorical`, `Bernoulli`, ...).
    pub emission_family: DistFamily,
    /// Certified emission parameter descriptors in distribution arity order.
    pub emission_args: Vec<HmmEmissionArgSpec>,
    /// Observed response variable name (e.g., `"y"`).
    pub obs_var_name: String,
    /// Observed response variable ID.
    pub obs_var: VarId,
    /// Optional scalar `Stage::Data` missingness indicator expression from `| mi(mask)`.
    pub missing_mask: Option<ExprId>,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Returns `true` iff `family` is supported by Pass 3 HMM emission marginalization.
const fn is_supported_hmm_emission_family(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::LogNormal
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::StudentT
            | DistFamily::Poisson
            | DistFamily::PoissonLog
            | DistFamily::Bernoulli
            | DistFamily::BernoulliLogit
            | DistFamily::Binomial
            | DistFamily::BinomialLogit
            | DistFamily::NegBinomial2
            | DistFamily::NegBinomial2Log
            | DistFamily::Categorical
            | DistFamily::CategoricalLogit
    )
}

/// Returns `true` iff `obs_dtype` is compatible with observed data under `family`.
const fn hmm_obs_dtype_compatible(family: DistFamily, obs_dtype: Dtype) -> bool {
    match family {
        DistFamily::Normal
        | DistFamily::LogNormal
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::StudentT => matches!(obs_dtype, Dtype::Real),
        DistFamily::Poisson
        | DistFamily::PoissonLog
        | DistFamily::Bernoulli
        | DistFamily::BernoulliLogit
        | DistFamily::Binomial
        | DistFamily::BinomialLogit
        | DistFamily::NegBinomial2
        | DistFamily::NegBinomial2Log => matches!(obs_dtype, Dtype::Int | Dtype::Real),
        DistFamily::Categorical | DistFamily::CategoricalLogit => matches!(obs_dtype, Dtype::Int),
        _ => false,
    }
}

/// Returns `true` iff argument `arg_idx` of `family` must be algebraically strictly positive.
const fn hmm_arg_requires_positivity(family: DistFamily, arg_idx: usize) -> bool {
    matches!(
        (family, arg_idx),
        (
            DistFamily::Normal | DistFamily::LogNormal | DistFamily::NegBinomial2Log,
            1
        ) | (DistFamily::Exponential | DistFamily::Poisson, 0)
            | (DistFamily::Gamma | DistFamily::NegBinomial2, 0 | 1)
            | (DistFamily::StudentT, 0 | 2)
    )
}

struct ParsedHmmEmission<'a> {
    factor: &'a Factor,
    family: DistFamily,
    obs_var: VarId,
    emission_args: Vec<HmmEmissionArgSpec>,
    missing_mask: Option<ExprId>,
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

        // Find matching Observed emission factor (Normal or non-Normal discrete/continuous)
        // with optional Stage::Data `| mi(mask)` missing-observation masking.
        let Some(parsed_emit) = find_hmm_emission(pre, z_var.id, time_dim, state_dim) else {
            continue;
        };

        // Exhaustiveness: `z_var` must not appear in support bounds, deterministic vars,
        // or any other factor/modifier.
        if support_bounds_use_var(pre, z_var.id)
            || pre
                .deterministic_vars
                .iter()
                .any(|dv| dv.init.is_some_and(|e| expr_uses_var(pre, e, z_var.id)))
            || pre.factors.iter().any(|f| {
                f.id != trans_factor.id
                    && f.id != parsed_emit.factor.id
                    && factor_uses_var(pre, f, z_var.id)
            })
        {
            continue;
        }

        // Construct post-rewrite `Density<Constrained>`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != z_var.id);
        post.factors
            .retain(|f| f.id != trans_factor.id && f.id != parsed_emit.factor.id);

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let span = trans_factor.span.merge(parsed_emit.factor.span);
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
        let mut call_args = vec![pi_ref, trans_ref];
        let mut scope = vec![init_probs_var, trans_var];
        for arg in &parsed_emit.emission_args {
            match *arg {
                HmmEmissionArgSpec::Const { expr } => {
                    call_args.push(expr);
                }
                HmmEmissionArgSpec::Scalar { var, .. }
                | HmmEmissionArgSpec::PerState { var, .. }
                | HmmEmissionArgSpec::PerStateVec { var, .. }
                | HmmEmissionArgSpec::PerTimeData { var, .. } => {
                    let arg_ref = post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Ref(var),
                            dims: Vec::new(),
                        },
                        span,
                    );
                    call_args.push(arg_ref);
                    scope.push(var);
                }
            }
        }
        let obs_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(parsed_emit.obs_var),
                dims: Vec::new(),
            },
            span,
        );
        call_args.push(obs_ref);
        scope.push(parsed_emit.obs_var);
        if let Some(mask) = parsed_emit.missing_mask {
            call_args.push(mask);
            collect_expr_vars(pre, mask, &mut scope);
        }
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(RULE_HMM_MARGINAL),
                args: call_args,
            },
            span,
        );
        scope.sort_unstable();
        scope.dedup();
        post.factors.push(Factor {
            id: next_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span,
        });

        let witness_emission_args: Vec<HmmEmissionArg> = parsed_emit
            .emission_args
            .iter()
            .map(HmmEmissionArgSpec::to_witness_arg)
            .collect();
        let witness = HmmMarginalWitness {
            discrete_var: z_var.id,
            time_dim,
            state_dim,
            transition_factor: trans_factor.id,
            emission_factor: parsed_emit.factor.id,
            emission_family: parsed_emit.family,
            init_probs_var,
            trans_var,
            emission_args: witness_emission_args,
            obs_var: parsed_emit.obs_var,
            missing_mask: parsed_emit.missing_mask,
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
        let state_dim_name = dim_name(pre, state_dim);
        let obs_var_name = pre
            .data_vars
            .iter()
            .find(|v| v.id == parsed_emit.obs_var)
            .map_or_else(
                || format!("var_{}", parsed_emit.obs_var.0),
                |v| v.name.clone(),
            );

        let reconstruct = Kernel::new(KernelKind::ForwardBackward {
            seq_dim: time_dim,
            state_dim,
            eliminated: z_var.id,
        });

        let short_hash = &cert.digest.to_hex()[..6];
        let family_label = parsed_emit.family.as_str();
        let mask_note = if parsed_emit.missing_mask.is_some() {
            " with | mi(mask)"
        } else {
            ""
        };
        let decision = Decision {
            pass: 3,
            rule: RuleId::new(RULE_HMM_MARGINAL),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{time_dim_name}]: finite[{state_dim_name}] ({family_label}{mask_note}) eliminated via Pass 3 exact forward algorithm; reconstructed via FFBS, cert=Proved@{short_hash}",
                z_var.name
            ),
            spans: vec![trans_factor.span, parsed_emit.factor.span],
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
            emission_family: parsed_emit.family,
            emission_args: parsed_emit.emission_args,
            obs_var_name,
            obs_var: parsed_emit.obs_var,
            missing_mask: parsed_emit.missing_mask,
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

#[allow(clippy::too_many_lines)]
fn find_hmm_emission(
    d: &Density<Constrained>,
    z_var: VarId,
    time_dim: DimId,
    state_dim: DimId,
) -> Option<ParsedHmmEmission<'_>> {
    for factor in &d.factors {
        if factor.plates != [time_dim] {
            continue;
        }
        let missing_mask = match &factor.modifier {
            None => None,
            Some(DistModifier::Mi { is_missing }) => {
                if expr_uses_var(d, *is_missing, z_var)
                    || !is_strictly_data_mask_dynamic(d, *is_missing, time_dim)
                {
                    continue;
                }
                Some(*is_missing)
            }
            Some(_) => continue,
        };
        let FactorKind::Dist {
            family,
            value,
            args,
            role: FactorRole::Observed,
        } = &factor.kind
        else {
            continue;
        };
        if !is_supported_hmm_emission_family(*family) || args.len() != family.arity() {
            continue;
        }
        let Some((obs_var, obs_support)) = extract_data_plate_gather(d, *value, time_dim, *family)
        else {
            continue;
        };

        let mut parsed_args = Vec::with_capacity(args.len());
        let mut has_state_dep = false;
        let mut all_ok = true;
        for (arg_idx, &arg_expr) in args.iter().enumerate() {
            if hmm_arg_requires_positivity(*family, arg_idx) && !is_positive_expr(d, arg_expr) {
                all_ok = false;
                break;
            }
            let Some((spec, state_dep)) = parse_hmm_emission_arg(
                d,
                *family,
                obs_support,
                arg_idx,
                arg_expr,
                z_var,
                time_dim,
                state_dim,
            ) else {
                all_ok = false;
                break;
            };
            if spec.var() == Some(z_var) {
                all_ok = false;
                break;
            }
            has_state_dep |= state_dep;
            parsed_args.push(spec);
        }
        if all_ok && has_state_dep {
            return Some(ParsedHmmEmission {
                factor,
                family: *family,
                obs_var,
                emission_args: parsed_args,
                missing_mask,
            });
        }
    }
    None
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn parse_hmm_emission_arg(
    d: &Density<Constrained>,
    family: DistFamily,
    obs_support: &Support,
    arg_idx: usize,
    arg_expr: ExprId,
    z_var: VarId,
    time_dim: DimId,
    state_dim: DimId,
) -> Option<(HmmEmissionArgSpec, bool)> {
    let is_categorical = matches!(
        family,
        DistFamily::Categorical | DistFamily::CategoricalLogit
    );
    let is_binomial_trials =
        matches!(family, DistFamily::Binomial | DistFamily::BinomialLogit) && arg_idx == 0;

    if is_categorical {
        let var = extract_state_indexed_by_z(d, arg_expr, z_var, time_dim, state_dim)?;
        let is_state_var = d.state_vars.iter().any(|v| v.id == var);
        let v = d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .find(|v| v.id == var)?;
        if !is_state_var && !matches!(v.ty.stage, Stage::Static | Stage::Data) {
            return None;
        }
        if v.ty.dtype != Dtype::Real || v.ty.dims.len() != 2 || v.ty.dims[0] != state_dim {
            return None;
        }
        let event_dim = v.ty.dims[1];
        if !d.dims.iter().any(|dim| dim.id == event_dim) {
            return None;
        }
        if let Support::Finite(fin_dim) = *obs_support
            && fin_dim != event_dim
        {
            return None;
        }
        if family == DistFamily::Categorical
            && is_state_var
            && v.ty.support != Support::Simplex(event_dim)
        {
            return None;
        }
        return Some((
            HmmEmissionArgSpec::PerStateVec {
                var,
                name: v.name.clone(),
                event_dim,
                event_dim_name: dim_name(d, event_dim),
            },
            true,
        ));
    }

    if is_binomial_trials {
        if is_finite_numeric_const(d, arg_expr) {
            return Some((HmmEmissionArgSpec::Const { expr: arg_expr }, false));
        }
        if let Some(var) = extract_per_time_data_gather(d, arg_expr, time_dim) {
            return Some((
                HmmEmissionArgSpec::PerTimeData {
                    var,
                    name: var_name(d, var),
                },
                false,
            ));
        }
        if let Some(var) = extract_var_ref(d, arg_expr) {
            let v = d.data_vars.iter().find(|v| v.id == var)?;
            if matches!(v.ty.stage, Stage::Static | Stage::Data)
                && matches!(v.ty.dtype, Dtype::Int | Dtype::Real)
                && v.ty.dims.is_empty()
            {
                return Some((
                    HmmEmissionArgSpec::Scalar {
                        var,
                        name: v.name.clone(),
                    },
                    false,
                ));
            }
        }
        return None;
    }

    if is_finite_numeric_const(d, arg_expr) {
        return Some((HmmEmissionArgSpec::Const { expr: arg_expr }, false));
    }
    if let Some(var) = extract_state_indexed_by_z(d, arg_expr, z_var, time_dim, state_dim) {
        let is_state_var = d.state_vars.iter().any(|v| v.id == var);
        let v = d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .find(|v| v.id == var)?;
        if !is_state_var && !matches!(v.ty.stage, Stage::Static | Stage::Data) {
            return None;
        }
        if v.ty.dtype == Dtype::Real && v.ty.dims == [state_dim] {
            return Some((
                HmmEmissionArgSpec::PerState {
                    var,
                    name: v.name.clone(),
                },
                true,
            ));
        }
    }
    if let Some(var) = extract_var_ref(d, arg_expr) {
        let is_state_var = d.state_vars.iter().any(|v| v.id == var);
        let v = d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .find(|v| v.id == var)?;
        if !is_state_var && !matches!(v.ty.stage, Stage::Static | Stage::Data) {
            return None;
        }
        if v.ty.dtype == Dtype::Real && v.ty.dims.is_empty() {
            return Some((
                HmmEmissionArgSpec::Scalar {
                    var,
                    name: v.name.clone(),
                },
                false,
            ));
        }
    }
    None
}

fn is_finite_numeric_const(d: &Density<Constrained>, expr: ExprId) -> bool {
    d.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } if dims.is_empty() && v.is_finite()
        ) || matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(_)),
                dims,
            } if dims.is_empty()
        )
    })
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

fn extract_data_plate_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    dim: DimId,
    family: DistFamily,
) -> Option<(VarId, &Support)> {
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
        .find(|v| {
            v.id == vid
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
                && v.ty.dims == [dim]
                && hmm_obs_dtype_compatible(family, v.ty.dtype)
        })
        .map(|v| (v.id, &v.ty.support))
}

fn extract_per_time_data_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    dim: DimId,
) -> Option<VarId> {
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
        .any(|v| {
            v.id == vid
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
                && matches!(v.ty.dtype, Dtype::Int | Dtype::Real)
                && v.ty.dims == [dim]
        })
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
                    PotentialRole::FlatPrior { target: v } | PotentialRole::Prior { target: v, .. }
                        if *v == target
                )
                || matches!(
                    role,
                    PotentialRole::Observed {
                        is_missing,
                        value,
                    } if is_missing.is_some_and(|miss| expr_uses_var(d, miss, target))
                        || value.is_some_and(|val| expr_uses_var(d, val, target))
                )
        }
    }
}

fn dim_name(d: &Density<Constrained>, dim: DimId) -> String {
    d.dims
        .iter()
        .find(|decl| decl.id == dim)
        .map_or_else(|| format!("dim_{}", dim.0), |decl| decl.name.clone())
}

fn var_name(d: &Density<Constrained>, vid: VarId) -> String {
    d.state_vars
        .iter()
        .chain(&d.data_vars)
        .chain(&d.deterministic_vars)
        .find(|v| v.id == vid)
        .map_or_else(|| format!("var_{}", vid.0), |v| v.name.clone())
}

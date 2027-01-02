//! Untrusted Pass 4 dynamic conditionally Gaussian block discovery and certificate-emitting
//! elimination (`Numenomics/pudding#153`, `Cascade.Transforms.DynamicBlock` +
//! `Cascade.Transforms.TakahashiSelectedInverse`).
//!
//! Matches coupled, crossed, grouped, or heteroscedastic conditionally Gaussian 1D plate blocks
//! `x | θ ~ N(Q(θ)^{-1} b(θ), Q(θ)^{-1})` whose precision
//! `Q(θ) = P(θ) + ∑_g A_g(θ)^T G_g(θ) A_g(θ)` depends dynamically on kept hyperparameters `θ`,
//! including:
//! - Multi-plate crossed / hierarchical models with dynamic scale multipliers
//!   (e.g. `r2d2m2_multilevel`: `z_beta[K]`, `z_g1[J1]`, `z_g2[J2]` scaled by `λ(σ, R², φ)`).
//! - Dynamic heteroscedastic hierarchical models where kept parameters `θ` (e.g. latent scale
//!   factor `η[g]`) control `obs_sd(θ) = exp(η[g[i]])` while conditionally Gaussian location
//!   latents `α[g]` enter linearly into the observation mean (`gdsem_heteroscedastic`).
//! - Strictly fail-closed on any latent-to-scale coupling (`obs_sd` referencing an eliminated
//!   latent), non-linear latent dependence, modified likelihood, or non-positive scale.

#![forbid(unsafe_code)]

use crate::logquad::{collect_expr_vars, expr_uses_var, factor_uses_var, support_bounds_use_var};
pub use numenomics_cert::RULE_DYNAMIC_BLOCK_MARGINAL;
use numenomics_cert::{
    CertError, CertWitness, DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior,
    DynamicBlockObsWitness, DynamicBlockTermAccess, DynamicBlockVarWitness, DynamicBlockWitness,
    KERNEL_DYNAMIC_BLOCK_MARGINAL, KERNEL_DYNAMIC_BLOCK_RECONSTRUCT, RewriteCertificate,
    THEOREM_DYNAMIC_BLOCK_MARGINAL, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DensityKernel, DimId, DimKind,
    DistFamily, DistModifier, Dtype, Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind,
    FactorRole, Kernel, KernelId, KernelKind, LinOp, Literal, MapOp, PotentialRole, Rewrite,
    RuleId, Size, SourceSpan, Stage, Support, VarId,
};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum total static observation count admitted on the unhoisted `O(N)` dynamic assembly path.
const MAX_UNHOISTED_DYNAMIC_OBS: usize = 200;

/// Maximum static `MatVecDot` block dimension `K` admitted for dense HSGP / Horseshoe / mixed
/// regression marginalization (`M <= 128`, routed to Woodbury when `N < P` and blocked `faer`
/// Cholesky when `P <= N`).
const MAX_STATIC_MATVEC_DIM: usize = 128;

/// One eliminated conditionally Gaussian 1D plate latent variable in [`DynamicBlockElimination`].
#[derive(Debug, Clone)]
pub struct DynamicBlockElimVar {
    /// Original user-facing variable name (e.g. `"z_beta"`, `"z_g1"`, `"alpha"`).
    pub name: String,
    /// Eliminated variable ID.
    pub var_id: VarId,
    /// Plate dimension ID (`x: real[plate_dim]`).
    pub plate_dim: DimId,
    /// Plate dimension name.
    pub plate_dim_name: String,
    /// Prior factor ID in `pre`.
    pub prior_factor_id: FactorId,
    /// Prior mean expression `mu(θ)`.
    pub prior_mean: ExprId,
    /// Prior standard deviation expression `tau(θ)`.
    pub prior_sd: ExprId,
    /// `true` iff prior is `normal(0, 1)`.
    pub is_non_centered: bool,
    /// Optional first-order linear-Gaussian Markov prior on a `DimKind::Seq` plate
    /// (tridiagonal precision `P(θ) = B^T W(θ) B`).
    pub markov_prior: Option<DynamicBlockMarkovPrior>,
}

/// One linear term inside [`DynamicBlockElimObs`].
#[derive(Debug, Clone)]
pub struct DynamicBlockElimTerm {
    /// Index into [`DynamicBlockElimination::vars`].
    pub var_idx: usize,
    /// Access pattern (`DirectPlate`, `IndexedMap`, or `MatVecDot`).
    pub access: DynamicBlockTermAccess,
    /// Optional scalar or per-observation dynamic scale expression.
    pub scale: Option<ExprId>,
    /// When `true`, term enters with a minus sign.
    pub negate: bool,
}

/// One absorbed Gaussian observation factor in [`DynamicBlockElimination`].
#[derive(Debug, Clone)]
pub struct DynamicBlockElimObs {
    /// Factor ID in `pre`.
    pub factor_id: FactorId,
    /// Observation plate dimension ID.
    pub obs_dim: DimId,
    /// Observation plate dimension name.
    pub obs_dim_name: String,
    /// Observed response data variable ID.
    pub obs_var: VarId,
    /// Observed response data variable name.
    pub obs_var_name: String,
    /// Observation standard deviation expression `sigma(θ)` (free of eliminated vars, positive).
    pub obs_sd: ExprId,
    /// Optional additive offset expression `c(θ)` (free of eliminated vars).
    pub offset: Option<ExprId>,
    /// Additive linear terms in the eliminated variables.
    pub terms: Vec<DynamicBlockElimTerm>,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    pub missing_mask: Option<ExprId>,
}

/// Discovered and certified Pass 4 dynamic sparse Gaussian block elimination record.
#[derive(Debug, Clone)]
pub struct DynamicBlockElimination {
    /// Eliminated conditionally Gaussian variables (in deterministic `state_vars` order).
    pub vars: Vec<DynamicBlockElimVar>,
    /// Absorbed Gaussian observation factors.
    pub obs_factors: Vec<DynamicBlockElimObs>,
    /// Pruned deterministic variables depending solely on `vars`.
    pub pruned_det_vars: Vec<VarId>,
    /// Replacement marginal factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Verified rewrite certificate (`CertWitness::DynamicBlock`).
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

struct ParsedMarkovPrior {
    init_mean: Option<ExprId>,
    init_mean_leaves: Vec<(bool, ExprId)>,
    step_drift_leaves: Vec<(bool, ExprId)>,
    step_coef: Option<ExprId>,
    negate_coef: bool,
    init_sd: Option<ExprId>,
    init_factor_id: Option<FactorId>,
    init_span: Option<SourceSpan>,
    flat_prior_factor_id: Option<FactorId>,
}

struct CandVarInfo {
    var_id: VarId,
    name: String,
    plate_dim: DimId,
    prior_factor_id: FactorId,
    prior_span: SourceSpan,
    prior_mean: ExprId,
    prior_sd: ExprId,
    is_non_centered: bool,
    markov_prior: Option<ParsedMarkovPrior>,
}

struct ParsedObsFactor {
    factor_id: FactorId,
    span: SourceSpan,
    obs_dim: DimId,
    obs_var: VarId,
    obs_sd: ExprId,
    offset_leaves: Vec<(bool, ExprId)>,
    terms: Vec<ParsedLinearTerm>,
    missing_mask: Option<ExprId>,
}

struct ParsedLinearTerm {
    var_id: VarId,
    access: DynamicBlockTermAccess,
    scale: Option<ExprId>,
    negate: bool,
}

/// Attempts Pass 4 dynamic sparse Gaussian block elimination on `pre`.
///
/// Emits a [`RewriteCertificate`] under [`THEOREM_DYNAMIC_BLOCK_MARGINAL`] and immediately
/// replays it through [`verify_certificate`] before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] only on unrecoverable internal errors; uncertifiable candidates decline
/// cleanly (`Ok(None)`).
pub fn eliminate_dynamic_block(
    pre: &Density<Constrained>,
) -> Result<Option<DynamicBlockElimination>, CertError> {
    let mut declines = Vec::new();
    eliminate_dynamic_block_with_declines(pre, &mut declines)
}

/// Same as [`eliminate_dynamic_block`], additionally recording an explicit `Refused` Pass 4
/// [`Decision`] if certificate verification declines a structurally matched candidate.
pub(crate) fn eliminate_dynamic_block_with_declines(
    pre: &Density<Constrained>,
    declines: &mut Vec<Decision>,
) -> Result<Option<DynamicBlockElimination>, CertError> {
    eliminate_dynamic_block_with_options(pre, declines, true)
}

#[allow(clippy::too_many_lines, clippy::unnecessary_wraps)]
pub(crate) fn eliminate_dynamic_block_with_options(
    pre: &Density<Constrained>,
    declines: &mut Vec<Decision>,
    allow_markov: bool,
) -> Result<Option<DynamicBlockElimination>, CertError> {
    // 1. Collect all candidate 1D unconstrained Real state vars with unmodified Latent Normal priors.
    let mut cands: Vec<CandVarInfo> = Vec::new();
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];
        if support_bounds_use_var(pre, var.id) {
            continue;
        }
        let (prior_factor_id, prior_span, prior_mean, prior_sd, markov_prior) =
            if let Some((prior_factor, prior_mean, prior_sd)) =
                find_latent_normal_prior(pre, var.id, plate_dim)
            {
                if !is_strictly_positive_dynamic(pre, prior_sd, 0) {
                    continue;
                }
                if expr_uses_var(pre, prior_sd, var.id) {
                    continue;
                }
                let markov_prior = if expr_uses_var(pre, prior_mean, var.id) {
                    if !allow_markov {
                        continue;
                    }
                    let is_seq = pre
                        .dims
                        .iter()
                        .any(|d| d.id == plate_dim && d.kind == DimKind::Seq);
                    if !is_seq {
                        continue;
                    }
                    let Some(mp) = parse_markov_prior_mean(pre, var.id, plate_dim, prior_mean)
                    else {
                        continue;
                    };
                    Some(mp)
                } else {
                    None
                };
                (
                    prior_factor.id,
                    prior_factor.span,
                    prior_mean,
                    prior_sd,
                    markov_prior,
                )
            } else {
                if !allow_markov {
                    continue;
                }
                let is_seq = pre
                    .dims
                    .iter()
                    .any(|d| d.id == plate_dim && d.kind == DimKind::Seq);
                if !is_seq {
                    continue;
                }
                let Some((prior_factor, prior_mean, prior_sd, mp)) =
                    find_markov_potential_prior(pre, var.id, plate_dim)
                else {
                    continue;
                };
                (
                    prior_factor.id,
                    prior_factor.span,
                    prior_mean,
                    prior_sd,
                    Some(mp),
                )
            };
        let is_non_centered = markov_prior.is_none()
            && is_const_real(pre, prior_mean, 0.0)
            && is_const_real(pre, prior_sd, 1.0);
        cands.push(CandVarInfo {
            var_id: var.id,
            name: var.name.clone(),
            plate_dim,
            prior_factor_id,
            prior_span,
            prior_mean,
            prior_sd,
            is_non_centered,
            markov_prior,
        });
    }
    if cands.is_empty() {
        return Ok(None);
    }

    // 2. Fixed-point pruning: remove any candidate whose prior, observation scale, other factor,
    //    or nonlinear observation mean violates `DynamicBlock` soundness.
    let mut active: BTreeSet<VarId> = cands.iter().map(|c| c.var_id).collect();
    let cand_by_id: BTreeMap<VarId, usize> = cands
        .iter()
        .enumerate()
        .map(|(i, c)| (c.var_id, i))
        .collect();

    loop {
        let mut to_remove: BTreeSet<VarId> = BTreeSet::new();
        let active_vec: Vec<VarId> = active.iter().copied().collect();
        let pruned_dets = collect_dependent_det_vars(pre, &active_vec);

        // Rule A: No active var may appear in another active var's prior_mean or prior_sd,
        // and for a first-order Markov prior `x[t] ~ normal(select(t == 0, mu0, drift + phi * x[t - 1]), sd)`
        // all hyperparameters (`mu0`, `drift`, `phi`, `sd`) must be free of every active var.
        // Mirror Rule B1: when another active var `other` feeds `vid`'s prior hyperparameters,
        // prune `other` (keeping it as a hyperparameter) so `vid` can still collapse.
        for &vid in &active {
            let c = &cands[cand_by_id[&vid]];
            for &other in &active {
                if expr_uses_var(pre, c.prior_sd, other) {
                    to_remove.insert(other);
                    continue;
                }
                match &c.markov_prior {
                    None => {
                        if expr_uses_var(pre, c.prior_mean, other) {
                            to_remove.insert(other);
                        }
                    }
                    Some(mp) => {
                        let bad_hyper = mp.init_mean.is_some_and(|e| expr_uses_var(pre, e, other))
                            || mp
                                .init_mean_leaves
                                .iter()
                                .any(|&(_, e)| expr_uses_var(pre, e, other))
                            || mp.init_sd.is_some_and(|e| expr_uses_var(pre, e, other))
                            || mp.step_coef.is_some_and(|e| expr_uses_var(pre, e, other))
                            || mp
                                .step_drift_leaves
                                .iter()
                                .any(|&(_, e)| expr_uses_var(pre, e, other));
                        let cross_var_prior =
                            other != vid && expr_uses_var(pre, c.prior_mean, other);
                        if bad_hyper || cross_var_prior {
                            to_remove.insert(other);
                        }
                    }
                }
            }
        }

        // Rule B: Every factor touching any active var (besides its own prior) must be a
        // 1D Observed Normal (unmodified or single Stage::Data `| mi(mask)`) with Stage::Data
        // obs_var, strictly positive obs_sd free of all active vars, and purely linear mean in
        // active vars.
        let mut active_prior_fids: BTreeSet<FactorId> = BTreeSet::new();
        for &vid in &active {
            let c = &cands[cand_by_id[&vid]];
            active_prior_fids.insert(c.prior_factor_id);
            if let Some(mp) = &c.markov_prior {
                if let Some(init_fid) = mp.init_factor_id {
                    active_prior_fids.insert(init_fid);
                }
                if let Some(flat_fid) = mp.flat_prior_factor_id {
                    active_prior_fids.insert(flat_fid);
                }
            }
        }

        for factor in &pre.factors {
            if active_prior_fids.contains(&factor.id) {
                continue;
            }
            let touched: Vec<VarId> = active
                .iter()
                .copied()
                .filter(|&vid| factor_uses_var(pre, factor, vid))
                .collect();
            if touched.is_empty() {
                continue;
            }
            // Rule B1 (GDSEM latent-to-scale pruning): if this is an Observed Normal (unmodified
            // or `| mi(...)`) whose `obs_sd` references some active var(s) (e.g. a latent scale
            // factor `eta_s`), prune ONLY those scale-feeding vars from `active` so conditionally
            // Gaussian location latents (e.g. `alpha`, `gamma`) in the same observation survive!
            if (factor.modifier.is_none()
                || matches!(factor.modifier, Some(DistModifier::Mi { .. })))
                && let FactorKind::Dist {
                    family: DistFamily::Normal,
                    args,
                    role: FactorRole::Observed,
                    ..
                } = &factor.kind
                && args.len() == 2
            {
                let sd_leakers: Vec<VarId> = active
                    .iter()
                    .copied()
                    .filter(|&vid| expr_uses_var(pre, args[1], vid))
                    .collect();
                if !sd_leakers.is_empty() {
                    for vid in sd_leakers {
                        to_remove.insert(vid);
                    }
                    continue;
                }
            }
            if parse_obs_factor(pre, factor, &active, &cands, &cand_by_id, &pruned_dets).is_none() {
                for vid in touched {
                    to_remove.insert(vid);
                }
            }
        }

        if to_remove.is_empty() {
            break;
        }
        for vid in to_remove {
            active.remove(&vid);
        }
        if active.is_empty() {
            return Ok(None);
        }
    }

    // 3. Parse all absorbed Observed Normal factors touching `active` and find connected components.
    let active_vec: Vec<VarId> = active.iter().copied().collect();
    let all_pruned_dets = collect_dependent_det_vars(pre, &active_vec);
    let mut active_prior_fids: BTreeSet<FactorId> = BTreeSet::new();
    for &vid in &active {
        let c = &cands[cand_by_id[&vid]];
        active_prior_fids.insert(c.prior_factor_id);
        if let Some(mp) = &c.markov_prior {
            if let Some(init_fid) = mp.init_factor_id {
                active_prior_fids.insert(init_fid);
            }
            if let Some(flat_fid) = mp.flat_prior_factor_id {
                active_prior_fids.insert(flat_fid);
            }
        }
    }

    let mut parsed_obs: Vec<ParsedObsFactor> = Vec::new();
    for factor in &pre.factors {
        if active_prior_fids.contains(&factor.id) {
            continue;
        }
        let touches_active = active.iter().any(|&vid| factor_uses_var(pre, factor, vid));
        if !touches_active {
            continue;
        }
        let Some(p) = parse_obs_factor(pre, factor, &active, &cands, &cand_by_id, &all_pruned_dets)
        else {
            return Ok(None);
        };
        if !p.terms.is_empty() {
            parsed_obs.push(p);
        }
    }
    if parsed_obs.is_empty() {
        return Ok(None);
    }

    // Pick the first active variable that appears in at least one observation and grow its
    // connected component across shared observation factors.
    let seed_var = parsed_obs[0].terms[0].var_id;
    let mut comp_vars: BTreeSet<VarId> = BTreeSet::new();
    comp_vars.insert(seed_var);
    loop {
        let prev_len = comp_vars.len();
        for obs in &parsed_obs {
            if obs.terms.iter().any(|t| comp_vars.contains(&t.var_id)) {
                for t in &obs.terms {
                    comp_vars.insert(t.var_id);
                }
            }
        }
        if comp_vars.len() == prev_len {
            break;
        }
    }

    // Order component vars deterministically in `pre.state_vars` order.
    let comp_var_ids: Vec<VarId> = pre
        .state_vars
        .iter()
        .filter(|v| comp_vars.contains(&v.id))
        .map(|v| v.id)
        .collect();
    let var_to_idx: BTreeMap<VarId, usize> = comp_var_ids
        .iter()
        .enumerate()
        .map(|(i, &vid)| (vid, i))
        .collect();

    let comp_obs: Vec<ParsedObsFactor> = parsed_obs
        .into_iter()
        .filter(|o| o.terms.iter().any(|t| comp_vars.contains(&t.var_id)))
        .collect();
    if comp_obs.is_empty() {
        return Ok(None);
    }

    // Only claim blocks with genuinely dynamic parameter-dependent precision/design structure
    // (`DynamicBlock.lean`: dynamic `P(θ)`, tridiagonal Markov SSM prior `P(θ) = B^T W(θ) B`,
    // dynamic design/loading multiplier `A_g(θ)`, or dynamic heteroscedastic observation
    // precision `G_g(θ)`). Static data-only designs with scalar homoscedastic `sigma` (such as
    // `diamonds` or static `sparse_crossed`) remain available to native `ModelGraph` Schur /
    // `LinearGaussian` hoisting.
    let is_dynamic = comp_var_ids.iter().any(|&vid| {
        let c = &cands[cand_by_id[&vid]];
        c.markov_prior.is_some()
            || (expr_has_plate_index(pre, c.prior_sd, c.plate_dim, 0)
                && expr_uses_any_state_var(pre, c.prior_sd))
    }) || comp_obs.iter().any(|o| {
        (expr_has_plate_index(pre, o.obs_sd, o.obs_dim, 0)
            && expr_uses_any_state_var(pre, o.obs_sd))
            || o.terms.iter().any(|t| {
                t.scale.is_some_and(|s| expr_uses_any_state_var(pre, s))
                    || matches!(
                        t.access,
                        DynamicBlockTermAccess::MatVecDot {
                            per_coord_scale: Some(pcs),
                            ..
                        } if expr_uses_any_state_var(pre, pcs)
                    )
            })
    });
    if !is_dynamic {
        return Ok(None);
    }

    // Helper for recording explicit `DecisionStatus::Refused` diagnostics when the unified cost
    // gate declines a dynamic block candidate.
    let make_refusal_spans = || -> Vec<SourceSpan> {
        let mut s = Vec::with_capacity(comp_var_ids.len() + comp_obs.len());
        for &vid in &comp_var_ids {
            s.push(cands[cand_by_id[&vid]].prior_span);
        }
        for o in &comp_obs {
            s.push(o.span);
        }
        s
    };
    let candidate_var_names = || -> String {
        comp_var_ids
            .iter()
            .map(|vid| cands[cand_by_id[vid]].name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };

    // Principled Unified Cost Gate (B4):
    //
    // Rule A (Hoist-only by default for large/unknown `N`):
    // Check whether EVERY observation factor qualifies for `O(1)` global hoisting or `O(G)`
    // single-group hoisting (disjoint latent variables in the row, `obs_dim`-invariant `offset`
    // and `term.scale`, and `obs_sd` either `obs_dim`-invariant or depending on `obs_dim`
    // exclusively through one `Index(G)[obs_dim]` data map).
    // If ANY observation factor falls back to the unhoisted `O(N)` per-observation assembly path,
    // ONLY admit if:
    //   - it has no `MatVecDot` term (no `O(N * K^2)` unhoisted assembly), AND
    //   - every unhoisted observation factor's `obs_dim` has `Size::Static(n)` with total
    //     unhoisted `N <= MAX_UNHOISTED_DYNAMIC_OBS` (200).
    let mut total_unhoisted_n: usize = 0;
    for o in &comp_obs {
        let mut seen_vars: BTreeSet<VarId> = BTreeSet::new();
        let terms_disjoint_vars = o.terms.iter().all(|t| seen_vars.insert(t.var_id));
        let obs_sd_varies = expr_has_plate_index(pre, o.obs_sd, o.obs_dim, 0);
        let offset_varies = o
            .offset_leaves
            .iter()
            .any(|&(_, e)| expr_has_plate_index(pre, e, o.obs_dim, 0));
        let scale_varies = o.terms.iter().any(|t| {
            t.scale
                .is_some_and(|s| expr_has_plate_index(pre, s, o.obs_dim, 0))
        });
        let global_hoistable =
            terms_disjoint_vars && !obs_sd_varies && !offset_varies && !scale_varies;
        let group_hoistable = terms_disjoint_vars
            && !offset_varies
            && !scale_varies
            && extract_sole_obs_group_index_var(pre, o.obs_sd, o.obs_dim).is_some();

        if !global_hoistable && !group_hoistable {
            let has_matvec = o
                .terms
                .iter()
                .any(|t| matches!(t.access, DynamicBlockTermAccess::MatVecDot { .. }));
            if has_matvec {
                declines.push(Decision {
                    pass: 4,
                    rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
                    status: DecisionStatus::Refused,
                    reason: format!(
                        "[{}]: unhoisted O(N * K^2) MatVecDot observation factor rejected by cost gate",
                        candidate_var_names()
                    ),
                    spans: make_refusal_spans(),
                    predicted_cost: None,
                });
                return Ok(None);
            }
            let obs_static_n =
                pre.dims
                    .iter()
                    .find(|d| d.id == o.obs_dim)
                    .and_then(|d| match d.size {
                        Size::Static(n) => Some(n),
                        Size::Dynamic(_) => None,
                    });
            if let Some(n) = obs_static_n {
                total_unhoisted_n = total_unhoisted_n.saturating_add(n);
                if total_unhoisted_n > MAX_UNHOISTED_DYNAMIC_OBS {
                    declines.push(Decision {
                        pass: 4,
                        rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
                        status: DecisionStatus::Refused,
                        reason: format!(
                            "[{}]: unhoisted O(N) observation count N = {total_unhoisted_n} exceeds cost gate (<= {MAX_UNHOISTED_DYNAMIC_OBS})",
                            candidate_var_names()
                        ),
                        spans: make_refusal_spans(),
                        predicted_cost: None,
                    });
                    return Ok(None);
                }
            } else {
                declines.push(Decision {
                    pass: 4,
                    rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
                    status: DecisionStatus::Refused,
                    reason: format!(
                        "[{}]: unhoisted O(N) observation factor has dynamic/unknown N (cost gate requires global/group hoisting or static N <= {MAX_UNHOISTED_DYNAMIC_OBS})",
                        candidate_var_names()
                    ),
                    spans: make_refusal_spans(),
                    predicted_cost: None,
                });
                return Ok(None);
            }
        }
    }

    // Rule B (Dense `MatVecDot` block-dimension cap):
    // Dense `X^T X` coupling across `K` columns incurs `O(K^2)` hoisted IR nodes and a dense
    // Cholesky per gradient step (or `O(N^3)` Woodbury dual Cholesky when `N < K`). Strictly
    // require `Size::Static(k)` with `k <= MAX_STATIC_MATVEC_DIM` (128) for any `MatVecDot`
    // term so HSGP (`M = 16..128`) and `P >> N` Horseshoe collapse cleanly while dynamic/huge
    // `K` blocks remain bounded.
    let matvec_var_ids: BTreeSet<VarId> = comp_obs
        .iter()
        .flat_map(|o| o.terms.iter())
        .filter(|t| matches!(t.access, DynamicBlockTermAccess::MatVecDot { .. }))
        .map(|t| t.var_id)
        .collect();
    if !matvec_var_ids.is_empty() {
        for o in &comp_obs {
            for t in &o.terms {
                if matches!(t.access, DynamicBlockTermAccess::MatVecDot { .. }) {
                    let c = &cands[cand_by_id[&t.var_id]];
                    let k_size = pre
                        .dims
                        .iter()
                        .find(|d| d.id == c.plate_dim)
                        .map(|d| &d.size);
                    match k_size {
                        Some(Size::Static(k)) if *k <= MAX_STATIC_MATVEC_DIM => {}
                        Some(Size::Static(k)) => {
                            declines.push(Decision {
                                pass: 4,
                                rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
                                status: DecisionStatus::Refused,
                                reason: format!(
                                    "[{}]: dense MatVecDot block dimension K = {k} exceeds cost gate (<= {MAX_STATIC_MATVEC_DIM})",
                                    candidate_var_names()
                                ),
                                spans: make_refusal_spans(),
                                predicted_cost: None,
                            });
                            return Ok(None);
                        }
                        _ => {
                            declines.push(Decision {
                                pass: 4,
                                rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
                                status: DecisionStatus::Refused,
                                reason: format!(
                                    "[{}]: dense MatVecDot with dynamic/unknown K declined by cost gate (requires static K <= {MAX_STATIC_MATVEC_DIM})",
                                    candidate_var_names()
                                ),
                                spans: make_refusal_spans(),
                                predicted_cost: None,
                            });
                            return Ok(None);
                        }
                    }
                }
            }
        }
    }

    // Collect deterministic vars pruned strictly for this component.
    let comp_pruned_dets = collect_dependent_det_vars(pre, &comp_var_ids);
    let comp_pruned_det_vec: Vec<VarId> = pre
        .deterministic_vars
        .iter()
        .filter(|dv| comp_pruned_dets.contains(&dv.id))
        .map(|dv| dv.id)
        .collect();

    // 4. Construct `post: Density<Constrained>` and emit `DynamicBlockWitness`.
    let mut post = pre.clone();
    post.state_vars.retain(|v| !comp_vars.contains(&v.id));
    post.deterministic_vars
        .retain(|v| !comp_pruned_dets.contains(&v.id));

    let mut eliminated_fids: BTreeSet<FactorId> = BTreeSet::new();
    for &vid in &comp_var_ids {
        let c = &cands[cand_by_id[&vid]];
        eliminated_fids.insert(c.prior_factor_id);
        if let Some(mp) = &c.markov_prior {
            if let Some(init_fid) = mp.init_factor_id {
                eliminated_fids.insert(init_fid);
            }
            if let Some(flat_fid) = mp.flat_prior_factor_id {
                eliminated_fids.insert(flat_fid);
            }
        }
    }
    for obs in &comp_obs {
        eliminated_fids.insert(obs.factor_id);
    }
    post.factors.retain(|f| !eliminated_fids.contains(&f.id));

    #[allow(clippy::cast_possible_truncation)]
    let marginal_factor_id = FactorId(
        pre.factors
            .iter()
            .map(|f| f.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );

    let mut span = cands[cand_by_id[&comp_var_ids[0]]].prior_span;
    let mut spans = Vec::with_capacity(comp_var_ids.len() + comp_obs.len());
    let mut scope = Vec::new();
    let mut call_args = Vec::new();
    let mut witness_vars = Vec::with_capacity(comp_var_ids.len());
    let mut wrapper_vars = Vec::with_capacity(comp_var_ids.len());

    for &vid in &comp_var_ids {
        let c = &cands[cand_by_id[&vid]];
        span = span.merge(c.prior_span);
        spans.push(c.prior_span);
        let markov_prior = if let Some(mp) = &c.markov_prior {
            if let Some(init_sp) = mp.init_span {
                span = span.merge(init_sp);
                spans.push(init_sp);
            }
            let init_mean = match mp.init_mean {
                Some(e) => e,
                None => build_offset_expr(&mut post, &mp.init_mean_leaves, c.prior_span)
                    .unwrap_or_else(|| {
                        post.exprs.push(
                            ExprKind::Atom {
                                atom: Atom::Const(Literal::Real(0.0)),
                                dims: Vec::new(),
                            },
                            c.prior_span,
                        )
                    }),
            };
            let step_drift = build_offset_expr(&mut post, &mp.step_drift_leaves, c.prior_span);
            collect_expr_vars(&post, init_mean, &mut scope);
            call_args.push(init_mean);
            if let Some(drift) = step_drift {
                collect_expr_vars(&post, drift, &mut scope);
                call_args.push(drift);
            }
            if let Some(coef) = mp.step_coef {
                collect_expr_vars(pre, coef, &mut scope);
                call_args.push(coef);
            }
            collect_expr_vars(pre, c.prior_sd, &mut scope);
            call_args.push(c.prior_sd);
            if let Some(sd0) = mp.init_sd {
                collect_expr_vars(pre, sd0, &mut scope);
                call_args.push(sd0);
            }
            Some(DynamicBlockMarkovPrior {
                init_mean,
                step_drift,
                step_coef: mp.step_coef,
                negate_coef: mp.negate_coef,
                init_sd: mp.init_sd,
                init_factor_id: mp.init_factor_id,
                flat_prior_factor_id: mp.flat_prior_factor_id,
            })
        } else {
            collect_expr_vars(pre, c.prior_mean, &mut scope);
            collect_expr_vars(pre, c.prior_sd, &mut scope);
            call_args.push(c.prior_mean);
            call_args.push(c.prior_sd);
            None
        };

        let plate_dim_name = pre
            .dims
            .iter()
            .find(|d| d.id == c.plate_dim)
            .map_or_else(|| format!("dim_{}", c.plate_dim.0), |d| d.name.clone());

        witness_vars.push(DynamicBlockVarWitness {
            var_id: c.var_id,
            plate_dim: Some(c.plate_dim),
            prior_factor_id: c.prior_factor_id,
            prior_mean: c.prior_mean,
            prior_sd: c.prior_sd,
            is_non_centered: c.is_non_centered,
            markov_prior: markov_prior.clone(),
        });
        wrapper_vars.push(DynamicBlockElimVar {
            name: c.name.clone(),
            var_id: c.var_id,
            plate_dim: c.plate_dim,
            plate_dim_name,
            prior_factor_id: c.prior_factor_id,
            prior_mean: c.prior_mean,
            prior_sd: c.prior_sd,
            is_non_centered: c.is_non_centered,
            markov_prior,
        });
    }

    let mut witness_obs = Vec::with_capacity(comp_obs.len());
    let mut wrapper_obs = Vec::with_capacity(comp_obs.len());

    for obs in &comp_obs {
        span = span.merge(obs.span);
        spans.push(obs.span);
        if let Some(mask) = obs.missing_mask {
            collect_expr_vars(pre, mask, &mut scope);
            call_args.push(mask);
        }
        let offset = build_offset_expr(&mut post, &obs.offset_leaves, obs.span);
        if let Some(off) = offset {
            collect_expr_vars(&post, off, &mut scope);
            call_args.push(off);
        }
        collect_expr_vars(pre, obs.obs_sd, &mut scope);
        call_args.push(obs.obs_sd);
        let obs_var_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs.obs_var),
                dims: Vec::new(),
            },
            obs.span,
        );
        call_args.push(obs_var_ref);

        let mut w_terms = Vec::with_capacity(obs.terms.len());
        let mut e_terms = Vec::with_capacity(obs.terms.len());
        for t in &obs.terms {
            let var_idx = var_to_idx[&t.var_id];
            if let Some(s) = t.scale {
                collect_expr_vars(pre, s, &mut scope);
                call_args.push(s);
            }
            if let DynamicBlockTermAccess::MatVecDot {
                per_coord_scale: Some(pcs),
                ..
            } = t.access
            {
                collect_expr_vars(pre, pcs, &mut scope);
                call_args.push(pcs);
            }
            w_terms.push(DynamicBlockLinearTermWitness {
                var_idx,
                access: t.access.clone(),
                scale: t.scale,
                negate: t.negate,
            });
            e_terms.push(DynamicBlockElimTerm {
                var_idx,
                access: t.access.clone(),
                scale: t.scale,
                negate: t.negate,
            });
        }

        let obs_dim_name = pre
            .dims
            .iter()
            .find(|d| d.id == obs.obs_dim)
            .map_or_else(|| format!("dim_{}", obs.obs_dim.0), |d| d.name.clone());
        let obs_var_name = pre
            .data_vars
            .iter()
            .find(|v| v.id == obs.obs_var)
            .map_or_else(|| format!("data_{}", obs.obs_var.0), |v| v.name.clone());

        witness_obs.push(DynamicBlockObsWitness {
            factor_id: obs.factor_id,
            obs_dim: Some(obs.obs_dim),
            obs_var: obs.obs_var,
            obs_sd: obs.obs_sd,
            offset,
            terms: w_terms,
            missing_mask: obs.missing_mask,
        });
        wrapper_obs.push(DynamicBlockElimObs {
            factor_id: obs.factor_id,
            obs_dim: obs.obs_dim,
            obs_dim_name,
            obs_var: obs.obs_var,
            obs_var_name,
            obs_sd: obs.obs_sd,
            offset,
            terms: e_terms,
            missing_mask: obs.missing_mask,
        });
    }

    scope.retain(|vid| !comp_vars.contains(vid) && !comp_pruned_dets.contains(vid));
    scope.sort_unstable();
    scope.dedup();

    let marg_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_DYNAMIC_BLOCK_MARGINAL.to_owned()),
            args: call_args.clone(),
        },
        span,
    );
    let reconstruct_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_DYNAMIC_BLOCK_RECONSTRUCT.to_owned()),
            args: call_args,
        },
        span,
    );

    post.factors.push(Factor {
        id: marginal_factor_id,
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: marg_expr,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span,
    });

    let witness = DynamicBlockWitness {
        eliminated_vars: witness_vars,
        obs_factors: witness_obs,
        pruned_det_vars: comp_pruned_det_vec.clone(),
        marginal_factor_id,
        reconstruct_expr,
    };

    let certificate = RewriteCertificate::seal(
        RULE_DYNAMIC_BLOCK_MARGINAL,
        THEOREM_DYNAMIC_BLOCK_MARGINAL,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::DynamicBlock(witness),
    );
    // Fail-closed: if the trusted verifier declines this candidate, record an explicit `Refused`
    // Pass 4 decision and decline cleanly rather than aborting `compile_plan`.
    if let Err(err) = verify_certificate(pre, &post, &certificate) {
        let var_names = wrapper_vars
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        declines.push(Decision {
            pass: 4,
            rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
            status: DecisionStatus::Refused,
            reason: format!("[{var_names}]: declined by certificate verifier ({err})"),
            spans,
            predicted_cost: None,
        });
        return Ok(None);
    }

    let var_names = wrapper_vars
        .iter()
        .map(|v| v.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    let reconstruct = Kernel::new(KernelKind::GaussianConditional {
        eliminated: comp_var_ids,
        precision: LinOp::Diag {
            dim: wrapper_vars[0].plate_dim,
            diag: reconstruct_expr,
        },
        linear: reconstruct_expr,
    });

    let rewrite = Rewrite {
        rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
        post,
        evidence: Evidence::Proved {
            theorem: THEOREM_DYNAMIC_BLOCK_MARGINAL.to_owned(),
            witness_hash: certificate.digest,
        },
        reconstruct,
        explain: Decision {
            pass: 4,
            rule: RuleId::new(RULE_DYNAMIC_BLOCK_MARGINAL),
            status: DecisionStatus::Fired,
            reason: format!(
                "eliminated dynamic sparse Gaussian block [{var_names}] ({} obs factor(s), Takahashi selected-inverse VJP)",
                wrapper_obs.len()
            ),
            spans,
            predicted_cost: None,
        },
    };

    Ok(Some(DynamicBlockElimination {
        vars: wrapper_vars,
        obs_factors: wrapper_obs,
        pruned_det_vars: comp_pruned_det_vec,
        marginal_factor_id,
        certificate,
        rewrite,
    }))
}

fn find_latent_normal_prior(
    d: &Density<Constrained>,
    var_id: VarId,
    plate_dim: DimId,
) -> Option<(&Factor, ExprId, ExprId)> {
    let mut found = None;
    for factor in &d.factors {
        if let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
            && factor.modifier.is_none()
            && factor.plates.as_slice() == [plate_dim]
            && args.len() == 2
            && is_plate_gather(d, *value, var_id, plate_dim)
        {
            if found.is_some() {
                return None;
            }
            found = Some((factor, args[0], args[1]));
        }
    }
    found
}

fn is_plate_gather(d: &Density<Constrained>, expr: ExprId, var_id: VarId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Gather { source, index, .. })
            if is_direct_var_ref(d, *source, var_id)
                && matches!(
                    d.exprs.get(*index).map(|n| &n.kind),
                    Some(ExprKind::Atom {
                        atom: Atom::PlateIndex(pdim),
                        ..
                    }) if *pdim == dim
                )
    )
}

fn is_direct_var_ref(d: &Density<Constrained>, expr: ExprId, var_id: VarId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == var_id
    )
}

fn is_const_real(d: &Density<Constrained>, expr: ExprId, expected: f64) -> bool {
    d.exprs.get(expr).is_some_and(|node| match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } => dims.is_empty() && v.to_bits() == expected.to_bits(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        } => {
            dims.is_empty()
                && i32::try_from(*v).is_ok_and(|iv| f64::from(iv).to_bits() == expected.to_bits())
        }
        _ => false,
    })
}

fn is_strictly_positive_dynamic(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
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
        } => {
            if var_has_nonneg_lower(d, *vid) {
                return true;
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                return is_strictly_positive_dynamic(d, init, depth + 1);
            }
            false
        }
        ExprKind::Gather { source, .. } => is_strictly_positive_dynamic(d, *source, depth + 1),
        ExprKind::Map {
            op: MapOp::Exp | MapOp::Softplus,
            args,
        } => args.len() == 1,
        ExprKind::Map {
            op: MapOp::Sqrt,
            args,
        } => args.len() == 1 && is_strictly_positive_dynamic(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Mul | MapOp::Div | MapOp::Add,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_dynamic(d, args[0], depth + 1)
                && is_strictly_positive_dynamic(d, args[1], depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Pow,
            args,
        } => args.len() == 2 && is_strictly_positive_dynamic(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Select,
            args,
        } => {
            args.len() == 3
                && is_strictly_positive_dynamic(d, args[1], depth + 1)
                && is_strictly_positive_dynamic(d, args[2], depth + 1)
        }
        _ => false,
    }
}

fn parse_markov_prior_mean(
    d: &Density<Constrained>,
    var_id: VarId,
    time_dim: DimId,
    prior_mean: ExprId,
) -> Option<ParsedMarkovPrior> {
    let ExprKind::Map {
        op: MapOp::Select,
        args,
    } = d.exprs.get(prior_mean)?.kind.clone()
    else {
        return None;
    };
    if args.len() != 3 {
        return None;
    }
    let (init_branch, step_branch) = if is_time_eq_zero(d, args[0], time_dim) {
        (args[1], args[2])
    } else if is_time_gt_zero(d, args[0], time_dim) {
        (args[2], args[1])
    } else {
        return None;
    };
    if expr_uses_var(d, init_branch, var_id)
        || !expr_is_scalar_in_plate(d, init_branch, time_dim, 0)
    {
        return None;
    }

    let empty_pruned = BTreeSet::new();
    let mut leaves = Vec::new();
    decompose_additive(d, step_branch, &empty_pruned, false, &mut leaves, 0);

    let mut drift_leaves = Vec::new();
    let mut lag_term: Option<(Option<ExprId>, bool)> = None;
    for (neg, leaf) in leaves {
        if !expr_uses_var(d, leaf, var_id) {
            if !expr_is_scalar_in_plate(d, leaf, time_dim, 0) {
                return None;
            }
            drift_leaves.push((neg, leaf));
            continue;
        }
        if lag_term.is_some() {
            return None;
        }
        if is_lag_one_gather(d, leaf, var_id, time_dim) {
            lag_term = Some((None, neg));
        } else if let Some(ExprKind::Map {
            op: MapOp::Mul,
            args: margs,
        }) = d.exprs.get(leaf).map(|n| &n.kind)
            && margs.len() == 2
        {
            if is_lag_one_gather(d, margs[1], var_id, time_dim)
                && !expr_uses_var(d, margs[0], var_id)
                && expr_is_scalar_in_plate(d, margs[0], time_dim, 0)
            {
                lag_term = Some((Some(margs[0]), neg));
            } else if is_lag_one_gather(d, margs[0], var_id, time_dim)
                && !expr_uses_var(d, margs[1], var_id)
                && expr_is_scalar_in_plate(d, margs[1], time_dim, 0)
            {
                lag_term = Some((Some(margs[1]), neg));
            } else {
                return None;
            }
        } else {
            return None;
        }
    }

    let (step_coef, negate_coef) = lag_term?;
    Some(ParsedMarkovPrior {
        init_mean: Some(init_branch),
        init_mean_leaves: Vec::new(),
        step_drift_leaves: drift_leaves,
        step_coef,
        negate_coef,
        init_sd: None,
        init_factor_id: None,
        init_span: None,
        flat_prior_factor_id: None,
    })
}

fn extract_normal_lpdf_args(
    d: &Density<Constrained>,
    expr: ExprId,
) -> Option<(ExprId, ExprId, ExprId)> {
    let ExprKind::Call { kernel, args } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if DensityKernel::from_name(&kernel.0) == Some(DensityKernel::NormalLpdf) && args.len() == 3 {
        Some((args[0], args[1], args[2]))
    } else {
        None
    }
}

fn is_zero_index_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    time_dim: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    *dim == time_dim
        && is_direct_var_ref(d, *source, var_id)
        && (is_int_or_real_const(d, *index, 0) || is_plate_index_expr(d, *index, time_dim))
}

#[allow(clippy::type_complexity)]
fn parse_normal_lpdf_init_branch(
    d: &Density<Constrained>,
    var_id: VarId,
    time_dim: DimId,
    branch_expr: ExprId,
) -> Option<(Option<ExprId>, Vec<(bool, ExprId)>, ExprId)> {
    let (lhs, rhs, sd) = extract_normal_lpdf_args(d, branch_expr)?;
    if !is_strictly_positive_dynamic(d, sd, 0)
        || expr_uses_var(d, sd, var_id)
        || !expr_is_scalar_in_plate(d, sd, time_dim, 0)
    {
        return None;
    }
    // Fast path: `normal_lpdf(x[0], mu0, sd)` or `normal_lpdf(x[t], mu0, sd)` with `mu0` free of `x`.
    if is_zero_index_gather(d, lhs, var_id, time_dim)
        && !expr_uses_var(d, rhs, var_id)
        && expr_is_scalar_in_plate(d, rhs, time_dim, 0)
    {
        return Some((Some(rhs), Vec::new(), sd));
    }

    let empty_pruned = BTreeSet::new();
    let mut leaves = Vec::new();
    decompose_additive(d, lhs, &empty_pruned, false, &mut leaves, 0);
    decompose_additive(d, rhs, &empty_pruned, true, &mut leaves, 0);

    let mut x_sign: Option<bool> = None;
    let mut other_leaves = Vec::new();
    for (neg, leaf) in leaves {
        if !expr_uses_var(d, leaf, var_id) {
            if !expr_is_scalar_in_plate(d, leaf, time_dim, 0) {
                return None;
            }
            if !is_const_real(d, leaf, 0.0) {
                other_leaves.push((neg, leaf));
            }
            continue;
        }
        if x_sign.is_some() || !is_zero_index_gather(d, leaf, var_id, time_dim) {
            return None;
        }
        x_sign = Some(neg);
    }
    let neg_x = x_sign?;
    let init_mean_leaves: Vec<(bool, ExprId)> = other_leaves
        .into_iter()
        .map(|(neg, e)| (if neg_x { neg } else { !neg }, e))
        .collect();
    let direct_mean = if init_mean_leaves.len() == 1 && !init_mean_leaves[0].0 {
        Some(init_mean_leaves[0].1)
    } else {
        None
    };
    Some((direct_mean, init_mean_leaves, sd))
}

#[allow(clippy::type_complexity)]
fn parse_normal_lpdf_step_branch(
    d: &Density<Constrained>,
    var_id: VarId,
    time_dim: DimId,
    branch_expr: ExprId,
) -> Option<(Vec<(bool, ExprId)>, Option<ExprId>, bool, ExprId)> {
    let (lhs, rhs, sd) = extract_normal_lpdf_args(d, branch_expr)?;
    if !is_strictly_positive_dynamic(d, sd, 0)
        || expr_uses_var(d, sd, var_id)
        || !expr_is_scalar_in_plate(d, sd, time_dim, 0)
    {
        return None;
    }

    let empty_pruned = BTreeSet::new();
    let mut leaves = Vec::new();
    decompose_additive(d, lhs, &empty_pruned, false, &mut leaves, 0);
    decompose_additive(d, rhs, &empty_pruned, true, &mut leaves, 0);

    let mut cur_sign: Option<bool> = None;
    let mut lag_term: Option<(bool, ExprId)> = None;
    let mut other_leaves = Vec::new();
    for (neg, leaf) in leaves {
        if !expr_uses_var(d, leaf, var_id) {
            if !expr_is_scalar_in_plate(d, leaf, time_dim, 0) {
                return None;
            }
            if !is_const_real(d, leaf, 0.0) {
                other_leaves.push((neg, leaf));
            }
            continue;
        }
        if is_plate_gather(d, leaf, var_id, time_dim) {
            if cur_sign.is_some() {
                return None;
            }
            cur_sign = Some(neg);
        } else {
            if lag_term.is_some() {
                return None;
            }
            lag_term = Some((neg, leaf));
        }
    }
    let neg_cur = cur_sign?;
    let (neg_lag_raw, lag_leaf) = lag_term?;
    let neg_lag_norm = if neg_cur { !neg_lag_raw } else { neg_lag_raw };
    let negate_coef = !neg_lag_norm;

    let step_coef = if is_lag_one_gather(d, lag_leaf, var_id, time_dim) {
        None
    } else if let Some(ExprKind::Map {
        op: MapOp::Mul,
        args: margs,
    }) = d.exprs.get(lag_leaf).map(|n| &n.kind)
        && margs.len() == 2
    {
        if is_lag_one_gather(d, margs[1], var_id, time_dim)
            && !expr_uses_var(d, margs[0], var_id)
            && expr_is_scalar_in_plate(d, margs[0], time_dim, 0)
        {
            Some(margs[0])
        } else if is_lag_one_gather(d, margs[0], var_id, time_dim)
            && !expr_uses_var(d, margs[1], var_id)
            && expr_is_scalar_in_plate(d, margs[1], time_dim, 0)
        {
            Some(margs[1])
        } else {
            return None;
        }
    } else {
        return None;
    };

    let drift_leaves: Vec<(bool, ExprId)> = other_leaves
        .into_iter()
        .map(|(neg, e)| {
            let norm = if neg_cur { !neg } else { neg };
            (!norm, e)
        })
        .collect();
    Some((drift_leaves, step_coef, negate_coef, sd))
}

#[allow(clippy::too_many_lines)]
fn find_markov_potential_prior(
    d: &Density<Constrained>,
    var_id: VarId,
    time_dim: DimId,
) -> Option<(&Factor, ExprId, ExprId, ParsedMarkovPrior)> {
    let mut found = None;
    for factor in &d.factors {
        if factor.modifier.is_some() || factor.plates.as_slice() != [time_dim] {
            continue;
        }
        let FactorKind::Potential {
            expr,
            role: PotentialRole::Raw,
            ..
        } = &factor.kind
        else {
            continue;
        };
        if !expr_uses_var(d, *expr, var_id) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some((factor, *expr));
    }
    let (factor, pot_expr) = found?;

    // Check for optional zero-valued `PotentialRole::FlatPrior { target: var_id }` emitted by `x ~ flat()`.
    let mut flat_prior_factor_id = None;
    for f in &d.factors {
        if f.modifier.is_none()
            && let FactorKind::Potential {
                expr: fexpr,
                role: PotentialRole::FlatPrior { target },
                ..
            } = &f.kind
            && *target == var_id
            && is_const_real(d, *fexpr, 0.0)
        {
            if flat_prior_factor_id.is_some() {
                return None;
            }
            flat_prior_factor_id = Some(f.id);
        }
    }

    // Case B & Case A: `select(t == 0 / t > 0, branch0, branch1)`.
    if let Some(ExprKind::Map {
        op: MapOp::Select,
        args,
    }) = d.exprs.get(pot_expr).map(|n| &n.kind)
        && args.len() == 3
    {
        let (init_branch, step_branch) = if is_time_eq_zero(d, args[0], time_dim) {
            (args[1], args[2])
        } else if is_time_gt_zero(d, args[0], time_dim) {
            (args[2], args[1])
        } else {
            return None;
        };
        let (step_drift_leaves, step_coef, negate_coef, step_sd) =
            parse_normal_lpdf_step_branch(d, var_id, time_dim, step_branch)?;

        // Case B: single plated `select(t == 0, normal_lpdf(...), normal_lpdf(...))`.
        if let Some((init_mean, init_mean_leaves, sd0)) =
            parse_normal_lpdf_init_branch(d, var_id, time_dim, init_branch)
        {
            let init_sd = if sd0 == step_sd { None } else { Some(sd0) };
            return Some((
                factor,
                pot_expr,
                step_sd,
                ParsedMarkovPrior {
                    init_mean,
                    init_mean_leaves,
                    step_drift_leaves,
                    step_coef,
                    negate_coef,
                    init_sd,
                    init_factor_id: None,
                    init_span: None,
                    flat_prior_factor_id,
                },
            ));
        }

        // Case A: split two-factor form (`t == 0` branch is `0.0`, paired with a unique unplated
        // `x[0] ~ normal(mu0, sd0)` or `potential += normal_lpdf(x[0], mu0, sd0)` factor).
        if is_const_real(d, init_branch, 0.0) {
            let mut init_found = None;
            for f in &d.factors {
                if f.id == factor.id
                    || flat_prior_factor_id == Some(f.id)
                    || !f.plates.is_empty()
                    || f.modifier.is_some()
                {
                    continue;
                }
                if !factor_uses_var(d, f, var_id) {
                    continue;
                }
                let parsed = match &f.kind {
                    FactorKind::Dist {
                        family: DistFamily::Normal,
                        value,
                        args: dargs,
                        role: FactorRole::Latent,
                    } if dargs.len() == 2
                        && is_zero_index_gather(d, *value, var_id, time_dim)
                        && !expr_uses_var(d, dargs[0], var_id)
                        && !expr_uses_var(d, dargs[1], var_id)
                        && is_strictly_positive_dynamic(d, dargs[1], 0)
                        && expr_is_scalar_in_plate(d, dargs[0], time_dim, 0)
                        && expr_is_scalar_in_plate(d, dargs[1], time_dim, 0) =>
                    {
                        Some((Some(dargs[0]), Vec::new(), dargs[1]))
                    }
                    FactorKind::Potential {
                        expr: init_expr,
                        role: PotentialRole::Raw,
                        ..
                    } => parse_normal_lpdf_init_branch(d, var_id, time_dim, *init_expr),
                    _ => None,
                }?;
                if init_found.is_some() {
                    return None;
                }
                init_found = Some((f, parsed));
            }
            let (init_f, (init_mean, init_mean_leaves, sd0)) = init_found?;
            let init_sd = if sd0 == step_sd { None } else { Some(sd0) };
            return Some((
                factor,
                pot_expr,
                step_sd,
                ParsedMarkovPrior {
                    init_mean,
                    init_mean_leaves,
                    step_drift_leaves,
                    step_coef,
                    negate_coef,
                    init_sd,
                    init_factor_id: Some(init_f.id),
                    init_span: Some(init_f.span),
                    flat_prior_factor_id,
                },
            ));
        }
    }

    // Case C: direct plated `normal_lpdf(x[t], select(t == 0, mu0, step_mean), sd)`.
    if let Some((lhs, rhs, sd)) = extract_normal_lpdf_args(d, pot_expr)
        && is_plate_gather(d, lhs, var_id, time_dim)
        && is_strictly_positive_dynamic(d, sd, 0)
        && !expr_uses_var(d, sd, var_id)
        && expr_is_scalar_in_plate(d, sd, time_dim, 0)
        && let Some(mut mp) = parse_markov_prior_mean(d, var_id, time_dim, rhs)
    {
        mp.flat_prior_factor_id = flat_prior_factor_id;
        return Some((factor, pot_expr, sd, mp));
    }

    None
}

fn is_plate_index_expr(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
}

fn is_int_or_real_const(d: &Density<Constrained>, expr: ExprId, target: i64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        }) => dims.is_empty() && *v == target,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) => {
            dims.is_empty()
                && i32::try_from(target).is_ok_and(|iv| v.to_bits() == f64::from(iv).to_bits())
        }
        _ => false,
    }
}

fn is_time_eq_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Eq => {
            (is_plate_index_expr(d, args[0], time_dim) && is_int_or_real_const(d, args[1], 0))
                || (is_int_or_real_const(d, args[0], 0)
                    && is_plate_index_expr(d, args[1], time_dim))
        }
        MapOp::Le => {
            is_plate_index_expr(d, args[0], time_dim) && is_int_or_real_const(d, args[1], 0)
        }
        MapOp::Ge => {
            is_int_or_real_const(d, args[0], 0) && is_plate_index_expr(d, args[1], time_dim)
        }
        MapOp::Lt => {
            is_plate_index_expr(d, args[0], time_dim) && is_int_or_real_const(d, args[1], 1)
        }
        MapOp::Gt => {
            is_int_or_real_const(d, args[0], 1) && is_plate_index_expr(d, args[1], time_dim)
        }
        _ => false,
    }
}

fn is_time_gt_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Gt => {
            is_plate_index_expr(d, args[0], time_dim) && is_int_or_real_const(d, args[1], 0)
        }
        MapOp::Lt => {
            is_int_or_real_const(d, args[0], 0) && is_plate_index_expr(d, args[1], time_dim)
        }
        MapOp::Ge => {
            is_plate_index_expr(d, args[0], time_dim) && is_int_or_real_const(d, args[1], 1)
        }
        MapOp::Le => {
            is_int_or_real_const(d, args[0], 1) && is_plate_index_expr(d, args[1], time_dim)
        }
        MapOp::Ne => {
            (is_plate_index_expr(d, args[0], time_dim) && is_int_or_real_const(d, args[1], 0))
                || (is_int_or_real_const(d, args[0], 0)
                    && is_plate_index_expr(d, args[1], time_dim))
        }
        _ => false,
    }
}

fn is_lag_one_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    time_dim: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *dim != time_dim || !is_direct_var_ref(d, *source, var_id) {
        return false;
    }
    let Some(ExprKind::Map {
        op: MapOp::Sub,
        args,
    }) = d.exprs.get(*index).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2
        && is_plate_index_expr(d, args[0], time_dim)
        && is_int_or_real_const(d, args[1], 1)
}

pub(crate) fn is_strictly_data_mask_dynamic(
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
                if d.data_vars
                    .iter()
                    .any(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                {
                    return true;
                }
                if visited_vars.contains(vid) {
                    return false;
                }
                visited_vars.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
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
    let mut visited = Vec::new();
    is_data_only(d, expr, obs_plate, &mut visited) && expr_is_scalar_in_plate(d, expr, obs_plate, 0)
}

fn var_has_nonneg_lower(d: &Density<Constrained>, vid: VarId) -> bool {
    let var = d
        .state_vars
        .iter()
        .chain(&d.data_vars)
        .chain(&d.deterministic_vars)
        .find(|v| v.id == vid);
    let Some(v) = var else {
        return false;
    };
    match v.ty.support {
        Support::Lower(lo) | Support::Interval(lo, _) => match d.exprs.get(lo).map(|n| &n.kind) {
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Real(c)),
                ..
            }) => *c >= 0.0 && c.is_finite(),
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Int(c)),
                ..
            }) => *c >= 0,
            _ => false,
        },
        _ => false,
    }
}

fn collect_dependent_det_vars(d: &Density<Constrained>, roots: &[VarId]) -> BTreeSet<VarId> {
    let mut deps: BTreeSet<VarId> = BTreeSet::new();
    loop {
        let prev = deps.len();
        for dv in &d.deterministic_vars {
            if deps.contains(&dv.id) {
                continue;
            }
            if let Some(init) = dv.init {
                let uses_root = roots.iter().any(|&r| expr_uses_var(d, init, r));
                let uses_dep = deps.iter().any(|&dep| expr_uses_var(d, init, dep));
                if uses_root || uses_dep {
                    deps.insert(dv.id);
                }
            }
        }
        if deps.len() == prev {
            break;
        }
    }
    deps
}

fn parse_obs_factor(
    d: &Density<Constrained>,
    factor: &Factor,
    active: &BTreeSet<VarId>,
    cands: &[CandVarInfo],
    cand_by_id: &BTreeMap<VarId, usize>,
    pruned_dets: &BTreeSet<VarId>,
) -> Option<ParsedObsFactor> {
    if factor.plates.len() != 1 {
        return None;
    }
    let obs_dim = factor.plates[0];
    let missing_mask = match &factor.modifier {
        None => None,
        Some(DistModifier::Mi { is_missing }) => {
            if active.iter().any(|&vid| expr_uses_var(d, *is_missing, vid))
                || !is_strictly_data_mask_dynamic(d, *is_missing, obs_dim)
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
    let (mean_expr, obs_sd) = (args[0], args[1]);

    // Identify Stage::Data obs_var `y[i]`.
    let obs_var = match d.exprs.get(*value).map(|n| &n.kind) {
        Some(ExprKind::Gather { source, index, .. })
            if matches!(
                d.exprs.get(*index).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(pdim),
                    ..
                }) if *pdim == obs_dim
            ) =>
        {
            match d.exprs.get(*source).map(|n| &n.kind) {
                Some(ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    ..
                }) => *vid,
                _ => return None,
            }
        }
        _ => return None,
    };
    if !d.data_vars.iter().any(|v| {
        v.id == obs_var
            && v.ty.dtype == Dtype::Real
            && v.ty.dims.as_slice() == [obs_dim]
            && matches!(v.ty.stage, Stage::Static | Stage::Data)
    }) {
        return None;
    }

    // Strict GDSEM latent-to-scale soundness guard: obs_sd must be positive and free of active vars.
    if !is_strictly_positive_dynamic(d, obs_sd, 0) {
        return None;
    }
    if active.iter().any(|&vid| expr_uses_var(d, obs_sd, vid)) {
        return None;
    }

    // Decompose `mean_expr` into additive leaves, inlining pruned deterministic variables.
    let mut leaves = Vec::new();
    decompose_additive(d, mean_expr, pruned_dets, false, &mut leaves, 0);

    let mut offset_leaves = Vec::new();
    let mut terms = Vec::new();
    for (neg, leaf) in leaves {
        let leaf_vars: Vec<VarId> = active
            .iter()
            .copied()
            .filter(|&vid| expr_uses_var(d, leaf, vid))
            .collect();
        if leaf_vars.is_empty() {
            offset_leaves.push((neg, leaf));
            continue;
        }
        if leaf_vars.len() != 1 {
            // Bilinear or multi-variable product `x1 * x2` -> decline!
            return None;
        }
        let target_vid = leaf_vars[0];
        let cand = &cands[cand_by_id[&target_vid]];
        let parsed = match_linear_leaf(d, leaf, neg, obs_dim, cand, active, pruned_dets)?;
        terms.push(parsed);
    }

    Some(ParsedObsFactor {
        factor_id: factor.id,
        span: factor.span,
        obs_dim,
        obs_var,
        obs_sd,
        offset_leaves,
        terms,
        missing_mask,
    })
}

fn decompose_additive(
    d: &Density<Constrained>,
    expr: ExprId,
    pruned_dets: &BTreeSet<VarId>,
    neg: bool,
    out: &mut Vec<(bool, ExprId)>,
    depth: usize,
) {
    if depth > 64 {
        out.push((neg, expr));
        return;
    }
    let Some(node) = d.exprs.get(expr) else {
        out.push((neg, expr));
        return;
    };
    match &node.kind {
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            decompose_additive(d, args[0], pruned_dets, neg, out, depth + 1);
            decompose_additive(d, args[1], pruned_dets, neg, out, depth + 1);
        }
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            decompose_additive(d, args[0], pruned_dets, neg, out, depth + 1);
            decompose_additive(d, args[1], pruned_dets, !neg, out, depth + 1);
        }
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => {
            decompose_additive(d, args[0], pruned_dets, !neg, out, depth + 1);
        }
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } if pruned_dets.contains(vid) => {
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                decompose_additive(d, init, pruned_dets, neg, out, depth + 1);
            } else {
                out.push((neg, expr));
            }
        }
        _ => out.push((neg, expr)),
    }
}

fn unwrap_pruned_det(
    d: &Density<Constrained>,
    expr: ExprId,
    pruned_dets: &BTreeSet<VarId>,
    depth: usize,
) -> ExprId {
    if depth > 16 {
        return expr;
    }
    if let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && pruned_dets.contains(vid)
        && let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
    {
        return unwrap_pruned_det(d, init, pruned_dets, depth + 1);
    }
    expr
}

fn match_linear_leaf(
    d: &Density<Constrained>,
    leaf: ExprId,
    negate: bool,
    obs_dim: DimId,
    cand: &CandVarInfo,
    active: &BTreeSet<VarId>,
    pruned_dets: &BTreeSet<VarId>,
) -> Option<ParsedLinearTerm> {
    let core = unwrap_pruned_det(d, leaf, pruned_dets, 0);

    // Case 1: unscaled direct access (`x[i]`, `x[idx[i]]`, `dot(X[i], s * x)`, `(X @ (s * x))[i]`).
    if let Some(access) = match_inner_access(d, core, obs_dim, cand, active, pruned_dets) {
        return Some(ParsedLinearTerm {
            var_id: cand.var_id,
            access,
            scale: None,
            negate,
        });
    }

    // Case 2: outer `Mul(a, b)` where one side is free of all active vars (dynamic scale)
    // and the other matches `match_inner_access`.
    if let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(core).map(|n| &n.kind)
        && args.len() == 2
    {
        let a_free = !active.iter().any(|&v| expr_uses_var(d, args[0], v));
        let b_free = !active.iter().any(|&v| expr_uses_var(d, args[1], v));
        if a_free
            && !b_free
            && expr_is_scalar_in_plate(d, args[0], obs_dim, 0)
            && let Some(access) = match_inner_access(d, args[1], obs_dim, cand, active, pruned_dets)
        {
            return Some(ParsedLinearTerm {
                var_id: cand.var_id,
                access,
                scale: Some(args[0]),
                negate,
            });
        }
        if b_free
            && !a_free
            && expr_is_scalar_in_plate(d, args[1], obs_dim, 0)
            && let Some(access) = match_inner_access(d, args[0], obs_dim, cand, active, pruned_dets)
        {
            return Some(ParsedLinearTerm {
                var_id: cand.var_id,
                access,
                scale: Some(args[1]),
                negate,
            });
        }
    }

    // Case 3: `Gather { source: Ref(det_var), index, .. }` where `det_var = scale * x` (scalar scale).
    if let Some(ExprKind::Gather { source, index, .. }) = d.exprs.get(core).map(|n| &n.kind) {
        let src_inner = unwrap_pruned_det(d, *source, pruned_dets, 0);
        if let Some(ExprKind::Map {
            op: MapOp::Mul,
            args,
        }) = d.exprs.get(src_inner).map(|n| &n.kind)
            && args.len() == 2
        {
            let scale_expr = if is_direct_var_ref(d, args[1], cand.var_id)
                && !active.iter().any(|&v| expr_uses_var(d, args[0], v))
                && expr_is_scalar_in_plate(d, args[0], obs_dim, 0)
            {
                Some(args[0])
            } else if is_direct_var_ref(d, args[0], cand.var_id)
                && !active.iter().any(|&v| expr_uses_var(d, args[1], v))
                && expr_is_scalar_in_plate(d, args[1], obs_dim, 0)
            {
                Some(args[1])
            } else {
                None
            };
            if let Some(scale) = scale_expr {
                let access = match_gather_index(d, *index, obs_dim, cand.plate_dim)?;
                return Some(ParsedLinearTerm {
                    var_id: cand.var_id,
                    access,
                    scale: Some(scale),
                    negate,
                });
            }
        }
    }

    None
}

fn match_gather_index(
    d: &Density<Constrained>,
    idx_expr: ExprId,
    obs_dim: DimId,
    plate_dim: DimId,
) -> Option<DynamicBlockTermAccess> {
    if plate_dim == obs_dim
        && matches!(
            d.exprs.get(idx_expr).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(dim),
                ..
            }) if *dim == obs_dim
        )
    {
        return Some(DynamicBlockTermAccess::DirectPlate);
    }
    if let Some(ExprKind::Gather { source, index, .. }) = d.exprs.get(idx_expr).map(|n| &n.kind)
        && matches!(
            d.exprs.get(*index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(dim),
                ..
            }) if *dim == obs_dim
        )
        && let Some(ExprKind::Atom {
            atom: Atom::Ref(idx_var),
            ..
        }) = d.exprs.get(*source).map(|n| &n.kind)
        && d.data_vars.iter().any(|v| {
            v.id == *idx_var
                && v.ty.dtype == Dtype::Index(plate_dim)
                && v.ty.dims.as_slice() == [obs_dim]
        })
    {
        return Some(DynamicBlockTermAccess::IndexedMap {
            index_map_var: *idx_var,
        });
    }
    None
}

fn match_inner_access(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
    cand: &CandVarInfo,
    active: &BTreeSet<VarId>,
    pruned_dets: &BTreeSet<VarId>,
) -> Option<DynamicBlockTermAccess> {
    let inner = unwrap_pruned_det(d, expr, pruned_dets, 0);

    // 1. Direct gather `x[i]` or indexed gather `x[idx[i]]`.
    if let Some(ExprKind::Gather { source, index, .. }) = d.exprs.get(inner).map(|n| &n.kind) {
        if is_direct_var_ref(d, *source, cand.var_id) {
            return match_gather_index(d, *index, obs_dim, cand.plate_dim);
        }
        // `(X @ vec)[i]` where `vec` is `x` or `per_coord_scale * x`.
        if matches!(
            d.exprs.get(*index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(dim),
                ..
            }) if *dim == obs_dim
        ) {
            let src = unwrap_pruned_det(d, *source, pruned_dets, 0);
            if let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(src).map(|n| &n.kind)
                && inputs.len() == 2
                && output.as_slice() == [0]
                && inputs[0].1.as_slice() == [0, 1]
                && inputs[1].1.as_slice() == [1]
                && let Some(ExprKind::Atom {
                    atom: Atom::Ref(design_var),
                    ..
                }) = d.exprs.get(inputs[0].0).map(|n| &n.kind)
                && d.data_vars.iter().any(|v| {
                    v.id == *design_var
                        && v.ty.dtype == Dtype::Real
                        && v.ty.dims.as_slice() == [obs_dim, cand.plate_dim]
                        && matches!(v.ty.stage, Stage::Static | Stage::Data)
                })
                && let Some(per_coord_scale) =
                    match_scaled_vec(d, inputs[1].0, cand.var_id, active, pruned_dets)
            {
                return Some(DynamicBlockTermAccess::MatVecDot {
                    design_var: *design_var,
                    per_coord_scale,
                });
            }
        }
    }

    // 2. `dot(X[i], vec)` or `dot(vec, X[i])`.
    if let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(inner).map(|n| &n.kind)
        && inputs.len() == 2
        && output.is_empty()
        && inputs[0].1.len() == 1
        && inputs[1].1.len() == 1
        && inputs[0].1[0] == inputs[1].1[0]
    {
        let (a, b) = (inputs[0].0, inputs[1].0);
        for &(row_side, vec_side) in &[(a, b), (b, a)] {
            if let Some(design_var) = match_design_row(d, row_side, obs_dim, cand.plate_dim)
                && let Some(per_coord_scale) =
                    match_scaled_vec(d, vec_side, cand.var_id, active, pruned_dets)
            {
                return Some(DynamicBlockTermAccess::MatVecDot {
                    design_var,
                    per_coord_scale,
                });
            }
        }
    }

    None
}

fn match_design_row(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
    plate_dim: DimId,
) -> Option<VarId> {
    let ExprKind::Gather { source, index, .. } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if !matches!(
        d.exprs.get(*index).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        }) if *dim == obs_dim
    ) {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(design_var),
        ..
    } = &d.exprs.get(*source)?.kind
    else {
        return None;
    };
    if d.data_vars.iter().any(|v| {
        v.id == *design_var
            && v.ty.dtype == Dtype::Real
            && v.ty.dims.as_slice() == [obs_dim, plate_dim]
            && matches!(v.ty.stage, Stage::Static | Stage::Data)
    }) {
        Some(*design_var)
    } else {
        None
    }
}

/// Returns `Some(per_coord_scale)` if `expr` (after inlining pruned det vars) is `var_id`
/// (`Some(None)`) or `per_coord_scale * var_id` (`Some(Some(pcs))`) with `pcs` free of `active`.
#[allow(clippy::option_option)]
fn match_scaled_vec(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    active: &BTreeSet<VarId>,
    pruned_dets: &BTreeSet<VarId>,
) -> Option<Option<ExprId>> {
    let inner = unwrap_pruned_det(d, expr, pruned_dets, 0);
    if is_direct_var_ref(d, inner, var_id) {
        return Some(None);
    }
    if let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(inner).map(|n| &n.kind)
        && args.len() == 2
    {
        if is_direct_var_ref(d, args[1], var_id)
            && !active.iter().any(|&v| expr_uses_var(d, args[0], v))
            && !expr_has_any_plate_index(d, args[0], 0)
        {
            return Some(Some(args[0]));
        }
        if is_direct_var_ref(d, args[0], var_id)
            && !active.iter().any(|&v| expr_uses_var(d, args[1], v))
            && !expr_has_any_plate_index(d, args[1], 0)
        {
            return Some(Some(args[1]));
        }
    }
    None
}

fn build_offset_expr(
    post: &mut Density<Constrained>,
    leaves: &[(bool, ExprId)],
    span: SourceSpan,
) -> Option<ExprId> {
    let mut acc: Option<ExprId> = None;
    for &(neg, expr) in leaves {
        acc = match acc {
            None => {
                if neg {
                    Some(post.exprs.push(
                        ExprKind::Map {
                            op: MapOp::Neg,
                            args: vec![expr],
                        },
                        span,
                    ))
                } else {
                    Some(expr)
                }
            }
            Some(prev) => {
                let op = if neg { MapOp::Sub } else { MapOp::Add };
                Some(post.exprs.push(
                    ExprKind::Map {
                        op,
                        args: vec![prev, expr],
                    },
                    span,
                ))
            }
        };
    }
    acc
}

fn expr_uses_any_state_var(d: &Density<Constrained>, expr: ExprId) -> bool {
    d.state_vars.iter().any(|v| expr_uses_var(d, expr, v.id))
}

fn expr_has_plate_index(
    d: &Density<Constrained>,
    expr: ExprId,
    plate: DimId,
    depth: usize,
) -> bool {
    if depth > 32 {
        return true;
    }
    let Some(node) = d.exprs.get(expr) else {
        return true;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => *dim == plate,
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::Fill { .. },
            ..
        } => false,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_some_and(|init| expr_has_plate_index(d, init, plate, depth + 1)),
        ExprKind::Map { args, .. } => args
            .iter()
            .any(|&a| expr_has_plate_index(d, a, plate, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .any(|&a| expr_has_plate_index(d, a, plate, depth + 1))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_has_plate_index(d, ode.rhs, plate, depth + 1))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| expr_has_plate_index(d, alg.residual, plate, depth + 1))
        }
        ExprKind::Gather { source, index, .. } => {
            expr_has_plate_index(d, *source, plate, depth + 1)
                || expr_has_plate_index(d, *index, plate, depth + 1)
        }
        ExprKind::Reduce { arg, .. } => expr_has_plate_index(d, *arg, plate, depth + 1),
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_has_plate_index(d, e, plate, depth + 1)),
        // Fail-closed on any other expression node (Scan, LinOp, Select, etc.).
        _ => true,
    }
}

fn expr_has_any_plate_index(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 32 {
        return true;
    }
    let Some(node) = d.exprs.get(expr) else {
        return true;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::Fill { .. },
            ..
        } => false,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_some_and(|init| expr_has_any_plate_index(d, init, depth + 1)),
        ExprKind::Map { args, .. } => args
            .iter()
            .any(|&a| expr_has_any_plate_index(d, a, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .any(|&a| expr_has_any_plate_index(d, a, depth + 1))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_has_any_plate_index(d, ode.rhs, depth + 1))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| expr_has_any_plate_index(d, alg.residual, depth + 1))
        }
        ExprKind::Gather { source, index, .. } => {
            expr_has_any_plate_index(d, *source, depth + 1)
                || expr_has_any_plate_index(d, *index, depth + 1)
        }
        ExprKind::Reduce { arg, .. } => expr_has_any_plate_index(d, *arg, depth + 1),
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_has_any_plate_index(d, e, depth + 1)),
        // Fail-closed on any other expression node (Scan, LinOp, Select, etc.).
        _ => true,
    }
}

fn expr_rank(d: &Density<Constrained>, expr: ExprId, depth: usize) -> Option<usize> {
    if depth > 32 {
        return None;
    }
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::PlateIndex(_) | Atom::Fill { .. },
            dims,
        } => Some(dims.len()),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .map(|v| v.ty.dims.len()),
        ExprKind::Gather { source, index, .. } => {
            let src_rank = expr_rank(d, *source, depth + 1)?;
            let idx_rank = expr_rank(d, *index, depth + 1)?;
            Some(src_rank.saturating_sub(1) + idx_rank)
        }
        ExprKind::Map { args, .. } => {
            let mut max_r = 0usize;
            for &a in args {
                max_r = max_r.max(expr_rank(d, a, depth + 1)?);
            }
            Some(max_r)
        }
        ExprKind::Contract { output, .. } => Some(output.len()),
        _ => None,
    }
}

fn expr_is_scalar_in_plate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
    depth: usize,
) -> bool {
    if expr_rank(d, expr, depth) != Some(0) {
        return false;
    }
    // Ensure any PlateIndex inside `expr` is strictly `obs_dim`.
    expr_plate_indices_subset_of(d, expr, obs_dim, depth)
}

fn expr_plate_indices_subset_of(
    d: &Density<Constrained>,
    expr: ExprId,
    allowed: DimId,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => *dim == allowed,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_none_or(|init| expr_plate_indices_subset_of(d, init, allowed, depth + 1)),
        ExprKind::Atom { .. } => true,
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| expr_plate_indices_subset_of(d, a, allowed, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .all(|&a| expr_plate_indices_subset_of(d, a, allowed, depth + 1))
                && numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_none_or(|ode| expr_plate_indices_subset_of(d, ode.rhs, allowed, depth + 1))
                && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_none_or(|alg| {
                        expr_plate_indices_subset_of(d, alg.residual, allowed, depth + 1)
                    })
        }
        ExprKind::Gather { source, index, .. } => {
            expr_plate_indices_subset_of(d, *source, allowed, depth + 1)
                && expr_plate_indices_subset_of(d, *index, allowed, depth + 1)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(e, _)| expr_plate_indices_subset_of(d, e, allowed, depth + 1)),
        _ => false,
    }
}

/// If `expr` depends on `obs_dim` exclusively through gathers `index_map_var[i]` for a single
/// `Index(group_dim)[obs_dim]` data variable, returns `Some((index_map_var, group_dim))`.
/// Fail-closed (`None`) if any other `PlateIndex(obs_dim)` or unknown expression node appears.
pub(crate) fn extract_sole_obs_group_index_var(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
) -> Option<(VarId, DimId)> {
    let mut found: Option<(VarId, DimId)> = None;
    if !collect_obs_group_index_var(d, expr, obs_dim, &mut found, 0) {
        return None;
    }
    found
}

fn collect_obs_group_index_var(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
    found: &mut Option<(VarId, DimId)>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => *dim != obs_dim,
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::Fill { .. },
            ..
        } => true,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_none_or(|init| collect_obs_group_index_var(d, init, obs_dim, found, depth + 1)),
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| collect_obs_group_index_var(d, a, obs_dim, found, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .all(|&a| collect_obs_group_index_var(d, a, obs_dim, found, depth + 1))
                && numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_none_or(|ode| {
                        collect_obs_group_index_var(d, ode.rhs, obs_dim, found, depth + 1)
                    })
                && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_none_or(|alg| {
                        collect_obs_group_index_var(d, alg.residual, obs_dim, found, depth + 1)
                    })
        }
        ExprKind::Gather { source, index, .. } => {
            if matches!(
                d.exprs.get(*index).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(dim),
                    ..
                }) if *dim == obs_dim
            ) && let Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) = d.exprs.get(*source).map(|n| &n.kind)
                && let Some(group_dim) = d.data_vars.iter().find_map(|v| {
                    if v.id == *vid
                        && v.ty.dims.as_slice() == [obs_dim]
                        && let Dtype::Index(gdim) = v.ty.dtype
                    {
                        Some(gdim)
                    } else {
                        None
                    }
                })
            {
                match *found {
                    None => {
                        *found = Some((*vid, group_dim));
                        return true;
                    }
                    Some((prev_v, prev_d)) => return prev_v == *vid && prev_d == group_dim,
                }
            }
            collect_obs_group_index_var(d, *source, obs_dim, found, depth + 1)
                && collect_obs_group_index_var(d, *index, obs_dim, found, depth + 1)
        }
        _ => false,
    }
}

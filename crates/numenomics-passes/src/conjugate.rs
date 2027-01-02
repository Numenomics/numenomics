//! Untrusted Pass 4 non-Gaussian conjugate marginalization and certificate-emitting elimination
//! (`pudding@8c71b251`: `NumenomicsPPL/V010StructuralPasses.lean`, Section 1).
//!
//! Matches three exact `FiberwiseSoundRewrite` conjugate families:
//! - **Beta–Binomial** (`betaBinom_plate_fiberwise_sound`):
//!   `p ~ Beta(α, β)`, `y ~ Binomial(n, p)` (single or plated `G`-group, direct or `IndexMap`)
//!   → exact `BetaBinomial` log-PMF (`ExactNorm`) + conditional redraw `Beta(α + ∑ y, β + ∑ (n - y))`.
//! - **Gamma–Poisson (`NegBin`)** (`gammaPoisson_prod_fiberwise_sound`):
//!   `λ ~ Gamma(α, β)`, `y_i ~ Poisson(e_i * λ)` (single or plated, optional exposure `e_i >= 0`)
//!   → exact `NegBin`/Gamma–Poisson log-PMF (`ExactNorm`) using sufficient statistics
//!   `S = ∑ y_i`, `E_tot = ∑ e_i` + conditional redraw `Gamma(α + S, β + E_tot)`.
//! - **Dirichlet–Multinomial** (`dirichletMultinom_logDensity_factorization`):
//!   `p ~ Dirichlet(α)`, `y ~ Multinomial(p)` (`K` categories, single or plated `G`-group)
//!   → exact `DirichletMultinomial` log-PMF (`ExactNorm`) + conditional redraw `Dirichlet(α + ∑ y)`.

#![forbid(unsafe_code)]

use crate::logquad::{collect_expr_vars, expr_uses_var, factor_uses_var, support_bounds_use_var};
use crate::runtime::BoundData;
use crate::thin_qr::{eval_thin_qr_design_matrix, is_strictly_data_design_var};
use numenomics_cert::{CertError, CertWitness, RewriteCertificate, verify_certificate};
pub use numenomics_cert::{
    ConjugateFamily, ConjugateObsAccess, ConjugateObsWitness, ConjugateProofScope,
    NonGaussianConjugateWitness, RULE_CONJUGATE_BETA_BINOMIAL,
    RULE_CONJUGATE_DIRICHLET_MULTINOMIAL, RULE_CONJUGATE_GAMMA_POISSON,
    THEOREM_CONJUGATE_BETA_BINOMIAL, THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED,
    THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL, THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY,
    THEOREM_CONJUGATE_GAMMA_POISSON, THEOREM_CONJUGATE_GAMMA_POISSON_PLATED,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, DistModifier, Dtype,
    Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId,
    KernelKind, Literal, MapOp, PotentialRole, ReduceOp, Rewrite, RuleId, Size, SourceSpan, Stage,
    Support, VarId,
};
use std::collections::BTreeSet;

/// One absorbed conjugate observation factor inside [`NonGaussianConjugateElimination`].
#[derive(Debug, Clone)]
pub struct ConjugateObsFactor {
    /// Factor ID of the `Observed` likelihood in `pre`.
    pub factor_id: FactorId,
    /// Access pattern into the eliminated latent variable.
    pub access: ConjugateObsAccess,
    /// Observation plate dimension name (`None` for unplated scalar/vector observation).
    pub obs_dim_name: Option<String>,
    /// Index map data variable name (when `access` is [`ConjugateObsAccess::IndexedMap`]).
    pub index_map_name: Option<String>,
    /// Design matrix data variable name (when `access` is [`ConjugateObsAccess::UnitDesignCol`]).
    pub design_var_name: Option<String>,
    /// Observed count data variable ID `y`.
    pub obs_var: VarId,
    /// Observed count data variable name `y`.
    pub obs_var_name: String,
    /// For `BetaBinomial`: trial-count expression `n`.
    /// For `GammaPoisson`: optional non-negative exposure expression `e` (`None` denotes `1.0`).
    /// For `DirichletMultinomial`: `None`.
    pub aux_expr: Option<ExprId>,
    /// Optional `Stage::Data` missingness indicator expression from `DistModifier::Mi`.
    pub missing_mask: Option<ExprId>,
}

/// Discovered and certified Pass 4 non-Gaussian conjugate elimination record.
#[derive(Debug, Clone)]
pub struct NonGaussianConjugateElimination {
    /// Conjugate pair family (`BetaBinomial`, `GammaPoisson`, or `DirichletMultinomial`).
    pub family: ConjugateFamily,
    /// Original user-facing latent variable name (e.g. `"phi"`, `"lambda"`, `"p"`).
    pub eliminated_name: String,
    /// Eliminated variable ID.
    pub eliminated_var: VarId,
    /// Optional group plate dimension `G` (`None` for single unplated latent).
    pub plate_dim: Option<DimId>,
    /// Group plate dimension name.
    pub plate_dim_name: Option<String>,
    /// For `DirichletMultinomial`: simplex category dimension `K`.
    pub event_dim: Option<DimId>,
    /// Simplex category dimension name.
    pub event_dim_name: Option<String>,
    /// Prior factor ID in `pre`.
    pub prior_factor_id: FactorId,
    /// First prior hyperparameter expression (`α`).
    pub prior_param1: ExprId,
    /// Second prior hyperparameter expression (`Some(β)` for Beta/Gamma; `None` for Dirichlet).
    pub prior_param2: Option<ExprId>,
    /// Absorbed conjugate observation factors (`>= 1`).
    pub obs_factors: Vec<ConjugateObsFactor>,
    /// Replacement marginal factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Certified expression in `post.exprs` calling the conjugate reconstruction kernel.
    pub reconstruct_expr: ExprId,
    /// Dead deterministic wrapper variables (e.g., `mu_2 = mu + X @ b`) pruned from `post`.
    pub pruned_det_vars: Vec<VarId>,
    /// Verified rewrite certificate (`CertWitness::NonGaussianConjugate`).
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

struct MatchedObs {
    factor_id: FactorId,
    span: SourceSpan,
    access: ConjugateObsAccess,
    obs_plate: Option<DimId>,
    obs_var: VarId,
    aux_expr: Option<ExprId>,
    missing_mask: Option<ExprId>,
}

/// Shared zero-overhead production admission gate for Pass 4 non-Gaussian conjugate collapse
/// (`NumenomicsPlan.DiffRef.checkConjugateCollapse`, `pudding@8c71b251`).
///
/// Called both by [`eliminate_non_gaussian_conjugate`] and the offline Lean↔Rust differential
/// checker (`check-structural`).
#[inline]
#[must_use]
pub const fn check_conjugate_collapse_production_gate(
    input: &numenomics_cert::ConjugateCollapseInput,
) -> numenomics_cert::ConjugateCollapseVerdict {
    let dim_valid = if input.group_count == 0 {
        false
    } else {
        match input.pair {
            numenomics_cert::ConjugatePair::BetaBinomial
            | numenomics_cert::ConjugatePair::GammaPoisson => input.latent_dim == input.group_count,
            numenomics_cert::ConjugatePair::DirichletMultinomial => {
                input.latent_dim.is_multiple_of(input.group_count)
                    && input.latent_dim / input.group_count >= 2
            }
        }
    };
    let admitted = input.group_count >= 1
        && dim_valid
        && !input.has_factor_modifiers
        && input.isolated_fiber
        && input.hyperparams_positive
        && input.obs_in_domain
        && !input.support_bounds_ref_latent;
    if admitted {
        numenomics_cert::ConjugateCollapseVerdict {
            admitted: true,
            collapsed_dim: input.latent_dim,
            redraw: Some(input.pair.redraw_family()),
        }
    } else {
        numenomics_cert::ConjugateCollapseVerdict {
            admitted: false,
            collapsed_dim: 0,
            redraw: None,
        }
    }
}

/// Attempts one Pass 4 non-Gaussian conjugate elimination on `pre` (data-independent).
///
/// Emits a [`RewriteCertificate`] backed by `pudding@8c71b251` (`V010StructuralPasses.lean`) and
/// immediately replays it through [`verify_certificate`] before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] only on unrecoverable internal errors; uncertifiable candidates decline
/// cleanly (`Ok(None)`).
pub fn eliminate_non_gaussian_conjugate(
    pre: &Density<Constrained>,
) -> Result<Option<NonGaussianConjugateElimination>, CertError> {
    eliminate_non_gaussian_conjugate_with_data(pre, None)
}

/// Attempts one Pass 4 non-Gaussian conjugate elimination on `pre`, additionally using
/// concrete `data` when provided to recognize 1-column unit-design projections
/// (`(zeros(N) +) X @ b` with `K == 1` and `X[i, 0] == 1.0` for all `i`, as emitted by `brms`
/// identity-link Beta-Binomial / Gamma-Poisson models).
///
/// # Errors
/// Returns [`CertError`] only on unrecoverable internal errors; uncertifiable candidates decline
/// cleanly (`Ok(None)`).
#[allow(clippy::too_many_lines, clippy::unnecessary_wraps)]
pub fn eliminate_non_gaussian_conjugate_with_data(
    pre: &Density<Constrained>,
    data: Option<&BoundData>,
) -> Result<Option<NonGaussianConjugateElimination>, CertError> {
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real {
            continue;
        }
        // 1. Identify candidate conjugate family from exact natural support and rank.
        let (family, plate_dim, event_dim) = match &var.ty.support {
            Support::Interval(lo, hi)
                if is_const_real(pre, *lo, 0.0)
                    && is_const_real(pre, *hi, 1.0)
                    && var.ty.dims.len() <= 1 =>
            {
                (
                    ConjugateFamily::BetaBinomial,
                    var.ty.dims.first().copied(),
                    None,
                )
            }
            Support::Lower(lo) if is_const_real(pre, *lo, 0.0) && var.ty.dims.len() <= 1 => (
                ConjugateFamily::GammaPoisson,
                var.ty.dims.first().copied(),
                None,
            ),
            Support::Simplex(k_dim) => {
                if var.ty.dims.as_slice() == [*k_dim] {
                    (ConjugateFamily::DirichletMultinomial, None, Some(*k_dim))
                } else if var.ty.dims.len() == 2 && var.ty.dims[1] == *k_dim {
                    (
                        ConjugateFamily::DirichletMultinomial,
                        Some(var.ty.dims[0]),
                        Some(*k_dim),
                    )
                } else {
                    continue;
                }
            }
            _ => continue,
        };

        // 2. Find the unique Latent conjugate prior factor on `var` (modifiers are checked via
        //    the shared `check_conjugate_collapse_production_gate` below).
        let Some((prior_factor, prior_param1, prior_param2)) =
            find_conjugate_prior(pre, family, var.id, plate_dim)
        else {
            continue;
        };

        let pair = match family {
            ConjugateFamily::BetaBinomial => numenomics_cert::ConjugatePair::BetaBinomial,
            ConjugateFamily::GammaPoisson => numenomics_cert::ConjugatePair::GammaPoisson,
            ConjugateFamily::DirichletMultinomial => {
                numenomics_cert::ConjugatePair::DirichletMultinomial
            }
        };
        let static_group_count: Option<usize> = match plate_dim {
            None => Some(1),
            Some(pid) => pre
                .dims
                .iter()
                .find(|d| d.id == pid)
                .and_then(|dim| match dim.size {
                    Size::Static(g) => Some(g),
                    Size::Dynamic(_) => None,
                }),
        };
        let static_event_len: Option<usize> = match family {
            ConjugateFamily::BetaBinomial | ConjugateFamily::GammaPoisson => Some(1),
            ConjugateFamily::DirichletMultinomial => event_dim
                .and_then(|eid| pre.dims.iter().find(|d| d.id == eid))
                .and_then(|dim| match dim.size {
                    Size::Static(k) => Some(k),
                    Size::Dynamic(_) => None,
                }),
        };

        let support_bounds_ref_latent = support_bounds_use_var(pre, var.id);
        let pruned_det_vars: Vec<VarId> = pre
            .deterministic_vars
            .iter()
            .filter(|dv| dv.init.is_some_and(|init| expr_uses_var(pre, init, var.id)))
            .map(|dv| dv.id)
            .collect();
        let pruned_set: BTreeSet<VarId> = pruned_det_vars.iter().copied().collect();

        // Verify strict algebraic positivity & freedom from `var.id` and foreign plates.
        let p1_ok = !expr_uses_var(pre, prior_param1, var.id)
            && is_strictly_positive_conjugate(pre, prior_param1, 0)
            && expr_plate_indices_subset(pre, prior_param1, plate_dim, 0);
        let p2_ok = prior_param2.is_none_or(|p2| {
            !expr_uses_var(pre, p2, var.id)
                && is_strictly_positive_conjugate(pre, p2, 0)
                && expr_plate_indices_subset(pre, p2, plate_dim, 0)
        });
        let hyperparams_positive = p1_ok && p2_ok;

        // 3. Scan every other factor referencing `var.id`: ALL must be valid conjugate
        //    observations (unmodified or carrying a strictly `Stage::Data` `| mi(mask)` modifier);
        //    any extra use, unsupported modifier, non-conjugate link, or unsafe indexing refuses
        //    elimination.
        let mut matched_obs: Vec<MatchedObs> = Vec::new();
        let mut has_obs_modifiers = false;
        let mut all_obs_matched = true;
        for factor in &pre.factors {
            if factor.id == prior_factor.id {
                continue;
            }
            if !factor_uses_var(pre, factor, var.id) {
                continue;
            }
            if let Some(obs) = match_conjugate_obs(
                pre,
                factor,
                family,
                var.id,
                plate_dim,
                event_dim,
                &pruned_set,
                data,
            ) {
                matched_obs.push(obs);
            } else {
                if factor.modifier.is_some() {
                    has_obs_modifiers = true;
                }
                all_obs_matched = false;
            }
        }
        let has_factor_modifiers = prior_factor.modifier.is_some() || has_obs_modifiers;
        let isolated_fiber = all_obs_matched && !matched_obs.is_empty();

        // Compile-time structural & static-dimension admission via the shared production gate
        // (dynamic dimensions and concrete observation domain values `obs_in_domain` are validated
        // through the same `check_conjugate_collapse_production_gate` in `bind_conjugate_stats`
        // once `BoundData` is supplied — never synthesizing placeholder counts for dynamic dims).
        if let (Some(group_count), Some(event_len)) = (static_group_count, static_event_len) {
            let gate = check_conjugate_collapse_production_gate(
                &numenomics_cert::ConjugateCollapseInput {
                    pair,
                    group_count,
                    latent_dim: group_count.saturating_mul(event_len),
                    has_factor_modifiers,
                    isolated_fiber,
                    hyperparams_positive,
                    obs_in_domain: true,
                    support_bounds_ref_latent,
                },
            );
            if !gate.admitted {
                continue;
            }
        } else if static_group_count == Some(0)
            || (family == ConjugateFamily::DirichletMultinomial
                && static_event_len.is_some_and(|k| k < 2))
            || has_factor_modifiers
            || !isolated_fiber
            || !hyperparams_positive
            || support_bounds_ref_latent
        {
            continue;
        }

        // 4. Construct `post: Density<Constrained>` and emit `NonGaussianConjugateWitness`.
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != var.id);
        post.deterministic_vars
            .retain(|v| !pruned_set.contains(&v.id));

        let mut elim_fids: BTreeSet<FactorId> = BTreeSet::new();
        elim_fids.insert(prior_factor.id);
        for obs in &matched_obs {
            elim_fids.insert(obs.factor_id);
        }
        post.factors.retain(|f| !elim_fids.contains(&f.id));

        #[allow(clippy::cast_possible_truncation)]
        let marginal_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let mut span = prior_factor.span;
        let mut spans = Vec::with_capacity(1 + matched_obs.len());
        spans.push(prior_factor.span);

        let mut scope = Vec::new();
        let mut call_args = Vec::new();
        collect_expr_vars(pre, prior_param1, &mut scope);
        call_args.push(prior_param1);
        if let Some(p2) = prior_param2 {
            collect_expr_vars(pre, p2, &mut scope);
            call_args.push(p2);
        }

        let mut witness_obs = Vec::with_capacity(matched_obs.len());
        let mut wrapper_obs = Vec::with_capacity(matched_obs.len());
        for obs in &matched_obs {
            span = span.merge(obs.span);
            spans.push(obs.span);
            let obs_var_ref = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(obs.obs_var),
                    dims: Vec::new(),
                },
                obs.span,
            );
            call_args.push(obs_var_ref);
            if let Some(aux) = obs.aux_expr {
                collect_expr_vars(pre, aux, &mut scope);
                call_args.push(aux);
            }
            let index_map_name =
                if let ConjugateObsAccess::IndexedMap { index_map_var, .. } = obs.access {
                    let idx_ref = post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Ref(index_map_var),
                            dims: Vec::new(),
                        },
                        obs.span,
                    );
                    call_args.push(idx_ref);
                    Some(lookup_data_var_name(pre, index_map_var))
                } else {
                    None
                };
            let design_var_name =
                if let ConjugateObsAccess::UnitDesignCol { design_var, .. } = obs.access {
                    let x_ref = post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Ref(design_var),
                            dims: Vec::new(),
                        },
                        obs.span,
                    );
                    call_args.push(x_ref);
                    Some(lookup_any_var_name(pre, design_var))
                } else {
                    None
                };
            if let Some(mask) = obs.missing_mask {
                collect_expr_vars(pre, mask, &mut scope);
                call_args.push(mask);
            }

            let obs_dim_name = obs.obs_plate.map(|d| lookup_dim_name(pre, d));
            let obs_var_name = lookup_data_var_name(pre, obs.obs_var);

            witness_obs.push(ConjugateObsWitness {
                factor_id: obs.factor_id,
                access: obs.access.clone(),
                obs_var: obs.obs_var,
                aux_expr: obs.aux_expr,
                missing_mask: obs.missing_mask,
            });
            wrapper_obs.push(ConjugateObsFactor {
                factor_id: obs.factor_id,
                access: obs.access.clone(),
                obs_dim_name,
                index_map_name,
                design_var_name,
                obs_var: obs.obs_var,
                obs_var_name,
                aux_expr: obs.aux_expr,
                missing_mask: obs.missing_mask,
            });
        }

        scope.retain(|&vid| vid != var.id && !pruned_set.contains(&vid));
        scope.sort_unstable();
        scope.dedup();

        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(family.marginal_kernel().to_owned()),
                args: call_args.clone(),
            },
            span,
        );
        let reconstruct_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(family.reconstruct_kernel().to_owned()),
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

        let witness = NonGaussianConjugateWitness {
            family,
            eliminated_var: var.id,
            plate_dim,
            event_dim,
            prior_factor_id: prior_factor.id,
            prior_param1,
            prior_param2,
            obs_factors: witness_obs,
            marginal_factor_id,
            reconstruct_expr,
            pruned_det_vars: pruned_det_vars.clone(),
        };

        let theorem = witness.expected_theorem();
        let proof_scope = witness.proof_scope();

        let certificate = RewriteCertificate::seal(
            family.rule_id(),
            theorem,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::NonGaussianConjugate(witness),
        );

        // Fail-closed trusted replay verification before emitting `Evidence::Proved`.
        if verify_certificate(pre, &post, &certificate).is_err() {
            continue;
        }

        let plate_dim_name = plate_dim.map(|d| lookup_dim_name(pre, d));
        let event_dim_name = event_dim.map(|d| lookup_dim_name(pre, d));
        let short_hash = &certificate.digest.to_hex()[..6];
        let shape_desc = match (&plate_dim_name, &event_dim_name) {
            (Some(p), Some(k)) => format!("[{p}, {k}]"),
            (Some(p), None) => format!("[{p}]"),
            (None, Some(k)) => format!("[{k}]"),
            (None, None) => String::new(),
        };
        let family_label = match family {
            ConjugateFamily::BetaBinomial => "Beta-Binomial",
            ConjugateFamily::GammaPoisson => "Gamma-Poisson (NegBin)",
            ConjugateFamily::DirichletMultinomial => "Dirichlet-Multinomial",
        };
        let scope_label = match proof_scope {
            ConjugateProofScope::FiberwiseProved => "LeanFiberwise",
            ConjugateProofScope::AlgebraicIdentityWithTrustedComposition => {
                "LeanIdentity+TrustedComposition"
            }
        };

        let reconstruct = Kernel::new(KernelKind::ConjugateConditional {
            eliminated: var.id,
            family: family.posterior_dist(),
            spec: reconstruct_expr,
        });

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(family.rule_id()),
            evidence: Evidence::Proved {
                theorem: theorem.to_owned(),
                witness_hash: certificate.digest,
            },
            explain: Decision {
                pass: 4,
                rule: RuleId::new(family.rule_id()),
                status: DecisionStatus::Fired,
                reason: format!(
                    "{}{shape_desc}, conjugate={family_label}, obs={}, scope={scope_label}, cert=Proved@{short_hash}",
                    var.name,
                    wrapper_obs.len()
                ),
                spans,
                predicted_cost: Some(1.0),
            },
        };

        return Ok(Some(NonGaussianConjugateElimination {
            family,
            eliminated_name: var.name.clone(),
            eliminated_var: var.id,
            plate_dim,
            plate_dim_name,
            event_dim,
            event_dim_name,
            prior_factor_id: prior_factor.id,
            prior_param1,
            prior_param2,
            obs_factors: wrapper_obs,
            marginal_factor_id,
            reconstruct_expr,
            pruned_det_vars,
            certificate,
            rewrite,
        }));
    }

    Ok(None)
}

fn find_conjugate_prior(
    d: &Density<Constrained>,
    family: ConjugateFamily,
    var_id: VarId,
    plate_dim: Option<DimId>,
) -> Option<(&Factor, ExprId, Option<ExprId>)> {
    let expected_plates: Vec<DimId> = plate_dim.into_iter().collect();
    let expected_dist = match family {
        ConjugateFamily::BetaBinomial => DistFamily::Beta,
        ConjugateFamily::GammaPoisson => DistFamily::Gamma,
        ConjugateFamily::DirichletMultinomial => DistFamily::Dirichlet,
    };
    let mut found = None;
    for factor in &d.factors {
        if factor.plates != expected_plates {
            continue;
        }
        let FactorKind::Dist {
            family: fam,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
        else {
            continue;
        };
        if *fam != expected_dist {
            continue;
        }
        let target_matches = match plate_dim {
            None => is_direct_var_ref(d, *value, var_id),
            Some(pdim) => is_plate_gather(d, *value, var_id, pdim),
        };
        if !target_matches {
            continue;
        }
        let params = match family {
            ConjugateFamily::BetaBinomial | ConjugateFamily::GammaPoisson if args.len() == 2 => {
                (args[0], Some(args[1]))
            }
            ConjugateFamily::DirichletMultinomial if args.len() == 1 => (args[0], None),
            _ => continue,
        };
        if found.is_some() {
            return None;
        }
        found = Some((factor, params.0, params.1));
    }
    found
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn match_conjugate_obs(
    d: &Density<Constrained>,
    factor: &Factor,
    family: ConjugateFamily,
    var_id: VarId,
    plate_dim: Option<DimId>,
    event_dim: Option<DimId>,
    pruned_set: &BTreeSet<VarId>,
    data: Option<&BoundData>,
) -> Option<MatchedObs> {
    if factor.plates.len() > 1 {
        return None;
    }
    let obs_plate = factor.plates.first().copied();
    let missing_mask = match &factor.modifier {
        None => None,
        Some(DistModifier::Mi { is_missing }) => {
            if expr_uses_var(d, *is_missing, var_id)
                || !numenomics_cert::is_strictly_data_mask_opt(d, *is_missing, obs_plate)
            {
                return None;
            }
            Some(*is_missing)
        }
        Some(_) => return None,
    };
    let expected_obs_dist = match family {
        ConjugateFamily::BetaBinomial => DistFamily::Binomial,
        ConjugateFamily::GammaPoisson => DistFamily::Poisson,
        ConjugateFamily::DirichletMultinomial => DistFamily::Multinomial,
    };
    let FactorKind::Dist {
        family: fam,
        value,
        args,
        role: FactorRole::Observed,
    } = &factor.kind
    else {
        return None;
    };
    if *fam != expected_obs_dist {
        return None;
    }

    // Extract Stage::Data observation variable `y` matching `[obs_plate..., event_dim...]`.
    let obs_var = match obs_plate {
        None => extract_direct_var_ref(d, *value)?,
        Some(od) => extract_plate_gather_var(d, *value, od)?,
    };
    let mut expected_obs_dims: Vec<DimId> = obs_plate.into_iter().collect();
    if let Some(k_dim) = event_dim {
        expected_obs_dims.push(k_dim);
    }
    if !d.data_vars.iter().any(|v| {
        v.id == obs_var
            && matches!(v.ty.dtype, Dtype::Int | Dtype::Real)
            && v.ty.dims == expected_obs_dims
            && matches!(v.ty.stage, Stage::Static | Stage::Data)
    }) {
        return None;
    }

    match family {
        ConjugateFamily::BetaBinomial => {
            if args.len() != 2 {
                return None;
            }
            let (n_expr, p_expr) = (args[0], args[1]);
            if !is_strictly_data_expr_in_plate(d, n_expr, obs_plate) {
                return None;
            }
            let access = match_latent_access(
                d, p_expr, family, var_id, plate_dim, obs_plate, pruned_set, data,
            )?;
            Some(MatchedObs {
                factor_id: factor.id,
                span: factor.span,
                access,
                obs_plate,
                obs_var,
                aux_expr: Some(n_expr),
                missing_mask,
            })
        }
        ConjugateFamily::GammaPoisson => {
            if args.len() != 1 {
                return None;
            }
            let rate_expr = args[0];
            if let Some(access) = match_latent_access(
                d, rate_expr, family, var_id, plate_dim, obs_plate, pruned_set, data,
            ) {
                return Some(MatchedObs {
                    factor_id: factor.id,
                    span: factor.span,
                    access,
                    obs_plate,
                    obs_var,
                    aux_expr: None,
                    missing_mask,
                });
            }
            let ExprKind::Map {
                op: MapOp::Mul,
                args: margs,
            } = &d.exprs.get(rate_expr)?.kind
            else {
                return None;
            };
            if margs.len() != 2 {
                return None;
            }
            for &(exp_side, lam_side) in &[(margs[0], margs[1]), (margs[1], margs[0])] {
                if let Some(access) = match_latent_access(
                    d, lam_side, family, var_id, plate_dim, obs_plate, pruned_set, data,
                ) && is_strictly_data_expr_in_plate(d, exp_side, obs_plate)
                    && !expr_is_negative_const(d, exp_side)
                {
                    return Some(MatchedObs {
                        factor_id: factor.id,
                        span: factor.span,
                        access,
                        obs_plate,
                        obs_var,
                        aux_expr: Some(exp_side),
                        missing_mask,
                    });
                }
            }
            None
        }
        ConjugateFamily::DirichletMultinomial => {
            if args.len() != 1 {
                return None;
            }
            let access = match_latent_access(
                d, args[0], family, var_id, plate_dim, obs_plate, pruned_set, data,
            )?;
            Some(MatchedObs {
                factor_id: factor.id,
                span: factor.span,
                access,
                obs_plate,
                obs_var,
                aux_expr: None,
                missing_mask,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn match_latent_access(
    d: &Density<Constrained>,
    expr: ExprId,
    family: ConjugateFamily,
    var_id: VarId,
    plate_dim: Option<DimId>,
    obs_plate: Option<DimId>,
    pruned_set: &BTreeSet<VarId>,
    data: Option<&BoundData>,
) -> Option<ConjugateObsAccess> {
    match plate_dim {
        None => is_direct_var_ref(d, expr, var_id)
            .then_some(ConjugateObsAccess::Shared { obs_dim: obs_plate }),
        Some(pdim) => {
            let od = obs_plate?;
            if od == pdim && is_plate_gather(d, expr, var_id, pdim) {
                return Some(ConjugateObsAccess::DirectPlate);
            }
            if let ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } = d.exprs.get(expr)?.kind
                && dim == pdim
                && is_direct_var_ref(d, source, var_id)
                && let Some(idx_var) = extract_plate_gather_var(d, index, od)
                && d.data_vars.iter().any(|v| {
                    v.id == idx_var
                        && v.ty.dtype == Dtype::Index(pdim)
                        && v.ty.dims.as_slice() == [od]
                        && matches!(v.ty.stage, Stage::Static | Stage::Data)
                })
            {
                return Some(ConjugateObsAccess::IndexedMap {
                    obs_dim: od,
                    index_map_var: idx_var,
                });
            }
            if matches!(
                family,
                ConjugateFamily::BetaBinomial | ConjugateFamily::GammaPoisson
            ) && let Some(bound) = data
            {
                return match_unit_design_col_access(d, expr, var_id, pdim, od, pruned_set, bound);
            }
            None
        }
    }
}

fn resolve_dim_len_opt(d: &Density<Constrained>, dim: DimId, data: &BoundData) -> Option<usize> {
    let decl = d.dims.iter().find(|x| x.id == dim)?;
    match &decl.size {
        Size::Static(n) => Some(*n),
        Size::Dynamic(name) => data
            .dim_sizes
            .get(name)
            .or_else(|| data.dim_sizes.get(&decl.name))
            .copied(),
    }
}

fn is_zero_expr(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } => *v == 0.0,
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => *v == 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_some_and(|init| is_zero_expr(d, init, depth + 1)),
        ExprKind::Gather { source, .. } => is_zero_expr(d, *source, depth + 1),
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => is_zero_expr(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Add | MapOp::Sub,
            args,
        } if args.len() == 2 => {
            is_zero_expr(d, args[0], depth + 1) && is_zero_expr(d, args[1], depth + 1)
        }
        _ => false,
    }
}

fn strip_zero_and_pruned_aliases(
    d: &Density<Constrained>,
    mut expr: ExprId,
    pruned_set: &BTreeSet<VarId>,
) -> ExprId {
    for _ in 0..32 {
        let Some(node) = d.exprs.get(expr) else {
            break;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } if dims.is_empty() && pruned_set.contains(vid) => {
                if let Some(init) = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                {
                    expr = init;
                    continue;
                }
                break;
            }
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                if is_zero_expr(d, args[0], 0) {
                    expr = args[1];
                    continue;
                }
                if is_zero_expr(d, args[1], 0) {
                    expr = args[0];
                    continue;
                }
                break;
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 && is_zero_expr(d, args[1], 0) => {
                expr = args[0];
            }
            _ => break,
        }
    }
    expr
}

fn lookup_design_var_candidate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: DimId,
    pdim: DimId,
) -> Option<(VarId, bool)> {
    let check_ref = |e: ExprId, expect_tr: bool| -> Option<(VarId, bool)> {
        let vid = extract_direct_var_ref(d, e)?;
        if !is_strictly_data_design_var(d, vid) {
            return None;
        }
        let v = d
            .data_vars
            .iter()
            .chain(&d.deterministic_vars)
            .find(|v| v.id == vid)?;
        if v.ty.dtype != Dtype::Real {
            return None;
        }
        let expected = if expect_tr {
            [pdim, obs_dim]
        } else {
            [obs_dim, pdim]
        };
        (v.ty.dims.as_slice() == expected).then_some((vid, expect_tr))
    };
    if let Some(found) = check_ref(expr, false) {
        return Some(found);
    }
    if let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(expr).map(|n| &n.kind)
        && inputs.len() == 1
        && inputs[0].1.len() == 2
        && output.len() == 2
        && inputs[0].1[0] != inputs[0].1[1]
        && output[0] == inputs[0].1[1]
        && output[1] == inputs[0].1[0]
    {
        return check_ref(inputs[0].0, true);
    }
    None
}

#[allow(clippy::too_many_lines)]
fn match_unit_design_col_access(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    pdim: DimId,
    obs_dim: DimId,
    pruned_set: &BTreeSet<VarId>,
    data: &BoundData,
) -> Option<ConjugateObsAccess> {
    // Require concrete `K == 1` and `N >= 1`.
    if resolve_dim_len_opt(d, pdim, data) != Some(1) {
        return None;
    }
    let obs_len = resolve_dim_len_opt(d, obs_dim, data)?;
    if obs_len == 0 {
        return None;
    }

    let inner = strip_zero_and_pruned_aliases(d, expr, pruned_set);
    let node = d.exprs.get(inner)?;
    let is_obs_idx = |idx: ExprId| {
        matches!(
            d.exprs.get(idx).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == obs_dim
        )
    };

    let mut matched_design: Option<(VarId, bool)> = None;

    // Case A: `vec[i]` where `vec` is `(zeros +) X @ b` (or `b @ X` / `transpose(X) @ b`).
    if let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = &node.kind
        && *dim == obs_dim
        && is_obs_idx(*index)
    {
        let vec_e = strip_zero_and_pruned_aliases(d, *source, pruned_set);
        match d.exprs.get(vec_e).map(|n| &n.kind) {
            Some(ExprKind::Contract { inputs, output })
                if inputs.len() == 2 && output.len() == 1 =>
            {
                let out_lbl = output[0];
                let check = |(m_e, m_lbls): &(ExprId, Vec<u8>),
                             (v_e, v_lbls): &(ExprId, Vec<u8>)| {
                    if !is_direct_var_ref(d, *v_e, var_id)
                        || m_lbls.len() != 2
                        || v_lbls.len() != 1
                        || m_lbls[0] == m_lbls[1]
                    {
                        return None;
                    }
                    if m_lbls[0] == out_lbl && m_lbls[1] == v_lbls[0] {
                        return lookup_design_var_candidate(d, *m_e, obs_dim, pdim);
                    }
                    if m_lbls[0] == v_lbls[0] && m_lbls[1] == out_lbl {
                        let vid = extract_direct_var_ref(d, *m_e)?;
                        if !is_strictly_data_design_var(d, vid) {
                            return None;
                        }
                        let v = d
                            .data_vars
                            .iter()
                            .chain(&d.deterministic_vars)
                            .find(|v| v.id == vid)?;
                        return (v.ty.dtype == Dtype::Real
                            && v.ty.dims.as_slice() == [pdim, obs_dim])
                        .then_some((vid, true));
                    }
                    None
                };
                matched_design =
                    check(&inputs[0], &inputs[1]).or_else(|| check(&inputs[1], &inputs[0]));
            }
            Some(ExprKind::Reduce {
                op: ReduceOp::Sum,
                dims,
                arg,
            }) if dims.as_slice() == [pdim] => {
                if let Some(ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                }) = d.exprs.get(*arg).map(|n| &n.kind)
                    && args.len() == 2
                {
                    let check = |x_e: ExprId, v_e: ExprId| {
                        is_direct_var_ref(d, v_e, var_id)
                            .then(|| lookup_design_var_candidate(d, x_e, obs_dim, pdim))
                            .flatten()
                    };
                    matched_design = check(args[0], args[1]).or_else(|| check(args[1], args[0]));
                }
            }
            _ => {}
        }
    }

    // Case B: `X[i] @ b`, `b @ X[i]`, or `sum(X[i] * b, pdim)`.
    if matched_design.is_none() {
        let match_row = |row_e: ExprId| -> Option<(VarId, bool)> {
            let ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } = &d.exprs.get(row_e)?.kind
            else {
                return None;
            };
            if *dim != obs_dim || !is_obs_idx(*index) {
                return None;
            }
            if *axis == 0
                && let Some(found) = lookup_design_var_candidate(d, *source, obs_dim, pdim)
            {
                return Some(found);
            }
            if *axis == usize::from(pdim == obs_dim)
                && let Some(vid) = extract_direct_var_ref(d, *source)
                && is_strictly_data_design_var(d, vid)
                && d.data_vars.iter().chain(&d.deterministic_vars).any(|v| {
                    v.id == vid
                        && v.ty.dtype == Dtype::Real
                        && v.ty.dims.as_slice() == [pdim, obs_dim]
                })
            {
                return Some((vid, true));
            }
            None
        };
        match &node.kind {
            ExprKind::Contract { inputs, output } if inputs.len() == 2 && output.is_empty() => {
                let check = |(r_e, r_lbls): &(ExprId, Vec<u8>),
                             (v_e, v_lbls): &(ExprId, Vec<u8>)| {
                    if r_lbls.len() == 1
                        && v_lbls.len() == 1
                        && r_lbls[0] == v_lbls[0]
                        && is_direct_var_ref(d, *v_e, var_id)
                    {
                        match_row(*r_e)
                    } else {
                        None
                    }
                };
                matched_design =
                    check(&inputs[0], &inputs[1]).or_else(|| check(&inputs[1], &inputs[0]));
            }
            ExprKind::Reduce {
                op: ReduceOp::Sum,
                dims,
                arg,
            } if dims.as_slice() == [pdim] => {
                if let Some(ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                }) = d.exprs.get(*arg).map(|n| &n.kind)
                    && args.len() == 2
                {
                    let check = |r_e: ExprId, v_e: ExprId| {
                        is_direct_var_ref(d, v_e, var_id)
                            .then(|| match_row(r_e))
                            .flatten()
                    };
                    matched_design = check(args[0], args[1]).or_else(|| check(args[1], args[0]));
                }
            }
            _ => {}
        }
    }

    let (design_var, transposed) = matched_design?;

    // Strictly verify on concrete `BoundData` that EVERY entry of `X` equals `1.0`.
    let values = if let Some(dv) = d.data_vars.iter().find(|v| v.id == design_var) {
        data.reals.get(&dv.name)?.clone()
    } else {
        eval_thin_qr_design_matrix(d, design_var, obs_dim, pdim, transposed, data).ok()?
    };
    if values.len() != obs_len
        || !values
            .iter()
            .all(|&v| v.is_finite() && v.to_bits() == 1.0_f64.to_bits())
    {
        return None;
    }

    Some(ConjugateObsAccess::UnitDesignCol {
        obs_dim,
        design_var,
        transposed,
    })
}

fn lookup_any_var_name(d: &Density<Constrained>, vid: VarId) -> String {
    d.data_vars
        .iter()
        .chain(&d.deterministic_vars)
        .chain(&d.state_vars)
        .find(|v| v.id == vid)
        .map_or_else(|| format!("var_{}", vid.0), |v| v.name.clone())
}

fn lookup_dim_name(d: &Density<Constrained>, dim: DimId) -> String {
    d.dims
        .iter()
        .find(|dm| dm.id == dim)
        .map_or_else(|| format!("dim_{}", dim.0), |dm| dm.name.clone())
}

fn lookup_data_var_name(d: &Density<Constrained>, vid: VarId) -> String {
    d.data_vars
        .iter()
        .find(|v| v.id == vid)
        .map_or_else(|| format!("data_{}", vid.0), |v| v.name.clone())
}

fn extract_direct_var_ref(d: &Density<Constrained>, expr: ExprId) -> Option<VarId> {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => Some(*vid),
        _ => None,
    }
}

fn is_direct_var_ref(d: &Density<Constrained>, expr: ExprId, var_id: VarId) -> bool {
    extract_direct_var_ref(d, expr) == Some(var_id)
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
        atom: Atom::PlateIndex(pdim),
        ..
    } = d.exprs.get(index)?.kind
    else {
        return None;
    };
    (pdim == dim)
        .then(|| extract_direct_var_ref(d, source))
        .flatten()
}

fn is_plate_gather(d: &Density<Constrained>, expr: ExprId, var_id: VarId, dim: DimId) -> bool {
    extract_plate_gather_var(d, expr, dim) == Some(var_id)
}

fn expr_const_f64(d: &Density<Constrained>, expr: ExprId) -> Option<f64> {
    let mut visited = Vec::new();
    expr_const_f64_inner(d, expr, &mut visited, 0)
}

fn expr_const_f64_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
    depth: usize,
) -> Option<f64> {
    if depth > 32 {
        return None;
    }
    match d.exprs.get(expr).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } if v.is_finite() => Some(*v),
        #[allow(clippy::cast_precision_loss)]
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => Some(*v as f64),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if visited.contains(vid) {
                return None;
            }
            let init = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)?;
            visited.push(*vid);
            let res = expr_const_f64_inner(d, init, visited, depth + 1);
            visited.pop();
            res
        }
        ExprKind::Gather { source, .. } => expr_const_f64_inner(d, *source, visited, depth + 1),
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => expr_const_f64_inner(d, args[0], visited, depth + 1).map(|v| -v),
        ExprKind::Map {
            op: MapOp::Expand(_),
            args,
        } if args.len() == 1 => expr_const_f64_inner(d, args[0], visited, depth + 1),
        _ => None,
    }
}

fn is_const_real(d: &Density<Constrained>, expr: ExprId, expected: f64) -> bool {
    expr_const_f64(d, expr).is_some_and(|v| v.to_bits() == expected.to_bits())
}

fn expr_is_negative_const(d: &Density<Constrained>, expr: ExprId) -> bool {
    expr_const_f64(d, expr).is_some_and(|v| v < 0.0)
}

#[derive(Debug, Clone, Copy, Default)]
struct ConjSupportBounds {
    lo: Option<f64>,
    hi: Option<f64>,
    lo_open_state: bool,
    hi_open_state: bool,
}

#[allow(clippy::too_many_lines)]
fn expr_support_bounds(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
    depth: usize,
) -> ConjSupportBounds {
    if depth > 32 {
        return ConjSupportBounds::default();
    }
    if let Some(c) = expr_const_f64(d, expr) {
        return ConjSupportBounds {
            lo: Some(c),
            hi: Some(c),
            lo_open_state: false,
            hi_open_state: false,
        };
    }
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => {
            if let Some(v) = d.state_vars.iter().find(|v| v.id == *vid) {
                return match v.ty.support {
                    Support::Lower(lo) => {
                        let lo_v = expr_const_f64(d, lo);
                        ConjSupportBounds {
                            lo: lo_v,
                            hi: None,
                            lo_open_state: lo_v.is_some(),
                            hi_open_state: false,
                        }
                    }
                    Support::Upper(hi) => {
                        let hi_v = expr_const_f64(d, hi);
                        ConjSupportBounds {
                            lo: None,
                            hi: hi_v,
                            lo_open_state: false,
                            hi_open_state: hi_v.is_some(),
                        }
                    }
                    Support::Interval(lo, hi) => {
                        if let (Some(a), Some(b)) = (expr_const_f64(d, lo), expr_const_f64(d, hi))
                            && b > a
                        {
                            ConjSupportBounds {
                                lo: Some(a),
                                hi: Some(b),
                                lo_open_state: true,
                                hi_open_state: true,
                            }
                        } else {
                            ConjSupportBounds::default()
                        }
                    }
                    Support::Simplex(_) => ConjSupportBounds {
                        lo: Some(0.0),
                        hi: Some(1.0),
                        lo_open_state: true,
                        hi_open_state: false,
                    },
                    _ => ConjSupportBounds::default(),
                };
            }
            if let Some(v) = d.data_vars.iter().find(|v| v.id == *vid) {
                return match v.ty.support {
                    Support::Lower(lo) => ConjSupportBounds {
                        lo: expr_const_f64(d, lo),
                        hi: None,
                        lo_open_state: false,
                        hi_open_state: false,
                    },
                    Support::Upper(hi) => ConjSupportBounds {
                        lo: None,
                        hi: expr_const_f64(d, hi),
                        lo_open_state: false,
                        hi_open_state: false,
                    },
                    Support::Interval(lo, hi) => {
                        if let (Some(a), Some(b)) = (expr_const_f64(d, lo), expr_const_f64(d, hi))
                            && b > a
                        {
                            ConjSupportBounds {
                                lo: Some(a),
                                hi: Some(b),
                                lo_open_state: false,
                                hi_open_state: false,
                            }
                        } else {
                            ConjSupportBounds::default()
                        }
                    }
                    _ => ConjSupportBounds::default(),
                };
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                if visited.contains(vid) {
                    return ConjSupportBounds::default();
                }
                visited.push(*vid);
                let res = expr_support_bounds(d, init, visited, depth + 1);
                visited.pop();
                return res;
            }
            ConjSupportBounds::default()
        }
        Some(ExprKind::Gather { source, .. }) => {
            expr_support_bounds(d, *source, visited, depth + 1)
        }
        _ => ConjSupportBounds::default(),
    }
}

fn is_strictly_positive_conjugate(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    let mut visited = Vec::new();
    is_strictly_positive_conjugate_inner(d, expr, &mut visited, depth)
}

#[allow(clippy::too_many_lines)]
fn is_strictly_positive_conjugate_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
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
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if let Some(v) = d.state_vars.iter().find(|v| v.id == *vid) {
                return match v.ty.support {
                    Support::Lower(lo) => expr_const_f64(d, lo).is_some_and(|c| c >= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (expr_const_f64(d, lo), expr_const_f64(d, hi)),
                        (Some(a), Some(b)) if a >= 0.0 && b > a
                    ),
                    Support::Simplex(_) | Support::PositiveOrdered(_) => true,
                    _ => false,
                };
            }
            if let Some(v) = d.data_vars.iter().find(|v| v.id == *vid) {
                return match v.ty.support {
                    Support::Lower(lo) => expr_const_f64(d, lo).is_some_and(|c| c > 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (expr_const_f64(d, lo), expr_const_f64(d, hi)),
                        (Some(a), Some(b)) if a > 0.0 && b > a
                    ),
                    _ => false,
                };
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let ok = is_strictly_positive_conjugate_inner(d, init, visited, depth + 1);
                visited.pop();
                return ok;
            }
            false
        }
        ExprKind::Gather { source, .. } => {
            is_strictly_positive_conjugate_inner(d, *source, visited, depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid,
            ..
        } => numenomics_cert::is_circulant_positive_expr(d, expr),
        ExprKind::Map {
            op: MapOp::Sqrt | MapOp::Inv | MapOp::Expand(_),
            args,
        } => {
            args.len() == 1 && is_strictly_positive_conjugate_inner(d, args[0], visited, depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Mul | MapOp::Div | MapOp::Add,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_conjugate_inner(d, args[0], visited, depth + 1)
                && is_strictly_positive_conjugate_inner(d, args[1], visited, depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            let a_const = expr_const_f64(d, args[0]);
            let b_const = expr_const_f64(d, args[1]);
            if let (Some(a_c), Some(b_c)) = (a_const, b_const) {
                return a_c > b_c;
            }
            if let Some(a_c) = a_const {
                let b_bounds = expr_support_bounds(d, args[1], visited, depth + 1);
                if let Some(b_hi) = b_bounds.hi {
                    return a_c > b_hi || (b_bounds.hi_open_state && a_c >= b_hi);
                }
            }
            if let Some(b_c) = b_const {
                let a_bounds = expr_support_bounds(d, args[0], visited, depth + 1);
                if let Some(a_lo) = a_bounds.lo {
                    return a_lo > b_c || (a_bounds.lo_open_state && a_lo >= b_c);
                }
            }
            false
        }
        ExprKind::Map {
            op: MapOp::Pow,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_conjugate_inner(d, args[0], visited, depth + 1)
                && expr_const_f64(d, args[1]).is_some()
        }
        ExprKind::Map {
            op: MapOp::Select,
            args,
        } => {
            args.len() == 3
                && is_strictly_positive_conjugate_inner(d, args[1], visited, depth + 1)
                && is_strictly_positive_conjugate_inner(d, args[2], visited, depth + 1)
        }
        ExprKind::Call { kernel, args }
            if kernel.0 == numenomics_model::VEC_LIKE_KERNEL && args.len() >= 2 =>
        {
            args[1..]
                .iter()
                .all(|&a| is_strictly_positive_conjugate_inner(d, a, visited, depth + 1))
        }
        _ => false,
    }
}

fn expr_plate_indices_subset(
    d: &Density<Constrained>,
    expr: ExprId,
    allowed: Option<DimId>,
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
        } => allowed == Some(*dim),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_none_or(|init| expr_plate_indices_subset(d, init, allowed, depth + 1)),
        ExprKind::Atom { .. } => true,
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| expr_plate_indices_subset(d, a, allowed, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .all(|&a| expr_plate_indices_subset(d, a, allowed, depth + 1))
                && numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_none_or(|ode| expr_plate_indices_subset(d, ode.rhs, allowed, depth + 1))
                && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_none_or(|alg| {
                        expr_plate_indices_subset(d, alg.residual, allowed, depth + 1)
                    })
        }
        ExprKind::Gather { source, index, .. } => {
            expr_plate_indices_subset(d, *source, allowed, depth + 1)
                && expr_plate_indices_subset(d, *index, allowed, depth + 1)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(e, _)| expr_plate_indices_subset(d, e, allowed, depth + 1)),
        _ => false,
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
        _ => None,
    }
}

fn is_strictly_data_expr_in_plate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: Option<DimId>,
) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        obs_plate: Option<DimId>,
        visited: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_) | Atom::Fill { .. },
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => obs_plate == Some(*p),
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
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                    .and_then(|v| v.init)
                    .is_some_and(|init| walk(d, init, obs_plate, visited));
                visited.pop();
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                *source < expr
                    && *index < expr
                    && walk(d, *source, obs_plate, visited)
                    && walk(d, *index, obs_plate, visited)
            }
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| a < expr && walk(d, a, obs_plate, visited)),
            _ => false,
        }
    }
    let mut visited = Vec::new();
    walk(d, expr, obs_plate, &mut visited)
        && expr_rank(d, expr, 0) == Some(0)
        && expr_plate_indices_subset(d, expr, obs_plate, 0)
}

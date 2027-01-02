//! Untrusted Pass 5 automatic Gaussian non-centering discovery and
//! certificate-emitting reparameterization (`theta[g] = mu + tau * z[g]`).

use crate::logquad::{
    collect_expr_vars, expr_uses_var, factor_uses_var, is_positive_expr, support_bounds_use_var,
};
use crate::runtime::BoundData;
use numenomics_cert::{
    CertError, CertWitness, NonCenterWitness, PartialCenterWitness, RULE_NON_CENTER,
    RULE_PARTIAL_CENTER, RewriteCertificate, THEOREM_NON_CENTER, THEOREM_PARTIAL_CENTER,
    verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, DistModifier, Dtype,
    Evidence, ExprId, ExprKind, ExprStore, Factor, FactorId, FactorKind, FactorRole, Kernel,
    KernelId, KernelKind, Literal, MapOp, PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL,
    PotentialRole, Rewrite, RuleId, Size, SourceSpan, Stage, Support, VarDecl, VarId, VarKind,
};
use std::collections::BTreeSet;

/// Discovered and certified Pass 5 Gaussian non-centering rewrite.
#[derive(Debug, Clone)]
pub struct NonCenterRewrite {
    /// Original centered hierarchical latent variable name (e.g., `"alpha"`).
    pub centered_name: String,
    /// Original centered variable ID (becomes deterministic in `post`).
    pub centered_var: VarId,
    /// Fresh standardized latent variable name (e.g., `"alpha_z"`, or `"alpha_z_1"` on collision).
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
    /// Plate-free location expression `mu` (scalar or `[plate_dim]` vector in `post.exprs`).
    pub loc: ExprId,
    /// Plate-free scale expression `tau` (scalar or `[plate_dim]` vector in `post.exprs`).
    pub scale: ExprId,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

struct Candidate {
    var_idx: usize,
    var_id: VarId,
    plate_dim: DimId,
    prior_factor_id: FactorId,
    prior_span: SourceSpan,
    raw_loc: ExprId,
    raw_scale: ExprId,
}

#[derive(Debug, Clone, Copy)]
enum VectorizedExpr {
    /// Expression is plate-free (scalar inside the plate).
    Scalar(ExprId),
    /// Expression has been rewritten into a plate-free 1D tensor over `[plate_dim]`.
    Vector(ExprId),
}

impl VectorizedExpr {
    const fn expr_id(self) -> ExprId {
        match self {
            Self::Scalar(id) | Self::Vector(id) => id,
        }
    }
}

/// Attempts Pass 5 automatic non-centering on one surviving hierarchical Gaussian
/// variable in `pre` whose scale depends on a latent parameter (funnel geometry).
///
/// Emits a [`RewriteCertificate`] and immediately replays it through the trusted
/// [`verify_certificate`] checker before returning `Evidence::Proved`.
///
/// For callers that also have model-level `emits` or eliminated variable names to avoid,
/// prefer [`non_center_one_with_reserved`].
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
pub fn non_center_one(
    pre: &Density<Constrained>,
    already_non_centered: &[VarId],
) -> Result<Option<NonCenterRewrite>, CertError> {
    non_center_one_with_reserved(pre, already_non_centered, &[])
}

/// Like [`non_center_one`], additionally guaranteeing that the freshly allocated
/// standardized auxiliary variable name does not collide with any name in `reserved_names`
/// (such as `model.vars` or `model.emits`).
///
/// When multiple hierarchical levels are eligible (e.g., `v[h] ~ normal(mu, t1)` and
/// `u[j] ~ normal(v[h[j]], t2)`), selects a parent-first candidate in topological order
/// so deterministic reconstruction bindings and downstream audits always evaluate parents
/// before children.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn non_center_one_with_reserved(
    pre: &Density<Constrained>,
    already_non_centered: &[VarId],
    reserved_names: &[&str],
) -> Result<Option<NonCenterRewrite>, CertError> {
    let mut candidates = Vec::new();
    for (var_idx, var) in pre.state_vars.iter().enumerate() {
        if already_non_centered.contains(&var.id) {
            continue;
        }
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];

        // Find matching unmodified Gaussian prior `theta[g] ~ normal(loc, scale)`.
        let Some((prior_factor, raw_loc, raw_scale)) = find_prior_normal(pre, var.id, plate_dim)
        else {
            continue;
        };

        // Ensure `loc`, `scale`, and other variables' support bounds do not reference `var.id`.
        if expr_uses_var(pre, raw_loc, var.id)
            || expr_uses_var(pre, raw_scale, var.id)
            || support_bounds_use_var(pre, var.id)
        {
            continue;
        }

        // Only fire automatically on funnel geometry: `scale` must be algebraically positive
        // AND depend on a surviving latent parameter (e.g., `tau` or `sigma_u`).
        if !is_positive_expr(pre, raw_scale) || !expr_depends_on_state_var(pre, raw_scale) {
            continue;
        }

        // Ensure any `PlateIndex(plate_dim)` in `loc` or `scale` can be lifted cleanly
        // into a plate-free 1D expression over `[plate_dim]` (and reject foreign plate indices).
        if !can_vectorize_plate_expr(pre, raw_loc, plate_dim)
            || !can_vectorize_plate_expr(pre, raw_scale, plate_dim)
        {
            continue;
        }

        candidates.push(Candidate {
            var_idx,
            var_id: var.id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            prior_span: prior_factor.span,
            raw_loc,
            raw_scale,
        });
    }

    if candidates.is_empty() {
        return Ok(None);
    }

    // Topological parent-first selection: prefer the first candidate whose `loc` and `scale`
    // do not depend on any other eligible candidate in `pre.state_vars`.
    let candidate_ids: BTreeSet<VarId> = candidates.iter().map(|c| c.var_id).collect();
    let chosen = candidates
        .iter()
        .find(|cand| {
            let mut deps = Vec::new();
            collect_expr_vars(pre, cand.raw_loc, &mut deps);
            collect_expr_vars(pre, cand.raw_scale, &mut deps);
            !deps
                .iter()
                .any(|vid| *vid != cand.var_id && candidate_ids.contains(vid))
        })
        .unwrap_or(&candidates[0]);

    let var = &pre.state_vars[chosen.var_idx];
    let plate_dim = chosen.plate_dim;
    let raw_loc = chosen.raw_loc;
    let raw_scale = chosen.raw_scale;

    // Allocate fresh `VarId`, `FactorId`, and non-colliding auxiliary name.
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
    let z_name = allocate_fresh_z_name(pre, &var.name, reserved_names);
    let z_decl = VarDecl {
        id: next_var_id,
        name: z_name.clone(),
        kind: VarKind::Param,
        ty: var.ty.clone(),
        init: None,
        internal: false,
        span: var.span,
    };

    // Construct post-rewrite `Density<Constrained>`.
    let mut post = pre.clone();
    if let Some(slot) = post.state_vars.iter_mut().find(|v| v.id == var.id) {
        *slot = z_decl;
    }

    // Lift any `PlateIndex(plate_dim)` in `raw_loc` / `raw_scale` into plate-free
    // scalar or `[plate_dim]` vector expressions in `post.exprs` (no-op when already plate-free).
    // These lifted expressions are stored directly in `post.deterministic_vars` so that
    // `post_constrained` has zero dangling `PlateIndex` nodes and `numenomics-cert` verifies them.
    let Some(vec_loc) = vectorize_plate_expr(&mut post.exprs, pre, raw_loc, plate_dim) else {
        return Ok(None);
    };
    let Some(vec_scale) = vectorize_plate_expr(&mut post.exprs, pre, raw_scale, plate_dim) else {
        return Ok(None);
    };
    let vec_loc = vec_loc.expr_id();
    let vec_scale = vec_scale.expr_id();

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
            args: vec![vec_scale, z_ref],
        },
        span,
    );
    let affine_init = post.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![vec_loc, scaled_z],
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
        chosen.prior_span,
    );
    let z_g = post.exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: plate_dim,
            axis: 0,
            index: p_idx,
        },
        chosen.prior_span,
    );
    let zero = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        chosen.prior_span,
    );
    let one = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        chosen.prior_span,
    );
    post.factors.retain(|f| f.id != chosen.prior_factor_id);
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
        span: chosen.prior_span,
    });

    let witness = NonCenterWitness {
        centered_var: var.id,
        non_centered_var: next_var_id,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        std_prior_factor_id: next_factor_id,
        loc: raw_loc,
        scale: raw_scale,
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
        spans: vec![chosen.prior_span],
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

    Ok(Some(NonCenterRewrite {
        centered_name: var.name.clone(),
        centered_var: var.id,
        non_centered_name: z_name,
        non_centered_var: next_var_id,
        plate_dim_name,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        std_prior_factor_id: next_factor_id,
        loc: vec_loc,
        scale: vec_scale,
        certificate: cert,
        rewrite,
    }))
}

/// Discovered and certified Pass 5 continuous per-group partial centering rewrite
/// (`theta[g] = mu + sigma^(alpha_g) * z[g]`, `z[g] ~ N(0, sigma^(2 * (1 - alpha_g)))`,
/// `alpha_g in [0, 1]`), matching `NumenomicsPPL.partialCenter_hierarchical_sound`
/// (`pudding@8c71b251`).
#[derive(Debug, Clone)]
pub struct PartialCenterRewrite {
    /// Original centered hierarchical latent variable name (e.g., `"alpha"`).
    pub centered_name: String,
    /// Original centered variable ID (becomes deterministic in `post`).
    pub centered_var: VarId,
    /// Fresh partially centered latent variable name (e.g., `"alpha_pc"`).
    pub partial_name: String,
    /// Fresh partially centered latent variable ID (`z[g] ~ N(0, sigma^(2 * (1 - alpha_g)))`).
    pub partial_var: VarId,
    /// Plate dimension name (e.g., `"School"`).
    pub plate_dim_name: String,
    /// Plate dimension ID.
    pub plate_dim: DimId,
    /// Original centered Gaussian prior factor ID.
    pub prior_factor_id: FactorId,
    /// Replacement partial-centering prior potential factor ID in `post.factors`.
    pub partial_prior_factor_id: FactorId,
    /// Plate-free location expression `mu` in `post.exprs`.
    pub loc: ExprId,
    /// Plate-free scale expression `sigma` in `post.exprs`.
    pub scale: ExprId,
    /// Per-group centering exponents `alpha_g in [0, 1]` (length 1 for uniform or `G` per group).
    pub alphas: Vec<f64>,
    /// When `true`, `pre` started from non-centered `z ~ normal(0, 1)` (`r = scale * z`),
    /// so `z[g] = scale^{-(1 - alpha_g)} * zeta[g]` with log-Jacobian `-sum_g (1 - alpha_g) ln(scale)`.
    pub from_non_centered: bool,
    /// Optional leading unit dimension `M_1` (`== 1`) for 2D `brms` non-centered `z_1[M_1, N_1]`.
    pub unit_leading_dim: Option<DimId>,
    /// Optional deterministic random-effect variable `r_1_1 = scale * z([0])` simplified in `post`.
    pub scaled_det_var: Option<VarId>,
    /// Verified rewrite certificate (`NumenomicsPPL.partialCenter_hierarchical_sound`).
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Shared zero-overhead production admission gate for Pass 5 data-informed partial centering
/// (`NumenomicsPlan.DiffRef.checkPartialCentering`, `pudding@8c71b251`).
///
/// Validates rational scaling `alpha = alpha_num / alpha_den in [0, 1]` and structural
/// Gaussian-parent / positive-scale / no-support-bound-reference preconditions for
/// [`partial_center_one_with_alphas`] and the offline Lean↔Rust differential checker
/// (`check-structural`).
#[inline]
#[must_use]
pub const fn check_partial_centering_production_gate(
    input: &numenomics_cert::PartialCenteringInput,
) -> bool {
    input.alpha_den > 0
        && input.alpha_num <= input.alpha_den
        && input.gaussian_parent
        && input.scale_positive
        && !input.support_bounds_ref_var
}

/// Exact centered partial-centering log-Jacobian `+sum_g alpha_g * ln(sigma)` matching
/// `NumenomicsPPL.partialCenter_log_abs_jac` (`V010StructuralPasses.lean` Section 3.2).
///
/// Note: for non-centered `brms` blocks (`from_non_centered == true`, where
/// `z[g] = sigma^{-(1 - alpha_g)} * zeta[g]`), the corresponding log-Jacobian is
/// `-sum_g (1 - alpha_g) * ln(sigma)`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn partial_center_log_abs_jac(sigma: f64, alphas: &[f64], group_count: usize) -> f64 {
    let ln_s = sigma.ln();
    if alphas.len() == 1 {
        (group_count as f64) * alphas[0] * ln_s
    } else {
        alphas.iter().take(group_count).map(|&a| a * ln_s).sum()
    }
}

/// Attempts Pass 5 continuous partial centering (`alpha_g in [0, 1]`) on one surviving
/// hierarchical Gaussian variable in `pre`, estimating per-group `alpha_g` via the closed-form
/// empirical group information ratio `alpha_g = 1 / (1 + tau_hat^2 * I_g)` from `data`.
///
/// Handles both:
/// 1. Centered hierarchical blocks `theta[g] ~ normal(loc, scale)` (choosing `alpha_g in [0, 1]`),
/// 2. `brms`-style non-centered hierarchical GLMM blocks `z_1[j] ~ normal(0, 1)` or 2D
///    `z_1[i, j] ~ normal(0, 1)` (`M_1 == 1`) with `r_1_1 = sd_1[0] * z_1([0])` when group
///    Fisher information warrants partial centering (`any alpha_g < 1.0`).
///
/// # Errors
/// Returns [`CertError`] if the emitted certificate fails trusted replay verification.
pub fn partial_center_one_with_data(
    pre: &Density<Constrained>,
    data: &BoundData,
    already_done: &[VarId],
    reserved_names: &[&str],
) -> Result<Option<PartialCenterRewrite>, CertError> {
    if let Some(chosen) = select_non_center_candidate(pre, already_done) {
        let alphas = estimate_partial_centering_alphas(pre, chosen.var_id, chosen.plate_dim, data)
            .unwrap_or_else(|| vec![1.0]);
        return build_partial_center_rewrite(pre, &chosen, &alphas, reserved_names);
    }
    if let Some((nc_cand, alphas)) = select_brms_non_centered_candidate(pre, data, already_done) {
        return build_brms_non_centered_partial_center_rewrite(
            pre,
            &nc_cand,
            &alphas,
            reserved_names,
        );
    }
    Ok(None)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn partial_center_alpha_to_rational_gate(alpha: f64) -> (u64, u64) {
    if !alpha.is_finite() || alpha < 0.0 {
        (0, 0)
    } else if alpha > 1.0 {
        (2, 1)
    } else {
        const SCALE: u64 = 1_000_000;
        ((alpha * 1_000_000.0_f64).round() as u64, SCALE)
    }
}

/// Attempts Pass 5 continuous partial centering on one surviving hierarchical Gaussian variable
/// in `pre` using explicit centering exponents `alphas` (length 1 for uniform scalar `alpha`,
/// or length `G` for per-group `alpha_g`, all finite in `[0.0, 1.0]`).
///
/// # Errors
/// Returns [`CertError`] if `alphas` is empty / out of `[0, 1]` or certificate replay fails.
pub fn partial_center_one_with_alphas(
    pre: &Density<Constrained>,
    already_done: &[VarId],
    reserved_names: &[&str],
    alphas: &[f64],
) -> Result<Option<PartialCenterRewrite>, CertError> {
    if alphas.is_empty()
        || !alphas.iter().all(|&a| {
            let (alpha_num, alpha_den) = partial_center_alpha_to_rational_gate(a);
            check_partial_centering_production_gate(&numenomics_cert::PartialCenteringInput {
                alpha_num,
                alpha_den,
                gaussian_parent: true,
                scale_positive: true,
                support_bounds_ref_var: false,
            })
        })
    {
        return Err(CertError::InvalidPartialCenter(
            "partial-centering alphas must be non-empty, finite, and in [0, 1]".into(),
        ));
    }
    let Some(chosen) = select_non_center_candidate(pre, already_done) else {
        return Ok(None);
    };
    build_partial_center_rewrite(pre, &chosen, alphas, reserved_names)
}

/// Estimates per-group continuous centering exponents `alpha_g in [0, 1]` via closed-form
/// empirical Fisher information ratios `alpha_g = 1 / (1 + tau_hat^2 * I_g)`:
/// - Data-rich groups (`tau_hat^2 * I_g >> 1`) approach centered (`alpha_g -> 0`).
/// - Data-poor / sparse groups (`tau_hat^2 * I_g << 1`) approach non-centered (`alpha_g -> 1`).
///
/// Supports `Normal`, `StudentT`, `BernoulliLogit`, `BinomialLogit`, and `PoissonLog`
/// observation likelihoods with optional `Stage::Data` `| mi(mask)` missingness indicators and
/// `Stage::Data` per-observation multipliers (`r_1_1[J_1[i]] * Z_1_1[i]`). Fails closed (`None`)
/// if any observed factor uses a parameter-dependent multiplier or mask.
#[must_use]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn estimate_partial_centering_alphas(
    pre: &Density<Constrained>,
    var_id: VarId,
    plate_dim: DimId,
    data: &BoundData,
) -> Option<Vec<f64>> {
    let g_len = resolve_dim_len_opt(pre, plate_dim, data)?;
    if g_len == 0 {
        return None;
    }

    for f in &pre.factors {
        if !factor_uses_var(pre, f, var_id) {
            continue;
        }
        if f.plates.len() != 1 {
            continue;
        }
        let FactorKind::Dist {
            family,
            value,
            args,
            role: FactorRole::Observed,
        } = &f.kind
        else {
            continue;
        };
        if !matches!(
            family,
            DistFamily::Normal
                | DistFamily::StudentT
                | DistFamily::BernoulliLogit
                | DistFamily::BinomialLogit
                | DistFamily::PoissonLog
        ) {
            continue;
        }
        let obs_plate = f.plates[0];
        let obs_len = resolve_dim_len_opt(pre, obs_plate, data)?;
        if obs_len == 0 {
            continue;
        }

        // Handle optional `Stage::Data` `| mi(mask)` modifier; reject unsupported modifiers.
        let active_mask: Vec<bool> = match &f.modifier {
            None => vec![true; obs_len],
            Some(DistModifier::Mi { is_missing }) => {
                let mut mask = Vec::with_capacity(obs_len);
                for i in 0..obs_len {
                    let mv =
                        eval_strict_data_scalar_at(pre, *is_missing, Some(obs_plate), i, data)?;
                    mask.push(mv == 0.0);
                }
                mask
            }
            Some(_) => return None,
        };

        // Extract observed variable name `y`.
        let obs_var_id = extract_simple_plate_gather_var(pre, *value, obs_plate)?;
        let obs_var_name = &pre.data_vars.iter().find(|v| v.id == obs_var_id)?.name;

        // Check linear predictor (`args[1]` for StudentT / BinomialLogit, `args[0]` otherwise).
        let loc_arg_idx = usize::from(matches!(
            family,
            DistFamily::StudentT | DistFamily::BinomialLogit
        ));
        let Some(&loc_arg) = args.get(loc_arg_idx) else {
            continue;
        };
        // Reject if `var_id` appears in non-linear-predictor arguments (e.g. trials or scale).
        for (idx, &arg) in args.iter().enumerate() {
            if idx != loc_arg_idx && expr_uses_var(pre, arg, var_id) {
                return None;
            }
        }
        let (group_idx, mults) = match extract_group_indices_and_multipliers(
            pre, loc_arg, var_id, plate_dim, obs_plate, obs_len, g_len, data, 0,
        ) {
            GroupExtract::Matched { group_idx, mults } => (group_idx, mults),
            GroupExtract::Invalid => return None,
            GroupExtract::NotFound => continue,
        };

        let y_vals: Vec<f64> = if let Some(rv) = data.reals.get(obs_var_name) {
            rv.clone()
        } else if let Some(iv) = data.ints.get(obs_var_name) {
            iv.iter().map(|&v| v as f64).collect()
        } else {
            continue;
        };
        if y_vals.len() != obs_len {
            continue;
        }
        if !y_vals
            .iter()
            .zip(&active_mask)
            .all(|(&v, &act)| !act || v.is_finite())
        {
            continue;
        }

        match family {
            DistFamily::Normal | DistFamily::StudentT => {
                // Try known per-observation scales `se[i]`; otherwise estimate within-group variance.
                let sd_arg_idx = if *family == DistFamily::StudentT {
                    2
                } else {
                    1
                };
                let known_se = args.get(sd_arg_idx).and_then(|&sd_expr| {
                    extract_known_obs_scales(pre, sd_expr, obs_plate, obs_len, data)
                });

                let mut prec = vec![0.0_f64; g_len];
                let mut weighted_y = vec![0.0_f64; g_len];
                let mut counts = vec![0usize; g_len];
                let mut sum_z2 = vec![0.0_f64; g_len];
                let mut sum_y = vec![0.0_f64; g_len];

                if let Some(sds) = known_se {
                    for i in 0..obs_len {
                        if !active_mask[i] {
                            continue;
                        }
                        let g = group_idx[i];
                        let z2 = mults[i] * mults[i];
                        let w = z2 / (sds[i] * sds[i]);
                        prec[g] += w;
                        weighted_y[g] += w * y_vals[i];
                        counts[g] += 1;
                    }
                    let mut active_means = Vec::new();
                    let mut mean_inv_prec = 0.0_f64;
                    for g in 0..g_len {
                        if prec[g] > 0.0 {
                            active_means.push(weighted_y[g] / prec[g]);
                            mean_inv_prec += 1.0 / prec[g];
                        }
                    }
                    let tau2 = empirical_between_var(&active_means, mean_inv_prec, 1e-2);
                    return Some(
                        prec.into_iter()
                            .map(|ig| (1.0 / (1.0 + tau2 * ig)).clamp(0.0, 1.0))
                            .collect(),
                    );
                }

                // Unknown shared sigma_y: compute empirical within-group variance + between-group variance.
                for i in 0..obs_len {
                    if !active_mask[i] {
                        continue;
                    }
                    let g = group_idx[i];
                    counts[g] += 1;
                    sum_z2[g] += mults[i] * mults[i];
                    sum_y[g] += y_vals[i];
                }
                let mut group_means = vec![0.0_f64; g_len];
                let mut active_means = Vec::new();
                for g in 0..g_len {
                    if counts[g] > 0 {
                        group_means[g] = sum_y[g] / (counts[g] as f64);
                        active_means.push(group_means[g]);
                    }
                }
                let mut ss_within = 0.0_f64;
                let mut df_within = 0usize;
                for i in 0..obs_len {
                    if !active_mask[i] {
                        continue;
                    }
                    let g = group_idx[i];
                    if counts[g] > 1 {
                        let d = y_vals[i] - group_means[g];
                        ss_within += d * d;
                    }
                }
                for &c in &counts {
                    if c > 1 {
                        df_within += c - 1;
                    }
                }
                let s2_y = if df_within > 0 {
                    (ss_within / (df_within as f64)).max(1e-4)
                } else {
                    1.0
                };
                let mut mean_sampling_var = 0.0_f64;
                for &c in &counts {
                    if c > 0 {
                        mean_sampling_var += s2_y / (c as f64);
                    }
                }
                let tau2 = empirical_between_var(&active_means, mean_sampling_var, 1e-2);
                return Some(
                    sum_z2
                        .into_iter()
                        .map(|z2| {
                            let ig = z2 / s2_y;
                            (1.0 / (1.0 + tau2 * ig)).clamp(0.0, 1.0)
                        })
                        .collect(),
                );
            }
            DistFamily::BernoulliLogit => {
                let mut ones = vec![0.0_f64; g_len];
                let mut total = vec![0.0_f64; g_len];
                let mut sum_z2 = vec![0.0_f64; g_len];
                for i in 0..obs_len {
                    if !active_mask[i] {
                        continue;
                    }
                    let g = group_idx[i];
                    total[g] += 1.0;
                    sum_z2[g] += mults[i] * mults[i];
                    ones[g] += y_vals[i];
                }
                let mut fisher = vec![0.0_f64; g_len];
                let mut active_logits = Vec::new();
                let mut sum_inv_info = 0.0_f64;
                for g in 0..g_len {
                    if total[g] > 0.0 {
                        let p_hat = (ones[g] + 0.5) / (total[g] + 1.0);
                        let info = sum_z2[g] * p_hat * (1.0 - p_hat);
                        fisher[g] = info;
                        active_logits.push((p_hat / (1.0 - p_hat)).ln());
                        sum_inv_info += 1.0 / (info + 0.25);
                    }
                }
                let tau2 = empirical_between_var(&active_logits, sum_inv_info, 0.25);
                return Some(
                    fisher
                        .into_iter()
                        .map(|ig| (1.0 / (1.0 + tau2 * ig)).clamp(0.0, 1.0))
                        .collect(),
                );
            }
            DistFamily::BinomialLogit => {
                let Some(&trials_expr) = args.first() else {
                    continue;
                };
                let mut sum_y = vec![0.0_f64; g_len];
                let mut sum_n = vec![0.0_f64; g_len];
                let mut sum_n_z2 = vec![0.0_f64; g_len];
                for i in 0..obs_len {
                    if !active_mask[i] {
                        continue;
                    }
                    let n_i =
                        eval_strict_data_scalar_at(pre, trials_expr, Some(obs_plate), i, data)?;
                    if !n_i.is_finite() || n_i < 0.0 {
                        return None;
                    }
                    let g = group_idx[i];
                    let z2 = mults[i] * mults[i];
                    sum_y[g] += y_vals[i].clamp(0.0, n_i);
                    sum_n[g] += n_i;
                    sum_n_z2[g] += n_i * z2;
                }
                let mut fisher = vec![0.0_f64; g_len];
                let mut active_logits = Vec::new();
                let mut sum_inv_info = 0.0_f64;
                for g in 0..g_len {
                    if sum_n[g] > 0.0 {
                        let p_hat = (sum_y[g] + 0.5) / (sum_n[g] + 1.0);
                        let info = sum_n_z2[g] * p_hat * (1.0 - p_hat);
                        fisher[g] = info;
                        active_logits.push((p_hat / (1.0 - p_hat)).ln());
                        sum_inv_info += 1.0 / (info + 0.25);
                    }
                }
                let tau2 = empirical_between_var(&active_logits, sum_inv_info, 0.25);
                return Some(
                    fisher
                        .into_iter()
                        .map(|ig| (1.0 / (1.0 + tau2 * ig)).clamp(0.0, 1.0))
                        .collect(),
                );
            }
            DistFamily::PoissonLog => {
                let mut sum_y = vec![0.0_f64; g_len];
                let mut total = vec![0.0_f64; g_len];
                let mut sum_z2 = vec![0.0_f64; g_len];
                for i in 0..obs_len {
                    if !active_mask[i] {
                        continue;
                    }
                    let g = group_idx[i];
                    total[g] += 1.0;
                    sum_z2[g] += mults[i] * mults[i];
                    sum_y[g] += y_vals[i].max(0.0);
                }
                let mut fisher = vec![0.0_f64; g_len];
                let mut active_log_rates = Vec::new();
                let mut sum_inv_info = 0.0_f64;
                for g in 0..g_len {
                    if total[g] > 0.0 {
                        let rate_hat = (sum_y[g] + 0.5 * total[g]) / total[g];
                        let info = sum_z2[g] * rate_hat;
                        fisher[g] = info;
                        active_log_rates.push(((sum_y[g] + 0.5) / total[g]).ln());
                        sum_inv_info += 1.0 / (info + 0.5);
                    }
                }
                let tau2 = empirical_between_var(&active_log_rates, sum_inv_info, 0.25);
                return Some(
                    fisher
                        .into_iter()
                        .map(|ig| (1.0 / (1.0 + tau2 * ig)).clamp(0.0, 1.0))
                        .collect(),
                );
            }
            _ => {}
        }
    }
    None
}

#[allow(clippy::cast_precision_loss)]
fn empirical_between_var(active_means: &[f64], sum_sampling_var: f64, floor: f64) -> f64 {
    let m = active_means.len();
    if m < 2 {
        return floor.max(1.0);
    }
    let m_f = m as f64;
    let grand = active_means.iter().sum::<f64>() / m_f;
    let total_var = active_means
        .iter()
        .map(|&v| (v - grand) * (v - grand))
        .sum::<f64>()
        / (m_f - 1.0);
    let avg_samp = sum_sampling_var / m_f;
    (total_var - avg_samp).max(floor)
}

fn select_non_center_candidate(
    pre: &Density<Constrained>,
    already_non_centered: &[VarId],
) -> Option<Candidate> {
    let mut candidates = Vec::new();
    for (var_idx, var) in pre.state_vars.iter().enumerate() {
        if already_non_centered.contains(&var.id) {
            continue;
        }
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];
        let prior_match = find_prior_normal(pre, var.id, plate_dim);
        let gaussian_parent = prior_match.is_some();
        let support_bounds_ref_var = support_bounds_use_var(pre, var.id);
        let scale_positive =
            prior_match.is_some_and(|(_, _, raw_scale)| is_positive_expr(pre, raw_scale));
        if !check_partial_centering_production_gate(&numenomics_cert::PartialCenteringInput {
            alpha_num: 1,
            alpha_den: 1,
            gaussian_parent,
            scale_positive,
            support_bounds_ref_var,
        }) {
            continue;
        }
        let Some((prior_factor, raw_loc, raw_scale)) = prior_match else {
            continue;
        };
        if expr_uses_var(pre, raw_loc, var.id)
            || expr_uses_var(pre, raw_scale, var.id)
            || !expr_depends_on_state_var(pre, raw_scale)
        {
            continue;
        }
        if !can_vectorize_plate_expr(pre, raw_loc, plate_dim)
            || !can_vectorize_plate_expr(pre, raw_scale, plate_dim)
        {
            continue;
        }
        candidates.push(Candidate {
            var_idx,
            var_id: var.id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            prior_span: prior_factor.span,
            raw_loc,
            raw_scale,
        });
    }
    if candidates.is_empty() {
        return None;
    }
    let candidate_ids: BTreeSet<VarId> = candidates.iter().map(|c| c.var_id).collect();
    let idx = candidates
        .iter()
        .position(|cand| {
            let mut deps = Vec::new();
            collect_expr_vars(pre, cand.raw_loc, &mut deps);
            collect_expr_vars(pre, cand.raw_scale, &mut deps);
            !deps
                .iter()
                .any(|vid| *vid != cand.var_id && candidate_ids.contains(vid))
        })
        .unwrap_or(0);
    Some(candidates.swap_remove(idx))
}

#[allow(clippy::too_many_lines)]
fn build_partial_center_rewrite(
    pre: &Density<Constrained>,
    chosen: &Candidate,
    alphas: &[f64],
    reserved_names: &[&str],
) -> Result<Option<PartialCenterRewrite>, CertError> {
    let var = &pre.state_vars[chosen.var_idx];
    let plate_dim = chosen.plate_dim;
    let raw_loc = chosen.raw_loc;
    let raw_scale = chosen.raw_scale;

    let gaussian_parent = find_prior_normal(pre, var.id, plate_dim).is_some();
    let scale_positive = is_positive_expr(pre, raw_scale);
    let support_bounds_ref_var = support_bounds_use_var(pre, var.id);
    if alphas.is_empty()
        || !alphas.iter().all(|&a| {
            let (alpha_num, alpha_den) = partial_center_alpha_to_rational_gate(a);
            check_partial_centering_production_gate(&numenomics_cert::PartialCenteringInput {
                alpha_num,
                alpha_den,
                gaussian_parent,
                scale_positive,
                support_bounds_ref_var,
            })
        })
    {
        return Ok(None);
    }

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
    let pc_name = allocate_fresh_pc_name(pre, &var.name, reserved_names);
    let pc_decl = VarDecl {
        id: next_var_id,
        name: pc_name.clone(),
        kind: VarKind::Param,
        ty: var.ty.clone(),
        init: None,
        internal: false,
        span: var.span,
    };

    let mut post = pre.clone();
    if let Some(slot) = post.state_vars.iter_mut().find(|v| v.id == var.id) {
        *slot = pc_decl;
    }

    let Some(vec_loc) = vectorize_plate_expr(&mut post.exprs, pre, raw_loc, plate_dim) else {
        return Ok(None);
    };
    let Some(vec_scale) = vectorize_plate_expr(&mut post.exprs, pre, raw_scale, plate_dim) else {
        return Ok(None);
    };
    let vec_loc = vec_loc.expr_id();
    let vec_scale = vec_scale.expr_id();

    let span = var.span;
    let z_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(next_var_id),
            dims: Vec::new(),
        },
        span,
    );
    let mut alpha_exprs = Vec::with_capacity(alphas.len());
    let mut alpha_bits = Vec::with_capacity(alphas.len());
    for &a in alphas {
        alpha_bits.push(a.to_bits());
        alpha_exprs.push(post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(a)),
                dims: Vec::new(),
            },
            span,
        ));
    }

    let mut fwd_args = Vec::with_capacity(3 + alpha_exprs.len());
    fwd_args.push(vec_loc);
    fwd_args.push(vec_scale);
    fwd_args.push(z_ref);
    fwd_args.extend_from_slice(&alpha_exprs);
    let fwd_init = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
            args: fwd_args,
        },
        span,
    );

    let mut centered_det = var.clone();
    centered_det.kind = VarKind::Deterministic;
    centered_det.init = Some(fwd_init);
    post.deterministic_vars.push(centered_det);

    let mut prior_args = Vec::with_capacity(2 + alpha_exprs.len());
    prior_args.push(z_ref);
    prior_args.push(vec_scale);
    prior_args.extend_from_slice(&alpha_exprs);
    let prior_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_PRIOR_KERNEL),
            args: prior_args,
        },
        chosen.prior_span,
    );
    let mut scope = vec![next_var_id];
    collect_expr_vars(&post, vec_scale, &mut scope);
    scope.sort_unstable();
    scope.dedup();

    post.factors.retain(|f| f.id != chosen.prior_factor_id);
    post.factors.push(Factor {
        id: next_factor_id,
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: prior_expr,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: chosen.prior_span,
    });

    let witness = PartialCenterWitness {
        centered_var: var.id,
        partial_var: next_var_id,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        partial_prior_factor_id: next_factor_id,
        loc: raw_loc,
        scale: raw_scale,
        alpha_bits,
        from_non_centered: false,
        unit_leading_dim: None,
        scaled_det_var: None,
    };

    let cert = RewriteCertificate::seal(
        RULE_PARTIAL_CENTER,
        THEOREM_PARTIAL_CENTER,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::PartialCenter(witness),
    );
    verify_certificate(pre, &post, &cert)?;

    let plate_dim_name = pre
        .dims
        .iter()
        .find(|d| d.id == plate_dim)
        .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());

    let reconstruct = Kernel::new(KernelKind::Deterministic {
        bindings: vec![(var.id, fwd_init)],
    });
    let short_hash = &cert.digest.to_hex()[..6];
    let min_a = alphas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_a = alphas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let decision = Decision {
        pass: 5,
        rule: RuleId::new(RULE_PARTIAL_CENTER),
        status: DecisionStatus::Fired,
        reason: format!(
            "{}[{plate_dim_name}] = loc + scale^alpha * {pc_name} (alpha in [{min_a:.2}, {max_a:.2}]), cert=Proved@{short_hash}",
            var.name
        ),
        spans: vec![chosen.prior_span],
        predicted_cost: Some(0.0),
    };
    let rewrite = Rewrite {
        post,
        reconstruct,
        rule: RuleId::new(RULE_PARTIAL_CENTER),
        evidence: Evidence::Proved {
            theorem: THEOREM_PARTIAL_CENTER.to_owned(),
            witness_hash: cert.digest,
        },
        explain: decision,
    };

    Ok(Some(PartialCenterRewrite {
        centered_name: var.name.clone(),
        centered_var: var.id,
        partial_name: pc_name,
        partial_var: next_var_id,
        plate_dim_name,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        partial_prior_factor_id: next_factor_id,
        loc: vec_loc,
        scale: vec_scale,
        alphas: alphas.to_vec(),
        from_non_centered: false,
        unit_leading_dim: None,
        scaled_det_var: None,
        certificate: cert,
        rewrite,
    }))
}

struct BrmsNonCenteredCandidate {
    var_idx: usize,
    unit_leading_dim: Option<DimId>,
    plate_dim: DimId,
    prior_factor_id: FactorId,
    prior_span: SourceSpan,
    zero_expr: ExprId,
    scaled_det_var: VarId,
    scale: ExprId,
}

fn is_const_num(d: &Density<Constrained>, expr: ExprId, expected: f64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) if dims.is_empty() => v.to_bits() == expected.to_bits(),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        }) if dims.is_empty() => (*v as f64).to_bits() == expected.to_bits(),
        _ => false,
    }
}

fn is_plate_gather_2d(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    m_dim: DimId,
    plate_dim: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source: outer_src,
        dim: g_plate,
        axis: 0,
        index: idx_j,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *g_plate != plate_dim
        || !matches!(
            d.exprs.get(*idx_j).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == plate_dim
        )
    {
        return false;
    }
    is_plate_gather(d, *outer_src, var, m_dim)
}

fn find_std_normal_prior(
    d: &Density<Constrained>,
    var: VarId,
    unit_leading_dim: Option<DimId>,
    plate_dim: DimId,
) -> Option<(&Factor, ExprId)> {
    let expected_plates: Vec<DimId> = match unit_leading_dim {
        Some(m) => vec![m, plate_dim],
        None => vec![plate_dim],
    };
    for factor in &d.factors {
        if factor.plates != expected_plates || factor.modifier.is_some() {
            continue;
        }
        if let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
            && args.len() == 2
            && is_const_num(d, args[0], 0.0)
            && is_const_num(d, args[1], 1.0)
        {
            let target_ok = match unit_leading_dim {
                None => is_plate_gather(d, *value, var, plate_dim),
                Some(m) => is_plate_gather_2d(d, *value, var, m, plate_dim),
            };
            if target_ok {
                return Some((factor, args[0]));
            }
        }
    }
    None
}

fn is_z_slice(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    unit_leading_dim: Option<DimId>,
) -> bool {
    match unit_leading_dim {
        None => matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            }) if *vid == var && dims.is_empty()
        ),
        Some(m_dim) => matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            }) if *dim == m_dim
                && matches!(
                    d.exprs.get(*source).map(|n| &n.kind),
                    Some(ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        dims,
                    }) if *vid == var && dims.is_empty()
                )
                && is_const_num(d, *index, 0.0)
        ),
    }
}

fn is_cert_algebraically_positive(d: &Density<Constrained>, expr: ExprId) -> bool {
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
                    match d.exprs.get(lo).map(|n| &n.kind) {
                        Some(ExprKind::Atom {
                            atom: Atom::Const(Literal::Real(c)),
                            ..
                        }) => *c >= 0.0 && c.is_finite(),
                        Some(ExprKind::Atom {
                            atom: Atom::Const(Literal::Int(c)),
                            ..
                        }) => *c >= 0,
                        _ => false,
                    }
                }
                _ => false,
            }),
        ExprKind::Gather { source, .. } => is_cert_algebraically_positive(d, *source),
        _ => false,
    }
}

fn select_brms_non_centered_candidate(
    pre: &Density<Constrained>,
    data: &BoundData,
    already_done: &[VarId],
) -> Option<(BrmsNonCenteredCandidate, Vec<f64>)> {
    for (var_idx, var) in pre.state_vars.iter().enumerate() {
        if already_done.contains(&var.id) {
            continue;
        }
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real {
            continue;
        }
        let (unit_leading_dim, plate_dim) = match var.ty.dims.as_slice() {
            [g] => (None, *g),
            [m, g] if *m != *g && resolve_dim_len_opt(pre, *m, data) == Some(1) => (Some(*m), *g),
            _ => continue,
        };
        if support_bounds_use_var(pre, var.id) {
            continue;
        }
        let Some((prior_factor, zero_expr)) =
            find_std_normal_prior(pre, var.id, unit_leading_dim, plate_dim)
        else {
            continue;
        };

        // Locate `r_1_1 = sd_1[0] * z_1[0]` (or `r_1_1 = sd_1[0] * z_1`).
        let mut matched_det: Option<(VarId, ExprId)> = None;
        for dv in &pre.deterministic_vars {
            if dv.kind != VarKind::Deterministic
                || dv.ty.dtype != Dtype::Real
                || dv.ty.dims.as_slice() != [plate_dim]
            {
                continue;
            }
            let Some(init) = dv.init else {
                continue;
            };
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = pre.exprs.get(init).map(|n| &n.kind)
            else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            let scale_cand = if is_z_slice(pre, args[1], var.id, unit_leading_dim) {
                Some(args[0])
            } else if is_z_slice(pre, args[0], var.id, unit_leading_dim) {
                Some(args[1])
            } else {
                None
            };
            let Some(scale) = scale_cand else {
                continue;
            };
            if expr_has_any_plate_index(pre, scale)
                || !is_cert_algebraically_positive(pre, scale)
                || !expr_depends_on_state_var(pre, scale)
                || expr_uses_var(pre, scale, var.id)
                || expr_uses_var(pre, scale, dv.id)
            {
                continue;
            }
            matched_det = Some((dv.id, scale));
            break;
        }
        let Some((scaled_det_var, scale)) = matched_det else {
            continue;
        };

        let Some(alphas) = estimate_partial_centering_alphas(pre, scaled_det_var, plate_dim, data)
        else {
            continue;
        };
        // Already non-centered (`alpha == 1.0`): only rewrite when at least one group
        // warrants partial centering (`alpha_g < 1.0`).
        if !alphas.iter().any(|&a| a < 1.0 - 1e-6) {
            continue;
        }

        return Some((
            BrmsNonCenteredCandidate {
                var_idx,
                unit_leading_dim,
                plate_dim,
                prior_factor_id: prior_factor.id,
                prior_span: prior_factor.span,
                zero_expr,
                scaled_det_var,
                scale,
            },
            alphas,
        ));
    }
    None
}

#[allow(clippy::too_many_lines)]
fn build_brms_non_centered_partial_center_rewrite(
    pre: &Density<Constrained>,
    chosen: &BrmsNonCenteredCandidate,
    alphas: &[f64],
    reserved_names: &[&str],
) -> Result<Option<PartialCenterRewrite>, CertError> {
    let var = &pre.state_vars[chosen.var_idx];
    let plate_dim = chosen.plate_dim;
    let scale = chosen.scale;

    let scale_positive = is_cert_algebraically_positive(pre, scale);
    let support_bounds_ref_var = support_bounds_use_var(pre, var.id);
    if alphas.is_empty()
        || !alphas.iter().all(|&a| {
            let (alpha_num, alpha_den) = partial_center_alpha_to_rational_gate(a);
            check_partial_centering_production_gate(&numenomics_cert::PartialCenteringInput {
                alpha_num,
                alpha_den,
                gaussian_parent: true,
                scale_positive,
                support_bounds_ref_var,
            })
        })
    {
        return Ok(None);
    }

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
    let pc_name = allocate_fresh_pc_name(pre, &var.name, reserved_names);
    let pc_decl = VarDecl {
        id: next_var_id,
        name: pc_name.clone(),
        kind: VarKind::Param,
        ty: var.ty.clone(),
        init: None,
        internal: false,
        span: var.span,
    };

    let mut post = pre.clone();
    if let Some(slot) = post.state_vars.iter_mut().find(|v| v.id == var.id) {
        *slot = pc_decl;
    }

    let span = var.span;
    let zeta_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(next_var_id),
            dims: Vec::new(),
        },
        span,
    );
    let zero_real = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        span,
    );
    let inv_scale = post.exprs.push(
        ExprKind::Map {
            op: MapOp::Inv,
            args: vec![scale],
        },
        span,
    );

    let mut alpha_exprs = Vec::with_capacity(alphas.len());
    let mut alpha_bits = Vec::with_capacity(alphas.len());
    let mut one_minus_exprs = Vec::with_capacity(alphas.len());
    for &a in alphas {
        alpha_bits.push(a.to_bits());
        alpha_exprs.push(post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(a)),
                dims: Vec::new(),
            },
            span,
        ));
        one_minus_exprs.push(post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0 - a)),
                dims: Vec::new(),
            },
            span,
        ));
    }

    // Simplify `r_1_1 = sd_1[0] * z_1([0])` -> `partial_center.fwd(0.0, scale, zeta([0]), alpha...)`.
    let zeta_slice = match chosen.unit_leading_dim {
        None => zeta_ref,
        Some(m_dim) => {
            let zero_idx = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Int(0)),
                    dims: Vec::new(),
                },
                span,
            );
            post.exprs.push(
                ExprKind::Gather {
                    source: zeta_ref,
                    dim: m_dim,
                    axis: 0,
                    index: zero_idx,
                },
                span,
            )
        }
    };
    let mut r_fwd_args = Vec::with_capacity(3 + alpha_exprs.len());
    r_fwd_args.push(zero_real);
    r_fwd_args.push(scale);
    r_fwd_args.push(zeta_slice);
    r_fwd_args.extend_from_slice(&alpha_exprs);
    let r_fwd_init = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
            args: r_fwd_args,
        },
        span,
    );
    if let Some(r_det) = post
        .deterministic_vars
        .iter_mut()
        .find(|v| v.id == chosen.scaled_det_var)
    {
        r_det.init = Some(r_fwd_init);
    } else {
        return Ok(None);
    }

    // Reconstruct original non-centered `z_1 = partial_center.fwd(0.0, inv(scale), zeta, 1 - alpha...)`.
    let mut z_fwd_args = Vec::with_capacity(3 + one_minus_exprs.len());
    z_fwd_args.push(zero_real);
    z_fwd_args.push(inv_scale);
    z_fwd_args.push(zeta_ref);
    z_fwd_args.extend_from_slice(&one_minus_exprs);
    let z_fwd_init = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
            args: z_fwd_args,
        },
        span,
    );
    let mut z_det = var.clone();
    z_det.kind = VarKind::Deterministic;
    z_det.init = Some(z_fwd_init);
    post.deterministic_vars.push(z_det);

    // Replace `z ~ normal(0, 1)` with `partial_center.prior(zeta, scale, alpha...)`.
    let mut prior_args = Vec::with_capacity(2 + alpha_exprs.len());
    prior_args.push(zeta_ref);
    prior_args.push(scale);
    prior_args.extend_from_slice(&alpha_exprs);
    let prior_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_PRIOR_KERNEL),
            args: prior_args,
        },
        chosen.prior_span,
    );
    let mut scope = vec![next_var_id];
    collect_expr_vars(&post, scale, &mut scope);
    scope.sort_unstable();
    scope.dedup();

    post.factors.retain(|f| f.id != chosen.prior_factor_id);
    post.factors.push(Factor {
        id: next_factor_id,
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: prior_expr,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: chosen.prior_span,
    });

    let witness = PartialCenterWitness {
        centered_var: var.id,
        partial_var: next_var_id,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        partial_prior_factor_id: next_factor_id,
        loc: chosen.zero_expr,
        scale,
        alpha_bits,
        from_non_centered: true,
        unit_leading_dim: chosen.unit_leading_dim,
        scaled_det_var: Some(chosen.scaled_det_var),
    };

    let cert = RewriteCertificate::seal(
        RULE_PARTIAL_CENTER,
        THEOREM_PARTIAL_CENTER,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::PartialCenter(witness),
    );
    verify_certificate(pre, &post, &cert)?;

    let plate_dim_name = pre
        .dims
        .iter()
        .find(|d| d.id == plate_dim)
        .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());

    let reconstruct = Kernel::new(KernelKind::Deterministic {
        bindings: vec![(var.id, z_fwd_init)],
    });
    let short_hash = &cert.digest.to_hex()[..6];
    let min_a = alphas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_a = alphas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let decision = Decision {
        pass: 5,
        rule: RuleId::new(RULE_PARTIAL_CENTER),
        status: DecisionStatus::Fired,
        reason: format!(
            "{}[{plate_dim_name}] = scale^(alpha-1) * {pc_name} (alpha in [{min_a:.2}, {max_a:.2}]), cert=Proved@{short_hash}",
            var.name
        ),
        spans: vec![chosen.prior_span],
        predicted_cost: Some(0.0),
    };
    let rewrite = Rewrite {
        post,
        reconstruct,
        rule: RuleId::new(RULE_PARTIAL_CENTER),
        evidence: Evidence::Proved {
            theorem: THEOREM_PARTIAL_CENTER.to_owned(),
            witness_hash: cert.digest,
        },
        explain: decision,
    };

    Ok(Some(PartialCenterRewrite {
        centered_name: var.name.clone(),
        centered_var: var.id,
        partial_name: pc_name,
        partial_var: next_var_id,
        plate_dim_name,
        plate_dim,
        prior_factor_id: chosen.prior_factor_id,
        partial_prior_factor_id: next_factor_id,
        loc: chosen.zero_expr,
        scale,
        alphas: alphas.to_vec(),
        from_non_centered: true,
        unit_leading_dim: chosen.unit_leading_dim,
        scaled_det_var: Some(chosen.scaled_det_var),
        certificate: cert,
        rewrite,
    }))
}

fn allocate_fresh_pc_name(
    pre: &Density<Constrained>,
    base: &str,
    reserved_names: &[&str],
) -> String {
    let mut taken: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    taken.extend(reserved_names.iter().copied());

    let primary = format!("{base}_pc");
    if !taken.contains(primary.as_str()) {
        return primary;
    }
    for suffix in 1usize.. {
        let candidate = format!("{base}_pc_{suffix}");
        if !taken.contains(candidate.as_str()) {
            return candidate;
        }
    }
    unreachable!("unbounded suffix iterator always yields a fresh name")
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

fn extract_simple_plate_gather_var(
    d: &Density<Constrained>,
    expr: ExprId,
    plate: DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if *dim != plate {
        return None;
    }
    if !matches!(
        d.exprs.get(*index).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == plate
    ) {
        return None;
    }
    match d.exprs.get(*source).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => Some(*vid),
        _ => None,
    }
}

enum GroupExtract {
    NotFound,
    Invalid,
    Matched {
        group_idx: Vec<usize>,
        mults: Vec<f64>,
    },
}

/// Evaluates a strictly `Stage::Data | Stage::Static` scalar expression at observation plate
/// coordinate `obs_idx`. Fails closed (`None`) if any parameter or unsupported node is reached.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn eval_strict_data_scalar_at(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: Option<DimId>,
    obs_idx: usize,
    data: &BoundData,
) -> Option<f64> {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        obs_plate: Option<DimId>,
        obs_idx: usize,
        data: &BoundData,
        visiting: &mut Vec<VarId>,
        depth: usize,
    ) -> Option<f64> {
        if depth > 48 {
            return None;
        }
        let node = d.exprs.get(expr)?;
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => v.is_finite().then_some(*v),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => Some(*v as f64),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Bool(v))
                    | Atom::Fill {
                        value: Literal::Bool(v),
                    },
                ..
            } => Some(if *v { 1.0 } else { 0.0 }),
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => (obs_plate == Some(*p)).then_some(obs_idx as f64),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return None;
                }
                if let Some(dv) = d
                    .data_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                {
                    if !dv.ty.dims.is_empty() {
                        return None;
                    }
                    if let Some(rv) = data.reals.get(&dv.name) {
                        return (rv.len() == 1 && rv[0].is_finite()).then_some(rv[0]);
                    }
                    if let Some(iv) = data.ints.get(&dv.name) {
                        return (iv.len() == 1).then_some(iv[0] as f64);
                    }
                    return None;
                }
                if visiting.contains(vid) {
                    return None;
                }
                visiting.push(*vid);
                let val = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                    .and_then(|v| v.init)
                    .and_then(|init| walk(d, init, obs_plate, obs_idx, data, visiting, depth + 1));
                visiting.pop();
                val
            }
            ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } => {
                let idx_f = walk(d, *index, obs_plate, obs_idx, data, visiting, depth + 1)?;
                if !idx_f.is_finite() || idx_f < 0.0 || idx_f.fract() != 0.0 {
                    return None;
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let idx_u = idx_f as usize;
                let src_vid = match d.exprs.get(*source).map(|n| &n.kind) {
                    Some(ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        ..
                    }) => *vid,
                    _ => return None,
                };
                if let Some(dv) = d.data_vars.iter().find(|v| {
                    v.id == src_vid
                        && v.ty.dims.as_slice() == [*dim]
                        && matches!(v.ty.stage, Stage::Static | Stage::Data)
                }) {
                    if let Some(rv) = data.reals.get(&dv.name) {
                        return rv.get(idx_u).copied().filter(|v| v.is_finite());
                    }
                    if let Some(iv) = data.ints.get(&dv.name) {
                        return iv.get(idx_u).map(|&v| v as f64);
                    }
                    return None;
                }
                if !visiting.contains(&src_vid)
                    && let Some(det_init) = d
                        .deterministic_vars
                        .iter()
                        .find(|v| {
                            v.id == src_vid
                                && v.ty.dims.as_slice() == [*dim]
                                && matches!(v.ty.stage, Stage::Static | Stage::Data)
                        })
                        .and_then(|v| v.init)
                {
                    // Constant `Fill` deterministic vectors (e.g. `Z_1_1 = ones(N)`).
                    visiting.push(src_vid);
                    let res = walk(d, det_init, obs_plate, obs_idx, data, visiting, depth + 1);
                    visiting.pop();
                    return res;
                }
                None
            }
            ExprKind::Map { op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for &a in args {
                    vals.push(walk(d, a, obs_plate, obs_idx, data, visiting, depth + 1)?);
                }
                let out = match (*op, vals.as_slice()) {
                    (MapOp::Neg, [a]) => -a,
                    (MapOp::Abs, [a]) => a.abs(),
                    (MapOp::Not, [a]) => {
                        if *a == 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (MapOp::Add, [a, b]) => a + b,
                    (MapOp::Sub, [a, b]) => a - b,
                    (MapOp::Mul, [a, b]) => a * b,
                    (MapOp::Div, [a, b]) if *b != 0.0 => a / b,
                    #[allow(clippy::float_cmp)]
                    (MapOp::Eq, [a, b]) => {
                        if a == b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    #[allow(clippy::float_cmp)]
                    (MapOp::Ne, [a, b]) => {
                        if a == b {
                            0.0
                        } else {
                            1.0
                        }
                    }
                    (MapOp::Lt, [a, b]) => {
                        if a < b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (MapOp::Le, [a, b]) => {
                        if a <= b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (MapOp::Gt, [a, b]) => {
                        if a > b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (MapOp::Ge, [a, b]) => {
                        if a >= b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (MapOp::And, [a, b]) => {
                        if *a != 0.0 && *b != 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (MapOp::Or, [a, b]) => {
                        if *a != 0.0 || *b != 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (MapOp::Select, [c, t, e]) => {
                        if *c == 0.0 {
                            *e
                        } else {
                            *t
                        }
                    }
                    _ => return None,
                };
                out.is_finite().then_some(out)
            }
            _ => None,
        }
    }
    let mut visiting = Vec::new();
    walk(d, expr, obs_plate, obs_idx, data, &mut visiting, 0)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn extract_group_indices_and_multipliers(
    d: &Density<Constrained>,
    expr: ExprId,
    target_var: VarId,
    plate_dim: DimId,
    obs_plate: DimId,
    obs_len: usize,
    group_count: usize,
    data: &BoundData,
    depth: usize,
) -> GroupExtract {
    if depth > 32 {
        return GroupExtract::Invalid;
    }
    if !expr_uses_var(d, expr, target_var) {
        return GroupExtract::NotFound;
    }
    let Some(node) = d.exprs.get(expr) else {
        return GroupExtract::Invalid;
    };
    match &node.kind {
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } if *dim == plate_dim
            && matches!(
                d.exprs.get(*source).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::Ref(v),
                    ..
                }) if *v == target_var
            ) =>
        {
            if obs_plate == plate_dim
                && matches!(
                    d.exprs.get(*index).map(|n| &n.kind),
                    Some(ExprKind::Atom {
                        atom: Atom::PlateIndex(p),
                        ..
                    }) if *p == obs_plate
                )
            {
                return GroupExtract::Matched {
                    group_idx: (0..obs_len).collect(),
                    mults: vec![1.0; obs_len],
                };
            }
            let im_vid =
                extract_simple_plate_gather_var(d, *index, obs_plate).or_else(|| {
                    match d.exprs.get(*index).map(|n| &n.kind) {
                        Some(ExprKind::Atom {
                            atom: Atom::Ref(v),
                            dims,
                        }) if dims.is_empty() => Some(*v),
                        _ => None,
                    }
                });
            let Some(im_vid) = im_vid else {
                return GroupExtract::Invalid;
            };
            let Some(im_name) = d.data_vars.iter().find(|v| v.id == im_vid).map(|v| &v.name) else {
                return GroupExtract::Invalid;
            };
            let Some(raw) = data.ints.get(im_name) else {
                return GroupExtract::Invalid;
            };
            if raw.len() != obs_len {
                return GroupExtract::Invalid;
            }
            let mut out = Vec::with_capacity(obs_len);
            for &idx in raw {
                let Ok(u) = usize::try_from(idx) else {
                    return GroupExtract::Invalid;
                };
                if u >= group_count {
                    return GroupExtract::Invalid;
                }
                out.push(u);
            }
            GroupExtract::Matched {
                group_idx: out,
                mults: vec![1.0; obs_len],
            }
        }
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => match extract_group_indices_and_multipliers(
            d,
            args[0],
            target_var,
            plate_dim,
            obs_plate,
            obs_len,
            group_count,
            data,
            depth + 1,
        ) {
            GroupExtract::Matched {
                group_idx,
                mut mults,
            } => {
                for m in &mut mults {
                    *m = -*m;
                }
                GroupExtract::Matched { group_idx, mults }
            }
            other => other,
        },
        ExprKind::Map {
            op: MapOp::Mul,
            args,
        } if args.len() == 2 => {
            let lhs_uses = expr_uses_var(d, args[0], target_var);
            let rhs_uses = expr_uses_var(d, args[1], target_var);
            let (var_side, scale_side) = match (lhs_uses, rhs_uses) {
                (true, false) => (args[0], args[1]),
                (false, true) => (args[1], args[0]),
                _ => return GroupExtract::Invalid,
            };
            // Strictly require multiplier (`Z_1_1[i]`) to be `Stage::Data | Stage::Static`!
            let mut z_vals = Vec::with_capacity(obs_len);
            for i in 0..obs_len {
                let Some(zv) = eval_strict_data_scalar_at(d, scale_side, Some(obs_plate), i, data)
                else {
                    return GroupExtract::Invalid;
                };
                z_vals.push(zv);
            }
            match extract_group_indices_and_multipliers(
                d,
                var_side,
                target_var,
                plate_dim,
                obs_plate,
                obs_len,
                group_count,
                data,
                depth + 1,
            ) {
                GroupExtract::Matched {
                    group_idx,
                    mut mults,
                } => {
                    for (m, z) in mults.iter_mut().zip(z_vals) {
                        *m *= z;
                    }
                    GroupExtract::Matched { group_idx, mults }
                }
                other => other,
            }
        }
        ExprKind::Map {
            op: MapOp::Add | MapOp::Sub,
            args,
        } if args.len() == 2 => {
            let lhs_uses = expr_uses_var(d, args[0], target_var);
            let rhs_uses = expr_uses_var(d, args[1], target_var);
            match (lhs_uses, rhs_uses) {
                (true, false) => extract_group_indices_and_multipliers(
                    d,
                    args[0],
                    target_var,
                    plate_dim,
                    obs_plate,
                    obs_len,
                    group_count,
                    data,
                    depth + 1,
                ),
                (false, true) => extract_group_indices_and_multipliers(
                    d,
                    args[1],
                    target_var,
                    plate_dim,
                    obs_plate,
                    obs_len,
                    group_count,
                    data,
                    depth + 1,
                ),
                _ => GroupExtract::Invalid,
            }
        }
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } if *dim == obs_plate
            && matches!(
                d.exprs.get(*index).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(p),
                    ..
                }) if *p == obs_plate
            )
            && matches!(
                d.exprs.get(*source).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::Ref(det_vid),
                    dims,
                }) if dims.is_empty()
                    && d.deterministic_vars
                        .iter()
                        .any(|dv| dv.id == *det_vid && dv.ty.dims.as_slice() == [obs_plate])
            ) =>
        {
            let Some(ExprKind::Atom {
                atom: Atom::Ref(det_vid),
                ..
            }) = d.exprs.get(*source).map(|n| &n.kind)
            else {
                return GroupExtract::Invalid;
            };
            let Some(det_init) = d
                .deterministic_vars
                .iter()
                .find(|dv| dv.id == *det_vid)
                .and_then(|dv| dv.init)
            else {
                return GroupExtract::Invalid;
            };
            extract_group_indices_and_multipliers(
                d,
                det_init,
                target_var,
                plate_dim,
                obs_plate,
                obs_len,
                group_count,
                data,
                depth + 1,
            )
        }
        _ => GroupExtract::Invalid,
    }
}

fn extract_known_obs_scales(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
    obs_len: usize,
    data: &BoundData,
) -> Option<Vec<f64>> {
    match &d.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } if dims.is_empty() && *v > 0.0 && v.is_finite() => Some(vec![*v; obs_len]),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            let dv = d.data_vars.iter().find(|v| v.id == *vid)?;
            let rv = data.reals.get(&dv.name)?;
            if rv.len() == 1 && rv[0] > 0.0 && rv[0].is_finite() {
                Some(vec![rv[0]; obs_len])
            } else {
                None
            }
        }
        ExprKind::Gather { .. } => {
            let vid = extract_simple_plate_gather_var(d, expr, obs_plate)?;
            let dv = d.data_vars.iter().find(|v| v.id == vid)?;
            let rv = data.reals.get(&dv.name)?;
            if rv.len() == obs_len && rv.iter().all(|v| *v > 0.0 && v.is_finite()) {
                Some(rv.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn allocate_fresh_z_name(
    pre: &Density<Constrained>,
    base: &str,
    reserved_names: &[&str],
) -> String {
    let mut taken: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    taken.extend(reserved_names.iter().copied());

    let primary = format!("{base}_z");
    if !taken.contains(primary.as_str()) {
        return primary;
    }
    for suffix in 1usize.. {
        let candidate = format!("{base}_z_{suffix}");
        if !taken.contains(candidate.as_str()) {
            return candidate;
        }
    }
    unreachable!("unbounded suffix iterator always yields a fresh name")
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

fn can_vectorize_plate_expr(d: &Density<Constrained>, expr: ExprId, plate_dim: DimId) -> bool {
    let mut scratch = d.exprs.clone();
    vectorize_plate_expr(&mut scratch, d, expr, plate_dim).is_some()
}

fn vectorize_plate_expr(
    exprs: &mut ExprStore,
    d: &Density<Constrained>,
    expr: ExprId,
    plate_dim: DimId,
) -> Option<VectorizedExpr> {
    if !expr_has_any_plate_index(d, expr) {
        return Some(VectorizedExpr::Scalar(expr));
    }
    let node = d.exprs.get(expr)?;
    let span = node.span;
    match &node.kind {
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => {
            if expr_has_any_plate_index(d, *source) || expr_1d_dim(d, *source) != Some(*dim) {
                return None;
            }
            if matches!(
                d.exprs.get(*index).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(p),
                    ..
                }) if *p == plate_dim
            ) {
                return (*dim == plate_dim).then_some(VectorizedExpr::Vector(*source));
            }
            let VectorizedExpr::Vector(vec_index) =
                vectorize_plate_expr(exprs, d, *index, plate_dim)?
            else {
                return None;
            };
            let lifted = exprs.push(
                ExprKind::Gather {
                    source: *source,
                    dim: *dim,
                    axis: 0,
                    index: vec_index,
                },
                span,
            );
            Some(VectorizedExpr::Vector(lifted))
        }
        ExprKind::Map { op, args } if is_vectorizable_map_op(*op) => {
            let mut vec_args = Vec::with_capacity(args.len());
            let mut any_vec = false;
            for &a in args {
                let lifted = vectorize_plate_expr(exprs, d, a, plate_dim)?;
                if matches!(lifted, VectorizedExpr::Vector(_)) {
                    any_vec = true;
                }
                vec_args.push(lifted.expr_id());
            }
            if !any_vec {
                return Some(VectorizedExpr::Scalar(expr));
            }
            let lifted = exprs.push(
                ExprKind::Map {
                    op: *op,
                    args: vec_args,
                },
                span,
            );
            Some(VectorizedExpr::Vector(lifted))
        }
        _ => None,
    }
}

fn expr_has_any_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(_),
            ..
        } => true,
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args.iter().any(|&a| expr_has_any_plate_index(d, a)),
        ExprKind::Call { kernel, args } => {
            args.iter().any(|&a| expr_has_any_plate_index(d, a))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_has_any_plate_index(d, ode.rhs))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| expr_has_any_plate_index(d, alg.residual))
        }
        ExprKind::Reduce { arg, .. } => expr_has_any_plate_index(d, *arg),
        ExprKind::Gather { source, index, .. } => {
            expr_has_any_plate_index(d, *source) || expr_has_any_plate_index(d, *index)
        }
        ExprKind::Contract { inputs, .. } => {
            inputs.iter().any(|&(e, _)| expr_has_any_plate_index(d, e))
        }
        ExprKind::Scan { init, body, .. } => {
            expr_has_any_plate_index(d, *init) || expr_has_any_plate_index(d, *body)
        }
        ExprKind::LinOp(lo) => {
            let mut exprs = Vec::new();
            lo.collect_exprs(&mut exprs);
            exprs.iter().any(|&e| expr_has_any_plate_index(d, e))
        }
    }
}

fn expr_1d_dim(d: &Density<Constrained>, expr: ExprId) -> Option<DimId> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .and_then(|v| (v.ty.dims.len() == 1).then_some(v.ty.dims[0])),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => (dims.len() == 1).then_some(dims[0]),
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => (expr_1d_dim(d, *source) == Some(*dim)).then(|| expr_1d_dim(d, *index))?,
        ExprKind::Map { op, args } if is_vectorizable_map_op(*op) => {
            let mut common: Option<DimId> = None;
            for &a in args {
                if expr_is_scalar(d, a) {
                    continue;
                }
                let dim = expr_1d_dim(d, a)?;
                if let Some(prev) = common {
                    if prev != dim {
                        return None;
                    }
                } else {
                    common = Some(dim);
                }
            }
            common
        }
        _ => None,
    }
}

fn expr_is_scalar(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_),
            ..
        } => true,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| v.ty.dims.is_empty()),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => dims.is_empty(),
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => expr_1d_dim(d, *source) == Some(*dim) && expr_is_scalar(d, *index),
        ExprKind::Map { op, args } if is_vectorizable_map_op(*op) => {
            args.iter().all(|&a| expr_is_scalar(d, a))
        }
        _ => false,
    }
}

const fn is_vectorizable_map_op(op: MapOp) -> bool {
    matches!(
        op,
        MapOp::Neg
            | MapOp::Exp
            | MapOp::Log
            | MapOp::Log1p
            | MapOp::Sqrt
            | MapOp::Abs
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Log1pExp
            | MapOp::Logit
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Square
            | MapOp::Inv
            | MapOp::Relu
            | MapOp::Expm1
            | MapOp::Lgamma
            | MapOp::NormalCdf
            | MapOp::PhiApprox
            | MapOp::CloglogInv
            | MapOp::Add
            | MapOp::Sub
            | MapOp::Mul
            | MapOp::Div
            | MapOp::Pow
            | MapOp::LogAddExp
            | MapOp::LogDiffExp
    )
}

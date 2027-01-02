//! Shared certificate replay and differential Bayes-factorization audit for
//! [`ReducedPosterior`] against the zero-shared-kernel [`RefInterpreter`].
//!
//! # Identity
//!
//! Let `θ` be the constrained state of the compiled plan and `q` its sampling coordinates,
//! `(θ, log|J|) = T(q)`. The evaluator returns `eval(q)`. For every probe `θ` and every
//! completion of the structure the passes removed, the audit checks
//!
//! ```text
//! eval(q) − log|J(θ)| + log p(α | θ, y) + log p(z | θ, y)
//!     = log p_ref(θ, u, α, z, y) + Σ_b G_b · ln(scale_b(θ))
//! ```
//!
//! where, per pass:
//!
//! - **Pass 3** (HMM marginalization) removed the discrete path `z`. `p(z | θ, y)` comes from a
//!   forward recursion over potentials that the *reference* evaluates on one- and two-step
//!   windows of the sequence.
//! - **Pass 4** (Gaussian elimination) removed `α_g`, with `p(α_g | θ, y) = N(m_g, s_g²)`, or
//!   `N(m_g, P_g⁻¹)` for `BlockDiag(k)` blocks.
//! - **Pass 5** (non-centering) samples `ζ_g` (part of `θ`) in place of the model's own
//!   `u_g = loc + scale · ζ_g`. The density of `ζ` is the density of `u` times
//!   `|∂u/∂ζ| = scale^G`. The reference only knows `u`, never `ζ`.
//! - **Pass 6** (charts): `log|J|` is recomputed here in closed form from the *constrained*
//!   value, never read back from the runtime:
//!
//! | support | `log|J|` |
//! |---|---|
//! | `Lower(a)` | `Σ ln(x − a)` |
//! | `Upper(b)` | `Σ ln(b − x)` |
//! | `Interval(a, b)` | `Σ ln((x − a)(b − x)/(b − a))` |
//! | `Ordered(K)` | `Σ_{k≥1} ln(x_k − x_{k−1})` |
//! | `Simplex(K)` | `Σ_k ln x_k` over all `K` entries (stick-breaking) |
//! | `ZeroSum(K)` | `0` (orthonormal basis) |
//! | `CholCorr(K)` | `Σ_{i≥1} [2 ln L_ii + ½ Σ_{j<i} ln(1 − Σ_{l<j} L_il²)]` |
//!
//! `Simplex`: with sticks `s_k = x_k / r_k` and remainders `r_k = 1 − Σ_{j<k} x_j`,
//! `∂x_k/∂u_k = r_k s_k (1 − s_k) = x_k r_{k+1}/r_k`. The remainders telescope to `x_K`.
//!
//! `CholCorr`: with `L_ij = tanh(u_ij) √ρ_ij`, `ρ_ij = 1 − Σ_{l<j} L_il²`, each entry contributes
//! `(1 − tanh²) √ρ_ij = ρ_{i,j+1} ρ_ij^{−1/2}`. The product over `j < i` telescopes to
//! `L_ii² ∏_{j<i} √ρ_ij` because `ρ_i0 = 1` and `ρ_ii = L_ii²`.

use crate::any_reachable;
use crate::effects::operands;
use numenomics_cert::{
    AssumedEntry, CertWitness, ProvenRewriteEntry, UnverifiedEntry, VerificationReceipt,
};
use numenomics_model::{
    Atom, BijectorKind, DimId, DistFamily, EmitDecl, Evidence, ExprId, ExprKind, FactorKind,
    Literal, Model, ODE_RK45_LOTKA_VOLTERRA, Outcome, Posterior as _, Size, Stage, Support, Ty,
    VarDecl, VarId, VarKind, is_ode_kernel, parse_user_algebra_kernel, parse_user_ode_kernel,
};
use numenomics_passes::{
    BoundData, CompiledPlan, CoordinateSpace, HmmMarginalElimination, ReducedPosterior,
    derive_bijectors,
};
use numenomics_ref::math::{cholesky_lower, log_sum_exp};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Base absolute Bayes-factorization discrepancy tolerance against the Reference Interpreter.
pub const AUDIT_TOL: f64 = 1e-10;

/// Relative tolerance scale applied to `|log p|` so large datasets (e.g. `N = 5000`) do not
/// trigger false failures from f64 summation rounding while genuine density bugs still fail.
pub const AUDIT_REL_TOL: f64 = 1e-11;

/// Base absolute central finite-difference gradient tolerance used by [`audit_plan`].
pub const GRAD_AUDIT_TOL: f64 = 1e-5;

/// Relative central finite-difference gradient tolerance used by [`audit_plan`].
pub const GRAD_AUDIT_REL_TOL: f64 = 1e-4;

/// Maximum number of unconstrained coordinates spot-checked via central finite differences
/// during [`audit_plan`] so high-dimensional models stay fast.
const MAX_GRAD_CHECK_COORDS: usize = 16;

const N_THETA_PROBES: usize = 3;

/// Offsets, in conditional standard deviations, at which removed latents are probed.
const LATENT_SHIFTS: [f64; 3] = [0.0, 0.75, -1.3];

#[derive(Debug, Clone, Copy)]
struct DifferentialOutcome {
    max_diff: f64,
    tolerance: f64,
    n_points: usize,
    passed: bool,
    grad_max_diff: f64,
    grad_tolerance: f64,
    grad_coords_checked: usize,
    grad_passed: bool,
}

/// Default relative tolerance for adaptive RK45 ODE solvers when not explicitly overridden.
const DEFAULT_ODE_RTOL: f64 = 1e-10;

/// Strict ceiling on ODE-adjusted absolute audit tolerance so loose user tolerances can never
/// disable the differential audit gate.
const MAX_ODE_AUDIT_ABS_TOL: f64 = 1e-5;

/// Strict ceiling on ODE-adjusted relative audit tolerance.
const MAX_ODE_AUDIT_REL_TOL: f64 = 1e-6;

fn point_tolerance(ref_lp: f64, cand_lp: f64, ode_rtol: Option<f64>) -> f64 {
    let (abs_tol, rel_tol) = match ode_rtol {
        Some(rtol) => (
            (1e3 * rtol).clamp(AUDIT_TOL, MAX_ODE_AUDIT_ABS_TOL),
            (1e2 * rtol).clamp(AUDIT_REL_TOL, MAX_ODE_AUDIT_REL_TOL),
        ),
        None => (AUDIT_TOL, AUDIT_REL_TOL),
    };
    abs_tol + rel_tol * ref_lp.abs().max(cand_lp.abs())
}

fn grad_tolerance(analytic: f64, fd: f64, log_p: f64, ode_rtol: Option<f64>) -> f64 {
    let lp_scale = ode_rtol.map_or(1e-9, |rt| (1e2 * rt).clamp(1e-9, MAX_ODE_AUDIT_REL_TOL));
    GRAD_AUDIT_TOL + GRAD_AUDIT_REL_TOL * analytic.abs().max(fd.abs()) + lp_scale * log_p.abs()
}

fn resolve_const_or_data_f64(model: &Model, bound: &BoundData, expr: ExprId) -> Option<f64> {
    match &model.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => Some(*v),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        } =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(*v as f64)
        }
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            let var = model.var(*vid)?;
            if let Some(vals) = bound.reals.get(&var.name) {
                vals.first().copied()
            } else if let Some(vals) = bound.ints.get(&var.name) {
                #[allow(clippy::cast_precision_loss)]
                vals.first().map(|&v| v as f64)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Returns the maximum active ODE relative tolerance if any ODE solver kernel with an
/// independent `RefInterpreter` step controller (`ode_rk45.user:*`, `ode_rk45_sir`,
/// `ode_rk45_one_comp_mm`) is reachable from the model's log-density factors, or `None` for
/// non-ODE models and step-for-step lockstep kernels (`ode_rk45_lotka_volterra`).
fn factor_ode_rtol(model: &Model, bound: &BoundData) -> Option<f64> {
    let mut stack = Vec::new();
    for f in &model.factors {
        match &f.kind {
            FactorKind::Dist { value, args, .. } => {
                stack.push(*value);
                stack.extend(args.iter().copied());
            }
            FactorKind::Potential { expr, .. } => stack.push(*expr),
            FactorKind::Table { logits, .. } => stack.push(*logits),
            FactorKind::LogQuad {
                precision,
                linear,
                constant,
                ..
            } => {
                precision.collect_exprs(&mut stack);
                stack.push(*linear);
                stack.push(*constant);
            }
        }
    }
    let mut visited = std::collections::BTreeSet::new();
    let mut max_rtol: Option<f64> = None;
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = model.exprs.get(id) else {
            continue;
        };
        match &node.kind {
            ExprKind::Call { kernel, args }
                if (is_ode_kernel(&kernel.0) && kernel.0 != ODE_RK45_LOTKA_VOLTERRA)
                    || parse_user_ode_kernel(&kernel.0).is_some()
                    || parse_user_algebra_kernel(&kernel.0).is_some() =>
            {
                let explicit_rtol = if parse_user_ode_kernel(&kernel.0).is_some() && args.len() == 6
                {
                    resolve_const_or_data_f64(model, bound, args[3])
                } else if parse_user_algebra_kernel(&kernel.0).is_some() && args.len() == 4 {
                    resolve_const_or_data_f64(model, bound, args[1])
                } else if is_ode_kernel(&kernel.0) && args.len() == 7 {
                    resolve_const_or_data_f64(model, bound, args[4])
                } else {
                    None
                };
                let rtol = explicit_rtol
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(DEFAULT_ODE_RTOL);
                max_rtol = Some(max_rtol.map_or(rtol, |prev| prev.max(rtol)));
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(var) = model.var(*vid)
                    && var.kind == VarKind::Deterministic
                {
                    stack.extend(var.init);
                }
            }
            _ => {}
        }
        stack.extend(operands(model, &node.kind));
    }
    max_rtol
}

/// Metadata for a single rewrite certificate replayed against `numenomics-cert`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedCertificate {
    /// Compiler pass that emitted the rewrite (1, 3, 4, or 5).
    pub pass: u8,
    /// Rule identifier (e.g. `fp_stabilize`, `logquad_block_diag`, `non_center_chart`).
    pub rule_id: String,
    /// Theorem identifier attested by the certificate.
    pub theorem: String,
    /// Hex-encoded SHA-256 certificate digest.
    pub digest: String,
    /// Hex-encoded SHA-256 hash of the pre-rewrite density.
    pub pre_hash: String,
    /// Hex-encoded SHA-256 hash of the post-rewrite density.
    pub post_hash: String,
    /// Eliminated or reparameterized parameter name (or stabilized site summary).
    pub eliminated: String,
    /// Always `true` once replay succeeds.
    pub verified: bool,
}

/// Complete report from certificate replay and differential Bayes-factorization audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Alias of [`Self::passed`] matching CLI/MCP JSON envelopes.
    pub ok: bool,
    /// Model name.
    pub model: String,
    /// Canonical SHA-256 hex digest of the compiled `Model` IR.
    pub model_hash: String,
    /// `true` iff both the value Bayes-factorization check and the FD gradient spot-check
    /// passed and every emitted certificate replayed cleanly.
    pub passed: bool,
    /// Largest observed Bayes-factorization discrepancy across all probes and latent shifts.
    pub max_diff: f64,
    /// Effective value acceptance threshold (`AUDIT_TOL + AUDIT_REL_TOL * max |log p|`).
    pub tolerance: f64,
    /// `true` iff every checked unconstrained coordinate matched its central finite-difference
    /// gradient within [`Self::grad_tolerance`].
    pub grad_passed: bool,
    /// Largest observed analytic-vs-FD gradient discrepancy across checked coordinates.
    pub grad_max_diff: f64,
    /// Effective gradient acceptance threshold across checked coordinates.
    pub grad_tolerance: f64,
    /// Number of unconstrained coordinates checked via central finite differences.
    pub grad_coords_checked: usize,
    /// Number of verified rewrite certificates across Passes 1, 3, 4 (1D & MV), and 5.
    pub certificates_verified: usize,
    /// Detailed metadata for each verified certificate in execution order.
    pub certificates: Vec<VerifiedCertificate>,
    /// Tamper-evident `numenomics-receipt/v1` verification receipt.
    pub receipt: VerificationReceipt,
}

/// Replays every emitted rewrite certificate in `plan` across Pass 1 (`fp_stabilize`),
/// Pass 3 (HMM marginalization), Pass 4 (1D and multivariate `BlockDiag` Gaussian elimination),
/// and Pass 5 (non-centering) via [`CompiledPlan::replay_certificates`].
///
/// # Errors
/// Returns an error string if any certificate fails independent replay in `numenomics-cert`
/// or if the final density hash does not match `plan.post_constrained`.
pub fn replay_plan_certificates(
    plan: &CompiledPlan,
) -> Result<(Vec<VerifiedCertificate>, Vec<AssumedEntry>), String> {
    let steps = plan
        .replay_certificates()
        .map_err(|e| format!("certificate verification failed: {e}"))?;
    let mut replayed = Vec::with_capacity(steps.len());
    let mut assumed = Vec::new();

    for step in steps {
        let cert = step.certificate;
        let target = step.target.into_owned();
        if let Evidence::Assumed { by } = step.evidence {
            assumed.push(AssumedEntry {
                key: format!("{}:{target}", cert.rule_id),
                by: by.clone(),
                reason: format!(
                    "pass {} rewrite `{}` marked Assumed",
                    step.pass, cert.rule_id
                ),
            });
        }
        if let CertWitness::NonGaussianConjugate(w) = &cert.witness
            && let Some(note) = w.trusted_composition_note()
        {
            assumed.push(AssumedEntry {
                key: format!("{}:{target}:trusted_composition", cert.rule_id),
                by: "numenomics-passes/conjugate".to_owned(),
                reason: note.to_owned(),
            });
        }
        replayed.push(VerifiedCertificate {
            pass: step.pass,
            rule_id: cert.rule_id.clone(),
            theorem: cert.theorem.clone(),
            digest: cert.digest.to_hex(),
            pre_hash: cert.pre_density_hash.to_hex(),
            post_hash: cert.post_density_hash.to_hex(),
            eliminated: target,
            verified: true,
        });
    }

    Ok((replayed, assumed))
}

/// Runs full certificate replay and the differential Bayes-factorization audit on `plan`
/// bound to `bound`, returning an [`AuditReport`] with a tamper-evident receipt.
///
/// # Errors
/// Returns an error if certificate replay fails, posterior binding fails, or an evaluator
/// faults / leaves support at an audit probe.
pub fn audit_plan(plan: &CompiledPlan, bound: &BoundData) -> Result<AuditReport, String> {
    let model_hash = plan.model_hash.to_hex();
    let (certificates, assumed) = replay_plan_certificates(plan)?;
    let certificates_verified = certificates.len();
    let proven: Vec<ProvenRewriteEntry> = certificates
        .iter()
        .map(|item| ProvenRewriteEntry {
            rule: item.rule_id.clone(),
            theorem: item.theorem.clone(),
            cert_digest: item.digest.clone(),
            pre_hash: item.pre_hash.clone(),
            post_hash: item.post_hash.clone(),
        })
        .collect();

    let posterior = ReducedPosterior::bind(plan.clone(), bound)?;
    let diff = differential_audit(&posterior, bound)?;
    let passed = diff.passed && diff.grad_passed;

    let mut unverified = Vec::new();
    if !plan.bijectors.is_empty() {
        let bijector_reason = if passed {
            format!(
                "{} unconstrained bijector transform(s) differentially checked (value+grad) \
                 against RefInterpreter and central FD (passed: max_diff={:.3e} < tol={:.3e} \
                 across {} probes; grad_max_diff={:.3e} < grad_tol={:.3e} across {} coords)",
                plan.bijectors.len(),
                diff.max_diff,
                diff.tolerance,
                diff.n_points,
                diff.grad_max_diff,
                diff.grad_tolerance,
                diff.grad_coords_checked,
            )
        } else {
            format!(
                "{} unconstrained bijector transform(s) FAILED differential check (value+grad) \
                 (value_passed={}, max_diff={:.3e}, tol={:.3e}; grad_passed={}, \
                 grad_max_diff={:.3e}, grad_tol={:.3e} across {} coords)",
                plan.bijectors.len(),
                diff.passed,
                diff.max_diff,
                diff.tolerance,
                diff.grad_passed,
                diff.grad_max_diff,
                diff.grad_tolerance,
                diff.grad_coords_checked,
            )
        };
        unverified.push(UnverifiedEntry {
            pass: 6,
            rule: "bijectors.apply".to_owned(),
            reason: bijector_reason,
        });
    }
    if !diff.passed {
        unverified.push(UnverifiedEntry {
            pass: 0,
            rule: "audit.differential".to_owned(),
            reason: format!(
                "differential Bayes-factorization value audit FAILED against RefInterpreter \
                 (max_diff={:.3e} >= tol={:.3e} across {} probes)",
                diff.max_diff, diff.tolerance, diff.n_points,
            ),
        });
    }
    if !diff.grad_passed {
        unverified.push(UnverifiedEntry {
            pass: 0,
            rule: "audit.gradient_fd".to_owned(),
            reason: format!(
                "finite-difference gradient spot-check FAILED (grad_max_diff={:.3e} >= \
                 grad_tol={:.3e} across {} coords)",
                diff.grad_max_diff, diff.grad_tolerance, diff.grad_coords_checked,
            ),
        });
    }

    let receipt = VerificationReceipt::new(
        &plan.model.name,
        &model_hash,
        proven,
        assumed,
        unverified,
        passed,
    );

    Ok(AuditReport {
        ok: passed,
        model: plan.model.name.clone(),
        model_hash,
        passed,
        max_diff: diff.max_diff,
        tolerance: diff.tolerance,
        grad_passed: diff.grad_passed,
        grad_max_diff: diff.grad_max_diff,
        grad_tolerance: diff.grad_tolerance,
        grad_coords_checked: diff.grad_coords_checked,
        certificates_verified,
        certificates,
        receipt,
    })
}

/// Largest violation of the module-level Bayes-factorization identity over all probe points.
///
/// # Errors
/// Returns an error if a probe cannot be built for some support, or if either evaluator
/// faults or leaves the support at a probe.
pub fn max_discrepancy(posterior: &ReducedPosterior, bound: &BoundData) -> Result<f64, String> {
    Ok(differential_audit_values(posterior, bound)?.max_diff)
}

/// Sampling coordinates of audit probe `0`, a point inside the support of every parameter.
///
/// # Errors
/// Returns an error if a state variable has a support without a probe.
pub fn interior_point(posterior: &ReducedPosterior, bound: &BoundData) -> Result<Vec<f64>, String> {
    ThetaProbe::build(posterior.plan(), bound, 0)?.sampling_coords(posterior)
}

/// Returns `plan` with Pass 6 charts applied to its constrained density, so vector parameters
/// can be bound at `optimize < 6`. Charts change coordinates only, not the density under audit.
#[must_use]
pub fn with_charts(plan: &CompiledPlan) -> CompiledPlan {
    let bijectors = derive_bijectors(&plan.post_constrained);
    CompiledPlan {
        unconstrained: plan
            .post_constrained
            .clone()
            .into_unconstrained(bijectors.clone()),
        bijectors,
        optimize: 6,
        coordinates: CoordinateSpace::Unconstrained,
        ..plan.clone()
    }
}

/// Resolves a dimension length from static declarations or `dim_sizes`, returning `None`
/// when a dynamic dimension is not present in `dim_sizes`.
#[must_use]
pub fn try_resolve_dim_len(
    model: &Model,
    dim_id: DimId,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    let d = model.dim(dim_id)?;
    match &d.size {
        Size::Static(n) => Some(*n),
        Size::Dynamic(name) => dim_sizes
            .get(name)
            .or_else(|| dim_sizes.get(&d.name))
            .copied(),
    }
}

/// Resolves a dimension length across BOTH `plan.post_constrained.dims` (which may introduce
/// pass-local static dimensions such as Pass 5 Circulant GP `embed_dim`) and `plan.model.dims`.
#[must_use]
pub fn try_resolve_plan_dim_len(
    plan: &CompiledPlan,
    dim_id: DimId,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    if let Some(d) = plan.post_constrained.dims.iter().find(|dd| dd.id == dim_id) {
        return match &d.size {
            Size::Static(n) => Some(*n),
            Size::Dynamic(name) => dim_sizes
                .get(name)
                .or_else(|| dim_sizes.get(&d.name))
                .copied(),
        };
    }
    try_resolve_dim_len(&plan.model, dim_id, dim_sizes)
}

/// Counts total constrained scalar coordinates across `plan.post_constrained.state_vars` using
/// combined `plan.post_constrained.dims` + `plan.model.dims` resolution.
#[must_use]
pub fn try_count_plan_state_coords(
    plan: &CompiledPlan,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    let mut total = 0usize;
    for v in &plan.post_constrained.state_vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod = prod.checked_mul(try_resolve_plan_dim_len(plan, did, dim_sizes)?)?;
        }
        total = total.checked_add(prod)?;
    }
    Some(total)
}

/// Counts total scalar coordinates across `vars` when every referenced dimension is known.
#[must_use]
pub fn try_count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod = prod.checked_mul(try_resolve_dim_len(model, did, dim_sizes)?)?;
        }
        total = total.checked_add(prod)?;
    }
    Some(total)
}

/// Counts total scalar coordinates across `vars`, defaulting unknown dynamic dimensions to `1`.
#[must_use]
pub fn count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod *= try_resolve_dim_len(model, did, dim_sizes).unwrap_or(1);
        }
        total += prod;
    }
    total
}

/// Counts the exact unconstrained sampling dimension of `plan` (accounting for `Simplex`,
/// `ZeroSum`, `CholCorr`, and `SpdChol` bijectors) when every dynamic dimension is bound.
#[must_use]
pub fn try_count_reduced_coords(
    plan: &CompiledPlan,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    if plan.coordinates != CoordinateSpace::Unconstrained {
        return try_count_plan_state_coords(plan, dim_sizes);
    }
    let resolve_post_dim = |did: DimId| try_resolve_plan_dim_len(plan, did, dim_sizes);
    let mut total = 0usize;
    for v in &plan.post_constrained.state_vars {
        let mut c_len = 1usize;
        for &did in &v.ty.dims {
            c_len = c_len.checked_mul(resolve_post_dim(did)?)?;
        }
        let bij = plan
            .bijectors
            .iter()
            .find(|b| b.var == v.id)
            .map(|b| &b.bijector);
        let u_len = match bij {
            Some(BijectorKind::Simplex { dim } | BijectorKind::ZeroSum { dim }) => {
                let k = resolve_post_dim(*dim)?;
                if k > 0 && c_len.is_multiple_of(k) {
                    (c_len / k) * k.saturating_sub(1)
                } else {
                    c_len
                }
            }
            Some(BijectorKind::CholCorr { dim }) => {
                let k = resolve_post_dim(*dim)?;
                if k > 0 && c_len.is_multiple_of(k * k) {
                    (c_len / (k * k)) * (k * k.saturating_sub(1) / 2)
                } else {
                    c_len
                }
            }
            Some(BijectorKind::SpdChol { rows, cols }) => {
                let m = resolve_post_dim(*rows)?;
                let n = resolve_post_dim(*cols)?;
                if m > 0 && n > 0 && n <= m && c_len.is_multiple_of(m * n) {
                    (c_len / (m * n)) * (m * n - n * (n - 1) / 2)
                } else {
                    c_len
                }
            }
            Some(BijectorKind::Spd { dim }) => {
                let k = resolve_post_dim(*dim)?;
                if k > 0 && c_len.is_multiple_of(k * k) {
                    (c_len / (k * k)) * (k * (k + 1) / 2)
                } else {
                    c_len
                }
            }
            _ => c_len,
        };
        total = total.checked_add(u_len)?;
    }
    Some(total)
}

/// Counts the unconstrained sampling dimension of `plan`, falling back to constrained coords
/// with default length `1` if any dynamic dimension is unbound.
#[must_use]
pub fn count_reduced_coords(plan: &CompiledPlan, dim_sizes: &BTreeMap<String, usize>) -> usize {
    try_count_reduced_coords(plan, dim_sizes).unwrap_or_else(|| {
        let mut total = 0usize;
        for v in &plan.post_constrained.state_vars {
            let mut prod = 1usize;
            for &did in &v.ty.dims {
                prod *= try_resolve_plan_dim_len(plan, did, dim_sizes).unwrap_or(1);
            }
            total += prod;
        }
        total
    })
}

/// Replaces the first line of `plan.explain(...)` with concrete or symbolic sampling dimension
/// counts consistent with `orig_dim` and `reduced_dim`.
#[must_use]
pub fn normalize_explain_dim_header(
    explain: &str,
    orig_dim: Option<usize>,
    reduced_dim: Option<usize>,
) -> String {
    let header = match (orig_dim, reduced_dim) {
        (Some(orig), Some(reduced)) if orig > 0 => {
            #[allow(clippy::cast_precision_loss)]
            let pct = 100.0 * ((orig.saturating_sub(reduced)) as f64) / (orig as f64);
            format!("  {orig} → {reduced} sampling dimensions  ({pct:.2}% reduced)")
        }
        (Some(0), Some(0)) => "  0 → 0 sampling dimensions".to_owned(),
        _ => "  symbolic sampling dimensions (pass --data to compute concrete counts)".to_owned(),
    };
    match explain.split_once('\n') {
        Some((first, rest)) if first.contains("sampling dimensions") => {
            format!("{header}\n{rest}")
        }
        _ => explain.to_owned(),
    }
}

struct ProbeGradSnapshot {
    q: Vec<f64>,
    log_p: f64,
    grad: Vec<f64>,
}

struct ValueAuditOutcome {
    max_diff: f64,
    tolerance: f64,
    n_points: usize,
    passed: bool,
    probe0: Option<ProbeGradSnapshot>,
}

fn differential_audit_values(
    posterior: &ReducedPosterior,
    bound: &BoundData,
) -> Result<ValueAuditOutcome, String> {
    let plan = posterior.plan();
    let ode_rtol = factor_ode_rtol(&plan.model, bound);
    let data = bound_to_ref_data(bound);
    let interp = RefInterpreter::new(&plan.model);
    let mut evaluator = posterior.evaluator();
    let mut grad = vec![0.0_f64; posterior.layout().total_dim];
    let mut max_disc = 0.0_f64;
    let mut max_tol = ode_rtol.map_or(AUDIT_TOL, |rt| {
        (1e3 * rt).clamp(AUDIT_TOL, MAX_ODE_AUDIT_ABS_TOL)
    });
    let mut n_points = 0usize;
    let mut all_passed = true;
    let mut probe0: Option<ProbeGradSnapshot> = None;

    for probe_idx in 0..N_THETA_PROBES {
        let probe = ThetaProbe::build(plan, bound, probe_idx)?;
        let q = probe.sampling_coords(posterior)?;
        let eval_lp = finite_with_data(
            evaluator.value_grad(&q, &mut grad),
            "reduced evaluator",
            &plan.model,
            bound,
        )?;
        if probe_idx == 0 {
            probe0 = Some(ProbeGradSnapshot {
                q: q.clone(),
                log_p: eval_lp,
                grad: grad.clone(),
            });
        }
        let marginal = eval_lp - probe.log_jacobian;

        let mut params = ParamEnv {
            reals: probe.model_reals(plan),
            ..ParamEnv::new()
        };
        for var in &plan.model.vars {
            if var.kind == VarKind::Param && var.ty.support.is_finite() {
                let len = var_len(&plan.model, &bound.dim_sizes, var);
                params.discrete.insert(var.name.clone(), vec![0; len]);
            }
        }
        let non_center_log_jacobian =
            apply_non_centerings(plan, &data, bound, &probe, &mut params)?;
        let paths = plan
            .hmm_marginals
            .iter()
            .map(|hmm| HmmPathPosterior::build(plan, hmm, &data, &params))
            .collect::<Result<Vec<_>, _>>()?;

        for (shift_idx, &shift) in LATENT_SHIFTS.iter().enumerate() {
            let mut conditional = place_gaussian_latents(posterior, &q, shift, &mut params)?;
            for path in &paths {
                let z = path.probe_path(shift_idx);
                conditional += path.log_prob(&z);
                params.discrete.insert(path.name.clone(), z);
            }
            let joint = finite(
                interp.eval_log_density(&data, &params),
                "Reference Interpreter",
            )?;
            let ref_lp = joint + non_center_log_jacobian;
            let cand_lp = marginal + conditional;
            let disc = (ref_lp - cand_lp).abs();
            if !disc.is_finite() {
                return Err("non-finite audit discrepancy".to_owned());
            }
            let tol = point_tolerance(ref_lp, cand_lp, ode_rtol);
            n_points += 1;
            if disc >= tol {
                all_passed = false;
            }
            max_disc = max_disc.max(disc);
            max_tol = max_tol.max(tol);
        }
    }
    Ok(ValueAuditOutcome {
        max_diff: max_disc,
        tolerance: max_tol,
        n_points,
        passed: all_passed,
        probe0,
    })
}

/// Spot-checks analytic gradients of `posterior` against central finite differences at
/// probe 0 across up to [`MAX_GRAD_CHECK_COORDS`] evenly strided coordinates.
fn check_gradients_fd(
    posterior: &ReducedPosterior,
    q0: &[f64],
    log_p0: f64,
    analytic_grad: &[f64],
    ode_rtol: Option<f64>,
) -> Result<(f64, f64, usize, bool), String> {
    let dim = q0.len();
    if dim == 0 {
        return Ok((0.0, GRAD_AUDIT_TOL, 0, true));
    }

    let indices: Vec<usize> = if dim <= MAX_GRAD_CHECK_COORDS {
        (0..dim).collect()
    } else {
        (0..MAX_GRAD_CHECK_COORDS)
            .map(|k| k * (dim - 1) / (MAX_GRAD_CHECK_COORDS - 1))
            .collect()
    };

    let mut evaluator = posterior.evaluator();
    let mut q_pert = q0.to_vec();
    let mut scratch_grad = vec![0.0_f64; dim];
    let mut max_diff = 0.0_f64;
    let mut max_tol = GRAD_AUDIT_TOL;
    let mut checked = 0usize;
    let mut passed = true;

    for idx in indices {
        let g = analytic_grad[idx];
        if !g.is_finite() {
            return Err(format!(
                "reduced evaluator returned non-finite gradient[{idx}] = {g}"
            ));
        }
        let step_scale = ode_rtol.map_or(1e-6, |rt| (rt.cbrt() * 0.1).clamp(1e-6, 1e-3));
        let base_h = step_scale * (1.0 + q0[idx].abs());
        let mut fd_val: Option<f64> = None;
        for shrink in 0..4u32 {
            let h = base_h * 0.5_f64.powi(shrink.cast_signed());
            q_pert[idx] = q0[idx] + h;
            let plus = evaluator.value_grad(&q_pert, &mut scratch_grad);
            q_pert[idx] = q0[idx] - h;
            let minus = evaluator.value_grad(&q_pert, &mut scratch_grad);
            q_pert[idx] = q0[idx];
            if let (Outcome::Finite(lp_p), Outcome::Finite(lp_m)) = (plus, minus) {
                fd_val = Some((lp_p - lp_m) / (2.0 * h));
                break;
            }
        }
        let Some(fd) = fd_val else {
            continue;
        };
        let err = (g - fd).abs();
        if !err.is_finite() {
            return Err(format!("non-finite gradient discrepancy at coord {idx}"));
        }
        let tol = grad_tolerance(g, fd, log_p0, ode_rtol);
        checked += 1;
        if err >= tol {
            passed = false;
        }
        max_diff = max_diff.max(err);
        max_tol = max_tol.max(tol);
    }

    Ok((max_diff, max_tol, checked, passed))
}

fn differential_audit(
    posterior: &ReducedPosterior,
    bound: &BoundData,
) -> Result<DifferentialOutcome, String> {
    let ode_rtol = factor_ode_rtol(&posterior.plan().model, bound);
    let val = differential_audit_values(posterior, bound)?;
    let (grad_max_diff, grad_tolerance, grad_coords_checked, grad_passed) =
        if let Some(snap) = val.probe0 {
            check_gradients_fd(posterior, &snap.q, snap.log_p, &snap.grad, ode_rtol)?
        } else {
            (0.0, GRAD_AUDIT_TOL, 0, true)
        };
    Ok(DifferentialOutcome {
        max_diff: val.max_diff,
        tolerance: val.tolerance,
        n_points: val.n_points,
        passed: val.passed,
        grad_max_diff,
        grad_tolerance,
        grad_coords_checked,
        grad_passed,
    })
}

fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    }
}

fn resolve_dim_len(model: &Model, dim_id: DimId, dim_sizes: &BTreeMap<String, usize>) -> usize {
    let Some(d) = model.dim(dim_id) else {
        return 1;
    };
    match &d.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => dim_sizes.get(name).copied().unwrap_or(1),
    }
}

fn finite(outcome: Outcome, who: &str) -> Result<f64, String> {
    match outcome {
        Outcome::Finite(v) => Ok(v),
        Outcome::OutsideSupport => Err(format!("{who} reported OutsideSupport at an audit probe")),
        Outcome::Fault { kind, message, .. } => Err(format!("{who} fault ({kind}): {message}")),
    }
}

fn finite_with_data(
    outcome: Outcome,
    who: &str,
    model: &Model,
    bound: &BoundData,
) -> Result<f64, String> {
    match outcome {
        Outcome::Finite(v) => Ok(v),
        Outcome::OutsideSupport => {
            if let Some(detail) = diagnose_outside_support_data(model, bound) {
                Err(format!(
                    "{who} reported OutsideSupport at an audit probe ({detail})"
                ))
            } else {
                Err(format!("{who} reported OutsideSupport at an audit probe"))
            }
        }
        Outcome::Fault { kind, message, .. } => Err(format!("{who} fault ({kind}): {message}")),
    }
}

enum ParticipatingData<'a> {
    All(&'a str),
    Indexed(&'a str, Vec<usize>),
}

/// Resolves which elements of a `Stage::Data` variable actually participate in `expr_id`
/// for `factor`. Never returns unindexed/unused elements of a gathered array.
fn resolve_participating_data<'a>(
    model: &'a Model,
    factor_plates: &[DimId],
    expr_id: ExprId,
    bound: &BoundData,
) -> Option<ParticipatingData<'a>> {
    let expr = model.exprs.get(expr_id)?;
    match &expr.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            let var = model.var(*vid)?;
            (var.kind == VarKind::Data).then_some(ParticipatingData::All(var.name.as_str()))
        }
        ExprKind::Gather {
            source, dim, index, ..
        } => {
            let ExprKind::Atom {
                atom: Atom::Ref(src_vid),
                ..
            } = &model.exprs.get(*source)?.kind
            else {
                return None;
            };
            let src_var = model.var(*src_vid)?;
            if src_var.kind != VarKind::Data || src_var.ty.dims.len() != 1 {
                return None;
            }
            match &model.exprs.get(*index)?.kind {
                ExprKind::Atom {
                    atom: Atom::PlateIndex(p_dim),
                    ..
                } if p_dim == dim && factor_plates.contains(p_dim) => {
                    Some(ParticipatingData::All(src_var.name.as_str()))
                }
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Int(k)),
                    ..
                } => usize::try_from(*k)
                    .ok()
                    .map(|idx| ParticipatingData::Indexed(src_var.name.as_str(), vec![idx])),
                ExprKind::Gather {
                    source: idx_src,
                    dim: idx_dim,
                    index: idx_inner,
                    ..
                } => {
                    let ExprKind::Atom {
                        atom: Atom::PlateIndex(p_dim),
                        ..
                    } = &model.exprs.get(*idx_inner)?.kind
                    else {
                        return None;
                    };
                    if p_dim != idx_dim || !factor_plates.contains(p_dim) {
                        return None;
                    }
                    let ExprKind::Atom {
                        atom: Atom::Ref(idx_vid),
                        ..
                    } = &model.exprs.get(*idx_src)?.kind
                    else {
                        return None;
                    };
                    let idx_var = model.var(*idx_vid)?;
                    if idx_var.kind != VarKind::Data {
                        return None;
                    }
                    let idx_vals = bound.ints.get(&idx_var.name)?;
                    let indices: Vec<usize> = idx_vals
                        .iter()
                        .filter_map(|&k| usize::try_from(k).ok())
                        .collect();
                    Some(ParticipatingData::Indexed(src_var.name.as_str(), indices))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn find_non_positive_real(
    part: &ParticipatingData<'_>,
    bound: &BoundData,
) -> Option<(String, f64)> {
    match part {
        ParticipatingData::All(name) => {
            let vals = bound.reals.get(*name)?;
            vals.iter()
                .copied()
                .find(|&v| v <= 0.0 || !v.is_finite())
                .map(|bad| ((*name).to_owned(), bad))
        }
        ParticipatingData::Indexed(name, indices) => {
            let vals = bound.reals.get(*name)?;
            for &idx in indices {
                if let Some(&v) = vals.get(idx)
                    && (v <= 0.0 || !v.is_finite())
                {
                    return Some(((*name).to_owned(), v));
                }
            }
            None
        }
    }
}

fn find_negative_int(part: &ParticipatingData<'_>, bound: &BoundData) -> Option<(String, i64)> {
    match part {
        ParticipatingData::All(name) => {
            let vals = bound.ints.get(*name)?;
            vals.iter()
                .copied()
                .find(|&v| v < 0)
                .map(|bad| ((*name).to_owned(), bad))
        }
        ParticipatingData::Indexed(name, indices) => {
            let vals = bound.ints.get(*name)?;
            for &idx in indices {
                if let Some(&v) = vals.get(idx)
                    && v < 0
                {
                    return Some(((*name).to_owned(), v));
                }
            }
            None
        }
    }
}

fn diagnose_outside_support_data(model: &Model, bound: &BoundData) -> Option<String> {
    for factor in &model.factors {
        // Skip factors with modifiers (`| mi(...)`, `| trunc(...)`, etc.) where masked or
        // conditionally excluded entries may hold placeholder values.
        if factor.modifier.is_some() {
            continue;
        }
        let FactorKind::Dist {
            family,
            value,
            args,
            ..
        } = &factor.kind
        else {
            continue;
        };
        let pos_indices: &[usize] = match family {
            DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel
            | DistFamily::LogNormal => &[1],
            DistFamily::StudentT => &[0, 2],
            DistFamily::HalfNormal
            | DistFamily::HalfCauchy
            | DistFamily::Exponential
            | DistFamily::Poisson => &[0],
            DistFamily::HalfStudentT
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::Weibull
            | DistFamily::Beta
            | DistFamily::Pareto => &[0, 1],
            _ => &[],
        };
        for &idx in pos_indices {
            if let Some(&arg_id) = args.get(idx)
                && let Some(part) = resolve_participating_data(model, &factor.plates, arg_id, bound)
                && let Some((name, bad)) = find_non_positive_real(&part, bound)
            {
                return Some(format!(
                    "data `{name}` must be strictly positive and finite, got {bad}"
                ));
            }
        }
        if matches!(
            family,
            DistFamily::Poisson
                | DistFamily::PoissonLog
                | DistFamily::Binomial
                | DistFamily::BinomialLogit
                | DistFamily::NegBinomial2
                | DistFamily::NegBinomial2Log
        ) && let Some(part) = resolve_participating_data(model, &factor.plates, *value, bound)
            && let Some((name, bad)) = find_negative_int(&part, bound)
        {
            return Some(format!(
                "data `{name}` must be a non-negative count, got {bad}"
            ));
        }
    }
    None
}

fn var_len(model: &Model, dim_sizes: &BTreeMap<String, usize>, var: &VarDecl) -> usize {
    var.ty
        .dims
        .iter()
        .map(|&d| resolve_dim_len(model, d, dim_sizes))
        .product()
}

fn plan_var_len(plan: &CompiledPlan, dim_sizes: &BTreeMap<String, usize>, var: &VarDecl) -> usize {
    var.ty
        .dims
        .iter()
        .map(|&d| try_resolve_plan_dim_len(plan, d, dim_sizes).unwrap_or(1))
        .product()
}

/// One constrained state `θ`, in `plan.post_constrained.state_vars` order.
struct ThetaProbe {
    values: Vec<Vec<f64>>,
    log_jacobian: f64,
}

impl ThetaProbe {
    fn build(plan: &CompiledPlan, bound: &BoundData, probe_idx: usize) -> Result<Self, String> {
        let charted = plan.coordinates == CoordinateSpace::Unconstrained;
        let mut values = Vec::with_capacity(plan.post_constrained.state_vars.len());
        let mut log_jacobian = 0.0;
        for (var_idx, var) in plan.post_constrained.state_vars.iter().enumerate() {
            let support = ProbeSupport::resolve(plan, bound, var)?;
            let len = plan_var_len(plan, &bound.dim_sizes, var);
            let x = support.interior(len, var_idx, probe_idx);
            if charted {
                log_jacobian += support.log_jacobian(&x);
            }
            values.push(x);
        }
        Ok(Self {
            values,
            log_jacobian,
        })
    }

    fn sampling_coords(&self, posterior: &ReducedPosterior) -> Result<Vec<f64>, String> {
        posterior.inverse_transform(&self.values.concat())
    }

    fn value(&self, plan: &CompiledPlan, var: VarId) -> Option<&[f64]> {
        let idx = plan
            .post_constrained
            .state_vars
            .iter()
            .position(|v| v.id == var)?;
        Some(&self.values[idx])
    }

    /// State values under the names of the original model, which has no non-centered `ζ`.
    fn model_reals(&self, plan: &CompiledPlan) -> BTreeMap<String, Vec<f64>> {
        plan.post_constrained
            .state_vars
            .iter()
            .zip(&self.values)
            .filter(|(var, _)| plan.model.var(var.id).is_some())
            .map(|(var, x)| (var.name.clone(), x.clone()))
            .collect()
    }
}

/// A [`Support`] with its bounds evaluated and its structured axis sized.
enum ProbeSupport {
    Real,
    Lower(f64),
    Upper(f64),
    Interval(f64, f64),
    Ordered(usize),
    PositiveOrdered(usize),
    Simplex(usize),
    ZeroSum(usize),
    CholCorr(usize),
    CholCov(usize, usize),
    Spd(usize),
    UnitVector(usize),
}

#[allow(clippy::cast_precision_loss)]
impl ProbeSupport {
    fn resolve(plan: &CompiledPlan, bound: &BoundData, var: &VarDecl) -> Result<Self, String> {
        let axis = |dim| try_resolve_plan_dim_len(plan, dim, &bound.dim_sizes).unwrap_or(1);
        Ok(match var.ty.support {
            Support::Real => Self::Real,
            Support::Lower(lo) => Self::Lower(const_bound(plan, lo)?),
            Support::Upper(hi) => Self::Upper(const_bound(plan, hi)?),
            Support::Interval(lo, hi) => {
                Self::Interval(const_bound(plan, lo)?, const_bound(plan, hi)?)
            }
            Support::Ordered(dim) => Self::Ordered(axis(dim)),
            Support::PositiveOrdered(dim) => Self::PositiveOrdered(axis(dim)),
            Support::Simplex(dim) => Self::Simplex(axis(dim)),
            Support::ZeroSum(dim) => Self::ZeroSum(axis(dim)),
            Support::CholCorr(dim) => Self::CholCorr(axis(dim)),
            Support::CholCov(r, c) => Self::CholCov(axis(r), axis(c)),
            Support::Spd(dim) => Self::Spd(axis(dim)),
            Support::UnitVector(dim) => Self::UnitVector(axis(dim)),
            ref other @ Support::Finite(_) => {
                return Err(format!(
                    "audit has no probe for support {other:?} of `{}`",
                    var.name
                ));
            }
        })
    }

    /// Row length of the structured axis; `1` for elementwise supports.
    const fn row_len(&self) -> usize {
        match *self {
            Self::Real | Self::Lower(_) | Self::Upper(_) | Self::Interval(..) => 1,
            Self::Ordered(k)
            | Self::PositiveOrdered(k)
            | Self::Simplex(k)
            | Self::ZeroSum(k)
            | Self::UnitVector(k) => k,
            Self::CholCorr(k) | Self::Spd(k) => k * k,
            Self::CholCov(m, n) => m * n,
        }
    }

    /// A point strictly inside the support that differs by variable, probe and element.
    fn interior(&self, len: usize, var_idx: usize, probe_idx: usize) -> Vec<f64> {
        let row_len = self.row_len().max(1);
        (0..len / row_len)
            .flat_map(|row| self.interior_row(var_idx, probe_idx, row))
            .collect()
    }

    fn interior_row(&self, var_idx: usize, probe_idx: usize, row: usize) -> Vec<f64> {
        let offset =
            0.35 * probe_idx as f64 + 0.17 * (var_idx % 4) as f64 + 0.11 * (row % 7) as f64;
        let wave = |k: usize| {
            (0.618_033_988_749_895 * (k + 1) as f64
                + 0.414_213_562_373_095 * (row + 1) as f64
                + 0.29 * probe_idx as f64
                + 0.13 * var_idx as f64)
                .fract()
        };
        match *self {
            Self::Real => vec![[0.25, -0.65, 1.15][probe_idx % 3] + 0.1 * offset],
            Self::Lower(lo) => vec![lo + 0.65 + offset],
            Self::Upper(hi) => vec![hi - 0.65 - offset],
            Self::Interval(lo, hi) => vec![lo + (0.1 + 0.8 * wave(0)) * (hi - lo)],
            Self::Ordered(k) => (0..k)
                .scan(-0.9 + 0.1 * offset, |acc, idx| {
                    *acc += 0.2 + wave(idx);
                    Some(*acc)
                })
                .collect(),
            Self::PositiveOrdered(k) => (0..k)
                .scan(0.0, |acc, idx| {
                    *acc += 0.25 + wave(idx);
                    Some(*acc)
                })
                .collect(),
            Self::Simplex(k) => {
                let weights: Vec<f64> = (0..k).map(|idx| 0.3 + wave(idx)).collect();
                let total: f64 = weights.iter().sum();
                weights.iter().map(|w| w / total).collect()
            }
            Self::ZeroSum(k) => {
                let raw: Vec<f64> = (0..k).map(wave).collect();
                let mean = raw.iter().sum::<f64>() / k.max(1) as f64;
                raw.iter().map(|x| x - mean).collect()
            }
            Self::CholCorr(k) => {
                let mut factor = vec![0.0; k * k];
                for i in 0..k {
                    let bound = 0.8 / (i.max(1) as f64).sqrt();
                    let mut rest = 1.0;
                    for j in 0..i {
                        let entry = bound * (2.0 * wave(i * k + j) - 1.0);
                        factor[i * k + j] = entry;
                        rest -= entry * entry;
                    }
                    factor[i * k + i] = rest.sqrt();
                }
                factor
            }
            Self::CholCov(m, n) => {
                let mut factor = vec![0.0; m * n];
                for i in 0..m {
                    let max_j = i.min(n.saturating_sub(1));
                    for j in 0..=max_j {
                        factor[i * n + j] = if i == j {
                            0.5 + wave(i * n + j)
                        } else {
                            0.5 * (2.0 * wave(i * n + j) - 1.0)
                        };
                    }
                }
                factor
            }
            Self::Spd(k) => {
                let mut factor = vec![0.0; k * k];
                for i in 0..k {
                    for j in 0..=i {
                        factor[i * k + j] = if i == j {
                            0.5 + wave(i * k + j)
                        } else {
                            0.4 * (2.0 * wave(i * k + j) - 1.0)
                        };
                    }
                }
                let mut sigma = vec![0.0; k * k];
                for i in 0..k {
                    for j in 0..=i {
                        let dot: f64 = (0..=j).map(|p| factor[i * k + p] * factor[j * k + p]).sum();
                        sigma[i * k + j] = dot;
                        sigma[j * k + i] = dot;
                    }
                }
                sigma
            }
            Self::UnitVector(k) => {
                let raw: Vec<f64> = (0..k).map(|idx| 0.3 + wave(idx)).collect();
                let norm = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
                raw.into_iter().map(|v| v / norm).collect()
            }
        }
    }

    /// Closed-form chart Jacobian at constrained `x` (module docs).
    fn log_jacobian(&self, x: &[f64]) -> f64 {
        match *self {
            Self::Real | Self::ZeroSum(_) => 0.0,
            Self::Lower(lo) => x.iter().map(|v| (v - lo).ln()).sum(),
            Self::Upper(hi) => x.iter().map(|v| (hi - v).ln()).sum(),
            Self::Interval(lo, hi) => x
                .iter()
                .map(|v| (v - lo).ln() + (hi - v).ln() - (hi - lo).ln())
                .sum(),
            Self::Ordered(k) => x
                .chunks_exact(k.max(1))
                .flat_map(|row| row.windows(2))
                .map(|w| {
                    let d = w[1] - w[0];
                    // log(sigmoid(softplus^{-1}(d))) = log(1 - exp(-d))
                    (-(-d).exp()).ln_1p()
                })
                .sum(),
            Self::PositiveOrdered(k) => x
                .chunks_exact(k.max(1))
                .map(|row| {
                    let first = row.first().map_or(0.0, |v| v.ln());
                    let rest: f64 = row.windows(2).map(|w| (w[1] - w[0]).ln()).sum();
                    first + rest
                })
                .sum(),
            Self::Simplex(_) => x.iter().map(|v| v.ln()).sum(),
            Self::CholCorr(k) => x
                .chunks_exact((k * k).max(1))
                .map(|l| {
                    (1..k)
                        .map(|i| {
                            let mut rest = 1.0;
                            let mut acc = 2.0 * l[i * k + i].ln();
                            for j in 0..i {
                                acc += 0.5 * f64::ln(rest);
                                rest -= l[i * k + j] * l[i * k + j];
                            }
                            acc
                        })
                        .sum::<f64>()
                })
                .sum(),
            Self::CholCov(m, n) => x
                .chunks_exact((m * n).max(1))
                .map(|l| (0..n).map(|i| l[i * n + i].ln()).sum::<f64>())
                .sum(),
            Self::Spd(k) => x
                .chunks_exact((k * k).max(1))
                .map(|sigma| {
                    let mut packed = Vec::with_capacity(k * (k + 1) / 2);
                    for i in 0..k {
                        for j in 0..=i {
                            packed.push(f64::midpoint(sigma[i * k + j], sigma[j * k + i]));
                        }
                    }
                    let _ = numenomics_core::simd::cholesky_packed_in_place(&mut packed, k);
                    let mut acc = (k as f64) * std::f64::consts::LN_2;
                    for i in 0..k {
                        acc += ((k - i + 1) as f64) * packed[i * (i + 1) / 2 + i].ln();
                    }
                    acc
                })
                .sum(),
            Self::UnitVector(k) => -0.5 * (x.len() / k.max(1)) as f64,
        }
    }
}

fn const_bound(plan: &CompiledPlan, expr: ExprId) -> Result<f64, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(*v as f64),
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => const_bound(plan, args[0]).map(|v| -v),
        _ => Err(format!("expected constant bound expression at {expr:?}")),
    }
}

fn bind_missing_reals(model: &Model, data: &DataEnv, params: &ParamEnv) -> ParamEnv {
    let mut bound = params.clone();
    for var in &model.vars {
        if var.kind == VarKind::Param && !var.ty.support.is_finite() {
            bound
                .reals
                .entry(var.name.clone())
                .or_insert_with(|| vec![0.0; var_len(model, &data.dim_sizes, var)]);
        }
    }
    bound
}

fn build_post_eval_model(plan: &CompiledPlan, emits: Vec<EmitDecl>) -> Model {
    let post_det_by_id: BTreeMap<numenomics_model::VarId, &numenomics_model::VarDecl> = plan
        .post_constrained
        .deterministic_vars
        .iter()
        .map(|v| (v.id, v))
        .collect();
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut vars = Vec::with_capacity(
        plan.model.vars.len()
            + plan.post_constrained.state_vars.len()
            + plan.post_constrained.deterministic_vars.len(),
    );
    for v in &plan.model.vars {
        seen_ids.insert(v.id);
        if v.kind == VarKind::Deterministic
            && let Some(updated) = post_det_by_id.get(&v.id)
        {
            vars.push((*updated).clone());
        } else {
            vars.push(v.clone());
        }
    }
    for v in plan
        .post_constrained
        .state_vars
        .iter()
        .chain(&plan.post_constrained.deterministic_vars)
    {
        if seen_ids.insert(v.id) {
            vars.push(v.clone());
        }
    }
    Model {
        dims: plan.post_constrained.dims.clone(),
        vars,
        exprs: plan.post_constrained.exprs.clone(),
        emits,
        ..plan.model.clone()
    }
}

#[allow(clippy::too_many_lines)]
fn apply_non_centerings(
    plan: &CompiledPlan,
    data: &DataEnv,
    bound: &BoundData,
    probe: &ThetaProbe,
    params: &mut ParamEnv,
) -> Result<f64, String> {
    if plan.non_centerings.is_empty()
        && plan.partial_centerings.is_empty()
        && plan.thin_qr_rewrites.is_empty()
        && plan.helmert_collapses.is_empty()
        && plan.helmert_zero_means.is_empty()
        && plan.circulant_gp_rewrites.is_empty()
    {
        return Ok(0.0);
    }
    let mut scratch = bind_missing_reals(&plan.model, data, params);
    for v in &plan.post_constrained.state_vars {
        if let Some(vals) = probe.value(plan, v.id) {
            scratch.reals.insert(v.name.clone(), vals.to_vec());
        }
    }
    let mut log_jacobian = 0.0;

    for qr in &plan.thin_qr_rewrites {
        let theta = probe
            .value(plan, qr.theta_var)
            .ok_or_else(|| format!("no state for `{}`", qr.theta_name))?;
        let resolve_dim = |dim_id: numenomics_model::DimId| -> Result<usize, String> {
            let d = plan
                .model
                .dim(dim_id)
                .ok_or_else(|| format!("unknown dim {dim_id:?}"))?;
            match &d.size {
                numenomics_model::Size::Static(k) => Ok(*k),
                numenomics_model::Size::Dynamic(name) => data
                    .dim_sizes
                    .get(name)
                    .or_else(|| data.dim_sizes.get(&d.name))
                    .copied()
                    .ok_or_else(|| format!("missing dim size `{}`", d.name)),
            }
        };
        let n = resolve_dim(qr.obs_dim)?;
        let p = resolve_dim(qr.pred_dim)?;
        let x_vals = numenomics_passes::eval_thin_qr_design_matrix(
            &plan.pre_density,
            qr.design_var,
            qr.obs_dim,
            qr.pred_dim,
            qr.transposed,
            bound,
        )
        .map_err(|e| format!("missing design matrix `{}` in audit: {e}", qr.design_name))?;
        let report = numenomics_passes::stan_scaled_thin_qr(
            &x_vals,
            n,
            p,
            numenomics_passes::ThinQrConfig {
                force: true,
                ..numenomics_passes::ThinQrConfig::default()
            },
        )
        .map_err(|e| format!("thin-QR audit failed for `{}`: {e}", qr.beta_name))?;
        let beta = numenomics_passes::thin_qr_reconstruct_beta(&report.r_ast_inv, p, theta);
        log_jacobian += report.log_abs_det_inv;
        scratch.reals.insert(qr.beta_name.clone(), beta.clone());
        params.reals.insert(qr.beta_name.clone(), beta);
    }

    for hc in &plan.helmert_collapses {
        let u_zs = probe
            .value(plan, hc.u_zs_var)
            .ok_or_else(|| format!("no state for `{}`", hc.u_zs_name))?;
        let k = u_zs.len();
        if k == 0 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            log_jacobian += 0.5 * (k as f64).ln();
        }
        if hc.non_centered_zs && k > 1 {
            let sig_model = build_post_eval_model(
                plan,
                vec![EmitDecl {
                    name: "sigma".to_owned(),
                    expr: hc.sigma,
                    ty: Ty::scalar_real(Stage::Param),
                    span: plan.model.span,
                }],
            );
            let vals = RefInterpreter::new(&sig_model)
                .eval_emits(data, &scratch)
                .map_err(|o| format!("Helmert sigma eval for `{}` failed: {o:?}", hc.group_name))?;
            let sigma = vals["sigma"][0];
            #[allow(clippy::cast_precision_loss)]
            {
                log_jacobian += ((k - 1) as f64) * sigma.ln();
            }
        }
    }

    for hz in &plan.helmert_zero_means {
        let u_zs = probe
            .value(plan, hz.u_zs_var)
            .ok_or_else(|| format!("no state for `{}`", hz.u_zs_name))?;
        let k = u_zs.len();
        if k == 0 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            log_jacobian += 0.5 * (k as f64).ln();
        }
        if hz.non_centered_zs && k > 1 {
            let sig_model = build_post_eval_model(
                plan,
                vec![EmitDecl {
                    name: "sigma".to_owned(),
                    expr: hz.sigma,
                    ty: Ty::scalar_real(Stage::Param),
                    span: plan.model.span,
                }],
            );
            let vals = RefInterpreter::new(&sig_model)
                .eval_emits(data, &scratch)
                .map_err(|o| {
                    format!(
                        "Helmert zero-mean sigma eval for `{}` failed: {o:?}",
                        hz.group_name
                    )
                })?;
            let sigma = vals["sigma"][0];
            #[allow(clippy::cast_precision_loss)]
            {
                log_jacobian += ((k - 1) as f64) * sigma.ln();
            }
        }
    }

    for pc in &plan.partial_centerings {
        let zeta = probe
            .value(plan, pc.partial_var)
            .ok_or_else(|| format!("no state for `{}`", pc.partial_name))?;
        let affine = build_post_eval_model(
            plan,
            [("loc", pc.loc), ("scale", pc.scale)]
                .map(|(name, expr)| EmitDecl {
                    name: name.to_owned(),
                    expr,
                    ty: Ty::scalar_real(Stage::Param),
                    span: plan.model.span,
                })
                .to_vec(),
        );
        let values = RefInterpreter::new(&affine)
            .eval_emits(data, &scratch)
            .map_err(|outcome| {
                format!(
                    "Reference Interpreter could not evaluate the prior of `{}`: {outcome:?}",
                    pc.centered_name
                )
            })?;
        let (loc, scale) = (&values["loc"], &values["scale"]);
        let at = |v: &[f64], g: usize| if v.len() == 1 { v[0] } else { v[g] };
        let mut centered = Vec::with_capacity(zeta.len());
        for (g, &z) in zeta.iter().enumerate() {
            let s_g = at(scale, g);
            let alpha_g = if pc.alphas.len() == 1 {
                pc.alphas[0]
            } else {
                pc.alphas[g]
            };
            if pc.from_non_centered {
                let one_m_a = 1.0 - alpha_g;
                #[allow(clippy::float_cmp)]
                let inv_scale_pow = if one_m_a == 0.0 {
                    1.0
                } else if one_m_a == 1.0 {
                    1.0 / s_g
                } else {
                    (1.0 / s_g).powf(one_m_a)
                };
                centered.push(inv_scale_pow * z);
                log_jacobian -= one_m_a * s_g.ln();
            } else {
                #[allow(clippy::float_cmp)]
                let scale_pow = if alpha_g == 0.0 {
                    1.0
                } else if alpha_g == 1.0 {
                    s_g
                } else {
                    s_g.powf(alpha_g)
                };
                centered.push(at(loc, g) + scale_pow * z);
                log_jacobian += alpha_g * s_g.ln();
            }
        }
        scratch
            .reals
            .insert(pc.centered_name.clone(), centered.clone());
        params.reals.insert(pc.centered_name.clone(), centered);
    }

    for nc in &plan.non_centerings {
        let zeta = probe
            .value(plan, nc.non_centered_var)
            .ok_or_else(|| format!("no state for `{}`", nc.non_centered_name))?;
        let affine = build_post_eval_model(
            plan,
            [("loc", nc.loc), ("scale", nc.scale)]
                .map(|(name, expr)| EmitDecl {
                    name: name.to_owned(),
                    expr,
                    ty: Ty::scalar_real(Stage::Param),
                    span: plan.model.span,
                })
                .to_vec(),
        );
        let values = RefInterpreter::new(&affine)
            .eval_emits(data, &scratch)
            .map_err(|outcome| {
                format!(
                    "Reference Interpreter could not evaluate the prior of `{}`: {outcome:?}",
                    nc.centered_name
                )
            })?;
        let (loc, scale) = (&values["loc"], &values["scale"]);
        let at = |v: &[f64], g: usize| if v.len() == 1 { v[0] } else { v[g] };
        let centered: Vec<f64> = zeta
            .iter()
            .enumerate()
            .map(|(g, z)| at(loc, g) + at(scale, g) * z)
            .collect();
        log_jacobian += (0..zeta.len()).map(|g| at(scale, g).ln()).sum::<f64>();
        scratch
            .reals
            .insert(nc.centered_name.clone(), centered.clone());
        params.reals.insert(nc.centered_name.clone(), centered);
    }

    for cgp in &plan.circulant_gp_rewrites {
        let w = probe
            .value(plan, cgp.whitened_var)
            .ok_or_else(|| format!("no state for `{}`", cgp.whitened_name))?;
        let det_binding = plan
            .post_constrained
            .deterministic_vars
            .iter()
            .find(|v| v.id == cgp.gp_var)
            .ok_or_else(|| {
                format!(
                    "missing deterministic binding for circulant GP `{}`",
                    cgp.gp_name
                )
            })?;
        let init_expr = det_binding.init.ok_or_else(|| {
            format!(
                "deterministic binding for circulant GP `{}` has no init",
                cgp.gp_name
            )
        })?;
        let post_eval = build_post_eval_model(
            plan,
            vec![EmitDecl {
                name: cgp.gp_name.clone(),
                expr: init_expr,
                ty: det_binding.ty.clone(),
                span: plan.model.span,
            }],
        );
        let values = RefInterpreter::new(&post_eval)
            .eval_emits(data, &scratch)
            .map_err(|outcome| {
                format!(
                    "Reference Interpreter could not reconstruct circulant GP `{}`: {outcome:?}",
                    cgp.gp_name
                )
            })?;
        let f_vals = values
            .get(&cgp.gp_name)
            .ok_or_else(|| format!("missing emitted circulant GP `{}`", cgp.gp_name))?
            .clone();
        scratch.reals.insert(cgp.gp_name.clone(), f_vals.clone());
        params.reals.insert(cgp.gp_name.clone(), f_vals);

        let prior_factor = plan
            .model
            .factors
            .iter()
            .find(|f| f.id == cgp.prior_factor_id)
            .or_else(|| {
                plan.model.factors.iter().find(|f| {
                    matches!(
                        &f.kind,
                        FactorKind::Dist {
                            family: DistFamily::MvNormal,
                            value,
                            ..
                        } if matches!(
                            plan.model.exprs.get(*value).map(|n| &n.kind),
                            Some(ExprKind::Atom {
                                atom: Atom::Ref(id),
                                ..
                            }) if *id == cgp.gp_var
                        )
                    )
                })
            })
            .ok_or_else(|| {
                format!(
                    "missing original MvNormal prior factor for circulant GP `{}`",
                    cgp.gp_name
                )
            })?;
        let prior_model = Model {
            factors: vec![prior_factor.clone()],
            emits: Vec::new(),
            ..plan.model.clone()
        };
        let log_f_prior = finite(
            RefInterpreter::new(&prior_model).eval_log_density(data, &scratch),
            "Reference Interpreter (circulant GP prior)",
        )?;
        let half_ln_two_pi = 0.5 * std::f64::consts::TAU.ln();
        #[allow(clippy::cast_precision_loss)]
        let log_whitened_prior =
            -(w.len() as f64) * half_ln_two_pi - 0.5 * w.iter().map(|v| v * v).sum::<f64>();
        log_jacobian += log_whitened_prior - log_f_prior;
    }
    Ok(log_jacobian)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn place_gaussian_latents(
    posterior: &ReducedPosterior,
    q: &[f64],
    shift: f64,
    params: &mut ParamEnv,
) -> Result<f64, String> {
    let half_ln_two_pi = 0.5 * std::f64::consts::TAU.ln();
    let standardized = |i: usize| {
        let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        shift * sign + 0.35 * ((i % 5) as f64 - 2.0)
    };
    let plan = posterior.plan();
    let mut log_cond = 0.0;

    for (block, elim) in plan.eliminations.iter().enumerate() {
        let mut alpha = Vec::new();
        for (g, (mean, sd)) in posterior
            .conditional_moments(q, block)?
            .into_iter()
            .enumerate()
        {
            let r = standardized(g);
            alpha.push(mean + sd * r);
            log_cond += -half_ln_two_pi - sd.ln() - 0.5 * r * r;
        }
        params.reals.insert(elim.eliminated_name.clone(), alpha);
    }

    for (block, elim) in plan.multi_obs_eliminations.iter().enumerate() {
        let mut alpha = Vec::new();
        for (g, (mean, sd)) in posterior
            .conditional_multi_obs_moments(q, block)?
            .into_iter()
            .enumerate()
        {
            let r = standardized(g);
            alpha.push(mean + sd * r);
            log_cond += -half_ln_two_pi - sd.ln() - 0.5 * r * r;
        }
        params.reals.insert(elim.eliminated_name.clone(), alpha);
    }

    for (block, mv) in plan.mv_eliminations.iter().enumerate() {
        let mut beta = Vec::new();
        for (g, (mean, precision)) in posterior
            .conditional_mv_moments(q, block)?
            .into_iter()
            .enumerate()
        {
            let k = mean.len();
            let factor = cholesky_lower(k, &precision).ok_or_else(|| {
                format!(
                    "conditional precision of `{}[{g}]` is not positive definite",
                    mv.eliminated_name
                )
            })?;
            let delta: Vec<f64> = (0..k)
                .map(|j| standardized(g + j) / precision[j * k + j].sqrt())
                .collect();
            for col in 0..k {
                let projected: f64 = (col..k).map(|row| factor[row * k + col] * delta[row]).sum();
                log_cond +=
                    factor[col * k + col].ln() - half_ln_two_pi - 0.5 * projected * projected;
            }
            beta.extend(mean.iter().zip(&delta).map(|(m, d)| m + d));
        }
        params.reals.insert(mv.eliminated_name.clone(), beta);
    }

    for (block, nc_mv) in plan.nc_mv_eliminations.iter().enumerate() {
        let moments = posterior.conditional_nc_mv_moments(q, block)?;
        let n_terms = nc_mv.terms.len();
        let mut per_var: Vec<Vec<f64>> = (0..n_terms)
            .map(|_| Vec::with_capacity(moments.len()))
            .collect();
        for (g, (mean, precision)) in moments.into_iter().enumerate() {
            let k = mean.len();
            let factor = cholesky_lower(k, &precision).ok_or_else(|| {
                let names = nc_mv
                    .terms
                    .iter()
                    .map(|t| t.eliminated_name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("conditional precision of `[{names}][{g}]` is not positive definite")
            })?;
            let delta: Vec<f64> = (0..k)
                .map(|j| standardized(g + j) / precision[j * k + j].sqrt())
                .collect();
            for col in 0..k {
                let projected: f64 = (col..k).map(|row| factor[row * k + col] * delta[row]).sum();
                log_cond +=
                    factor[col * k + col].ln() - half_ln_two_pi - 0.5 * projected * projected;
            }
            for r in 0..k {
                per_var[r].push(mean[r] + delta[r]);
            }
        }
        for (term, values) in nc_mv.terms.iter().zip(per_var) {
            params.reals.insert(term.eliminated_name.clone(), values);
        }
    }

    for (block, nc_2d) in plan.nc_2d_eliminations.iter().enumerate() {
        let (m, group_count, groups) = posterior.conditional_nc_2d_factors(q, block)?;
        let mut z_flat = vec![0.0_f64; m * group_count];
        for (g, (mean, chol)) in groups.into_iter().enumerate() {
            let mut eps: Vec<f64> = (0..m).map(|j| standardized(g * m + j)).collect();
            for j in 0..m {
                log_cond += chol[j * m + j].ln() - half_ln_two_pi - 0.5 * eps[j] * eps[j];
            }
            for r in (0..m).rev() {
                let mut rhs = eps[r];
                for c in (r + 1)..m {
                    rhs -= chol[c * m + r] * eps[c];
                }
                eps[r] = rhs / chol[r * m + r];
            }
            for r in 0..m {
                z_flat[r * group_count + g] = mean[r] + eps[r];
            }
        }
        params.reals.insert(nc_2d.eliminated_name.clone(), z_flat);
    }

    for (block, gp) in plan.dense_gp_eliminations.iter().enumerate() {
        let (mean, factor_f, log_det_half) = posterior.conditional_dense_gp_factor(q, block)?;
        let n = mean.len();
        let z: Vec<f64> = (0..n).map(standardized).collect();
        let mut f_draw = Vec::with_capacity(n);
        let mut quad = 0.0_f64;
        for i in 0..n {
            let mut s = mean[i];
            let row = &factor_f[i * n..(i + 1) * n];
            for j in 0..n {
                s += row[j] * z[j];
            }
            f_draw.push(s);
            quad += z[i] * z[i];
        }
        log_cond += -(n as f64) * half_ln_two_pi - log_det_half - 0.5 * quad;
        params.reals.insert(gp.eliminated_name.clone(), f_draw);
    }

    for (block, kgp) in plan.kronecker_gp_eliminations.iter().enumerate() {
        if let Some(elim_name) = &kgp.eliminated_name {
            let (mean, cov) = posterior.conditional_kronecker_gp_moments(q, block)?;
            let n = mean.len();
            let chol = cholesky_lower(n, &cov).ok_or_else(|| {
                format!("conditional covariance of Kronecker GP `{elim_name}` is not PD")
            })?;
            let z: Vec<f64> = (0..n).map(standardized).collect();
            let mut f_draw = Vec::with_capacity(n);
            let mut log_det_half = 0.0_f64;
            let mut quad = 0.0_f64;
            for i in 0..n {
                let mut s = mean[i];
                for j in 0..=i {
                    s += chol[i * n + j] * z[j];
                }
                f_draw.push(s);
                log_det_half += chol[i * n + i].ln();
                quad += z[i] * z[i];
            }
            log_cond += -(n as f64) * half_ln_two_pi - log_det_half - 0.5 * quad;
            params.reals.insert(elim_name.clone(), f_draw);
        }
    }

    for (block, hc) in plan.helmert_collapses.iter().enumerate() {
        let (mean_m, sd_m, mu_eff, u_zs) = posterior.conditional_helmert_moments(q, block)?;
        if u_zs.is_empty() {
            params.reals.insert(hc.intercept_name.clone(), vec![mu_eff]);
            params.reals.insert(hc.group_name.clone(), Vec::new());
            continue;
        }
        let r = standardized(block);
        let m = mean_m + sd_m * r;
        log_cond += -half_ln_two_pi - sd_m.ln() - 0.5 * r * r;
        params
            .reals
            .insert(hc.intercept_name.clone(), vec![mu_eff - m]);
        let u_vals: Vec<f64> = u_zs.into_iter().map(|v| m + v).collect();
        params.reals.insert(hc.group_name.clone(), u_vals);
    }

    for (block, hz) in plan.helmert_zero_means.iter().enumerate() {
        let (sd_m, u_zs) = posterior.conditional_helmert_zero_mean_moments(q, block)?;
        if u_zs.is_empty() {
            params.reals.insert(hz.group_name.clone(), Vec::new());
            continue;
        }
        let r = standardized(plan.helmert_collapses.len() + block);
        let m = sd_m * r;
        log_cond += -half_ln_two_pi - sd_m.ln() - 0.5 * r * r;
        let u_vals: Vec<f64> = u_zs.into_iter().map(|v| m + v).collect();
        params.reals.insert(hz.group_name.clone(), u_vals);
    }

    for (block, _db) in plan.dynamic_block_eliminations.iter().enumerate() {
        let dim = posterior.dynamic_block_dim(block)?;
        let z: Vec<f64> = (0..dim).map(standardized).collect();
        let (var_draws, block_log_cond) =
            posterior.conditional_dynamic_block_draw_log_density(q, block, &z)?;
        log_cond += block_log_cond;
        for (name, values) in var_draws {
            params.reals.insert(name, values);
        }
    }

    for (block, _conj) in plan.conjugate_eliminations.iter().enumerate() {
        let seed = 0x9E37_79B9_7F4A_7C15_u64 ^ ((block as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let (name, values, block_log_cond) =
            posterior.conditional_conjugate_draw_log_density(q, block, seed)?;
        log_cond += block_log_cond;
        params.reals.insert(name, values);
    }
    Ok(log_cond)
}

struct HmmPathPosterior {
    name: String,
    n_states: usize,
    initial: Vec<f64>,
    transitions: Vec<Vec<f64>>,
    log_norm: f64,
}

impl HmmPathPosterior {
    fn build(
        plan: &CompiledPlan,
        hmm: &HmmMarginalElimination,
        data: &DataEnv,
        params: &ParamEnv,
    ) -> Result<Self, String> {
        let model = &plan.model;
        let n_steps = resolve_dim_len(model, hmm.time_dim, &data.dim_sizes);
        let n_states = resolve_dim_len(model, hmm.state_dim, &data.dim_sizes);
        let mut chain = Model {
            factors: model
                .factors
                .iter()
                .filter(|f| factor_mentions(model, &f.kind, hmm.discrete_var))
                .cloned()
                .collect(),
            ..model.clone()
        };
        let mut window_params = bind_missing_reals(model, data, params);
        let mut potential = |window: &DataEnv, path: Vec<usize>| {
            if let Some(dim) = chain.dims.iter_mut().find(|d| d.id == hmm.time_dim) {
                dim.size = Size::Static(path.len());
            }
            window_params
                .discrete
                .insert(hmm.discrete_name.clone(), path);
            finite(
                RefInterpreter::new(&chain).eval_log_density(window, &window_params),
                "Reference Interpreter (HMM window)",
            )
        };

        let mut single = Vec::with_capacity(n_steps);
        for t in 0..n_steps {
            let window = slice_data(model, data, hmm.time_dim, t, 1);
            single.push(
                (0..n_states)
                    .map(|i| potential(&window, vec![i]))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        let mut transitions = Vec::with_capacity(n_steps.saturating_sub(1));
        for t in 1..n_steps {
            let window = slice_data(model, data, hmm.time_dim, t - 1, 2);
            let mut step = Vec::with_capacity(n_states * n_states);
            for (i, prev) in single[t - 1].iter().enumerate() {
                for j in 0..n_states {
                    step.push(potential(&window, vec![i, j])? - prev);
                }
            }
            transitions.push(step);
        }

        let initial = single
            .into_iter()
            .next()
            .ok_or_else(|| format!("`{}` has an empty time dimension", hmm.discrete_name))?;
        let mut forward = initial.clone();
        for step in &transitions {
            forward = (0..n_states)
                .map(|j| {
                    let terms: Vec<f64> = (0..n_states)
                        .map(|i| forward[i] + step[i * n_states + j])
                        .collect();
                    log_sum_exp(&terms)
                })
                .collect();
        }
        Ok(Self {
            name: hmm.discrete_name.clone(),
            n_states,
            initial,
            transitions,
            log_norm: log_sum_exp(&forward),
        })
    }

    fn log_prob(&self, z: &[usize]) -> f64 {
        let steps: f64 = z
            .windows(2)
            .zip(&self.transitions)
            .map(|(w, step)| step[w[0] * self.n_states + w[1]])
            .sum();
        self.initial[z[0]] + steps - self.log_norm
    }

    fn probe_path(&self, idx: usize) -> Vec<usize> {
        let k = self.n_states;
        (0..=self.transitions.len())
            .map(|t| match idx {
                0 => t % k,
                1 => (t / 2 + 1) % k,
                _ => (t * t / 3 + t / 5) % k,
            })
            .collect()
    }
}

fn slice_data(model: &Model, data: &DataEnv, dim: DimId, start: usize, len: usize) -> DataEnv {
    fn slice<T: Copy>(values: &[T], shape: &[usize], axis: usize, rows: (usize, usize)) -> Vec<T> {
        let inner: usize = shape[axis + 1..].iter().product();
        let block = inner * shape[axis];
        values
            .chunks_exact(block.max(1))
            .flat_map(|outer| &outer[rows.0 * inner..(rows.0 + rows.1) * inner])
            .copied()
            .collect()
    }

    let mut out = data.clone();
    for var in &model.vars {
        let Some(axis) = var.ty.dims.iter().position(|&d| d == dim) else {
            continue;
        };
        let shape: Vec<usize> = var
            .ty
            .dims
            .iter()
            .map(|&d| resolve_dim_len(model, d, &data.dim_sizes))
            .collect();
        if let Some(values) = out.reals.get_mut(&var.name) {
            *values = slice(values, &shape, axis, (start, len));
        }
        if let Some(values) = out.ints.get_mut(&var.name) {
            *values = slice(values, &shape, axis, (start, len));
        }
    }
    out
}

fn factor_mentions(model: &Model, kind: &FactorKind, var: VarId) -> bool {
    let roots = match kind {
        FactorKind::Dist { value, args, .. } => {
            let mut roots = args.clone();
            roots.push(*value);
            roots
        }
        FactorKind::Potential { expr, .. } => vec![*expr],
        FactorKind::LogQuad { .. } | FactorKind::Table { .. } => return false,
    };
    any_reachable(
        model,
        &roots,
        |kind| matches!(kind, ExprKind::Atom { atom: Atom::Ref(v), .. } if *v == var),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_passes::{CompileOptions, compile_plan};
    use numenomics_syntax::{ModuleRegistry, compile_source};

    fn compile_and_audit(src: &str, bound: &BoundData) -> AuditReport {
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile_source");
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
        audit_plan(&plan, bound).expect("audit_plan")
    }

    #[test]
    fn audit_surviving_vector_param_passes() {
        let src = r"
model vec_audit[K](y: real[K]) {
    a: real[K] ~ normal(0, 2)
    plate k in K {
        observe y[k] ~ normal(a[k], 1.0)
    }
}
";
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("K".to_owned(), 3);
        bound.reals.insert("y".to_owned(), vec![0.1, 0.2, 0.3]);

        let report = compile_and_audit(src, &bound);
        assert!(report.passed, "max_diff = {}", report.max_diff);
        assert!(
            report.max_diff < AUDIT_TOL,
            "max_diff = {}",
            report.max_diff
        );
        assert!(report.receipt.all_certificates_verified);
    }

    #[test]
    fn audit_pass5_non_centering_counts_and_verifies_certificate() {
        let src = r"
model glmm_nc[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(1)
    plate j in G {
        u[j] ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(u[g[i]])
    }
}
";
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("G".to_owned(), 3);
        bound.dim_sizes.insert("N".to_owned(), 6);
        bound.ints.insert("g".to_owned(), vec![0, 0, 1, 1, 2, 2]);
        bound.ints.insert("y".to_owned(), vec![1, 0, 1, 1, 0, 0]);

        let report = compile_and_audit(src, &bound);
        assert!(report.passed, "max_diff = {}", report.max_diff);
        assert!(
            report.max_diff < AUDIT_TOL,
            "max_diff = {}",
            report.max_diff
        );
        assert_eq!(report.certificates_verified, 1);
        assert_eq!(report.certificates.len(), 1);
        assert_eq!(report.certificates[0].pass, 5);
        assert_eq!(report.certificates[0].rule_id, "non_center_chart");
        assert!(report.certificates[0].verified);
    }

    #[test]
    fn audit_simplex_and_chol_corr_supports_pass() {
        let src = r"
model structured[K](y: real[K]) {
    theta: simplex[K] ~ dirichlet(ones(K))
    L: chol_corr[K] ~ lkj_corr_chol(2.0)
    plate k in K {
        observe y[k] ~ normal(theta[k], 1.0)
    }
}
";
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("K".to_owned(), 3);
        bound.reals.insert("y".to_owned(), vec![0.2, 0.4, 0.3]);

        let report = compile_and_audit(src, &bound);
        assert!(report.passed, "max_diff = {}", report.max_diff);
        assert!(
            report.max_diff < AUDIT_TOL,
            "max_diff = {}",
            report.max_diff
        );
    }

    #[test]
    fn audit_pass1_fp_stabilize_counts_and_verifies_certificate() {
        let src = r"
model fp_stab[N](y: real[N]) {
    x ~ normal(0, 2)
    mu = log(1.0 + exp(x))
    plate i in N {
        observe y[i] ~ normal(mu, 1.0)
    }
}
";
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("N".to_owned(), 3);
        bound.reals.insert("y".to_owned(), vec![0.5, 1.0, 1.5]);

        let report = compile_and_audit(src, &bound);
        assert!(report.passed, "max_diff = {}", report.max_diff);
        assert!(
            report.max_diff < AUDIT_TOL,
            "max_diff = {}",
            report.max_diff
        );
        assert!(
            report
                .certificates
                .iter()
                .any(|c| c.pass == 1 && c.rule_id == "fp_stabilize" && c.verified),
            "expected Pass 1 fp_stabilize certificate, got {:?}",
            report.certificates
        );
        assert_eq!(report.certificates_verified, report.certificates.len());
    }

    #[test]
    fn audit_large_n_linear_regression_passes_with_relative_tolerance() {
        let src = r"
model linreg[N](x: real[N], y: real[N]) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ normal(alpha + beta * x[i], sigma)
    }
}
";
        let n = 5000usize;
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) - 2500.0) / 1000.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| 1.2 + 0.7 * xi + if i % 2 == 0 { 0.3 } else { -0.3 })
            .collect();
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("N".to_owned(), n);
        bound.reals.insert("x".to_owned(), x);
        bound.reals.insert("y".to_owned(), y);

        let report = compile_and_audit(src, &bound);
        assert!(
            report.passed,
            "max_diff = {}, tol = {}",
            report.max_diff, report.tolerance
        );
        assert!(report.max_diff < report.tolerance);
        assert!(report.tolerance > AUDIT_TOL);
        assert!(report.receipt.all_certificates_verified);
        assert!(
            report
                .receipt
                .unverified
                .iter()
                .any(|u| u.rule == "bijectors.apply" && u.reason.contains("passed:"))
        );
    }

    #[test]
    fn audit_failure_marks_receipt_unverified_and_records_discrepancy() {
        let src = r"
model pos_model(y: real) {
    sigma: positive ~ half_normal(2)
    observe y ~ normal(0.0, sigma)
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile_source");
        let mut plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
        // Drop the observation factor from the reference model while leaving the compiled density
        // unchanged so certificates still replay cleanly and the differential audit fails loudly.
        plan.model.factors.pop();

        let mut bound = BoundData::new();
        bound.reals.insert("y".to_owned(), vec![1.5]);

        let report = audit_plan(&plan, &bound).expect("audit_plan should return failing report");
        assert!(!report.passed);
        assert!(!report.ok);
        assert!(report.max_diff >= report.tolerance);
        assert!(!report.receipt.all_certificates_verified);
        assert!(report.receipt.verify_digest());
        assert!(
            report
                .receipt
                .unverified
                .iter()
                .any(|u| u.rule == "audit.differential" && u.reason.contains("FAILED")),
            "expected explicit differential failure entry, got {:?}",
            report.receipt.unverified
        );
        assert!(
            report
                .receipt
                .unverified
                .iter()
                .all(|u| !u.reason.contains("verified differentially")),
            "failing audit must never claim differential verification succeeded: {:?}",
            report.receipt.unverified
        );
    }

    #[test]
    fn audit_pass3_hmm_and_ordered_simplex_passes() {
        let src = r"
model hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("Time".to_owned(), 5);
        bound.dim_sizes.insert("State".to_owned(), 2);
        bound
            .reals
            .insert("y".to_owned(), vec![-1.0, -0.8, 0.9, 1.1, 0.7]);

        let report = compile_and_audit(src, &bound);
        assert!(
            report.passed,
            "max_diff = {}, tol = {}",
            report.max_diff, report.tolerance
        );
        assert!(report.max_diff < report.tolerance);
        assert!(
            report
                .certificates
                .iter()
                .any(|c| c.pass == 3 && c.verified),
            "expected Pass 3 HMM certificate, got {:?}",
            report.certificates
        );
    }

    #[test]
    fn audit_pass4_scalar_and_mv_block_diag_passes() {
        let scalar_src = r"
model schools[G, N](g: index[G][N], y: real[N]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    sigma: positive ~ half_normal(2)
    plate j in G { a[j] ~ normal(mu, tau) }
    plate i in N { observe y[i] ~ normal(a[g[i]], sigma) }
}
";
        let mut scalar_bound = BoundData::new();
        scalar_bound.dim_sizes.insert("G".to_owned(), 3);
        scalar_bound.dim_sizes.insert("N".to_owned(), 6);
        scalar_bound
            .ints
            .insert("g".to_owned(), vec![0, 0, 1, 1, 2, 2]);
        scalar_bound
            .reals
            .insert("y".to_owned(), vec![1.0, 1.2, 2.0, 2.2, 0.4, 0.6]);

        let scalar_report = compile_and_audit(scalar_src, &scalar_bound);
        assert!(
            scalar_report.passed,
            "max_diff = {}",
            scalar_report.max_diff
        );
        assert!(
            scalar_report
                .certificates
                .iter()
                .any(|c| c.pass == 4 && c.rule_id == numenomics_cert::RULE_LOGQUAD_BLOCK_DIAG),
            "expected Pass 4 1D certificate, got {:?}",
            scalar_report.certificates
        );

        let mv_src = r"
model slopes[G, K, N](x: real[N, K], g: index[G][N], y: real[N]) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate h in G {
        beta[h]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in N {
        observe y[i] ~ normal(dot(x[i], beta[g[i]]), sigma)
    }
}
";
        let mut mv_bound = BoundData::new();
        mv_bound.dim_sizes.insert("G".to_owned(), 2);
        mv_bound.dim_sizes.insert("K".to_owned(), 2);
        mv_bound.dim_sizes.insert("N".to_owned(), 4);
        mv_bound.reals.insert(
            "x".to_owned(),
            vec![1.0, -0.5, 1.0, 0.5, 1.0, -0.2, 1.0, 0.8],
        );
        mv_bound.ints.insert("g".to_owned(), vec![0, 0, 1, 1]);
        mv_bound
            .reals
            .insert("y".to_owned(), vec![0.5, 1.1, -0.3, 0.9]);

        let mv_report = compile_and_audit(mv_src, &mv_bound);
        assert!(mv_report.passed, "max_diff = {}", mv_report.max_diff);
        assert!(
            mv_report.grad_passed && mv_report.grad_coords_checked > 0,
            "expected FD gradient check to pass: grad_max_diff={}, checked={}",
            mv_report.grad_max_diff,
            mv_report.grad_coords_checked
        );
        assert!(
            mv_report
                .receipt
                .unverified
                .iter()
                .any(|u| u.rule == "bijectors.apply" && u.reason.contains("value+grad")),
            "expected value+grad status in receipt: {:?}",
            mv_report.receipt.unverified
        );
        assert!(
            mv_report
                .certificates
                .iter()
                .any(|c| c.pass == 4 && c.rule_id == numenomics_cert::RULE_LOGQUAD_BLOCK_DIAG_MV),
            "expected Pass 4 MV certificate, got {:?}",
            mv_report.certificates
        );
    }

    #[test]
    fn with_charts_and_interior_point_work_for_vector_models() {
        let src = r"
model simplex_m[K](y: int[K]) {
    p: simplex[K] ~ dirichlet(ones(K))
    plate i in K {
        observe y[i] ~ bernoulli(p[i])
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let plan0 = compile_plan(
            &model,
            CompileOptions {
                optimize: 0,
                certified: false,
                ..CompileOptions::default()
            },
        )
        .expect("plan");
        let charted = with_charts(&plan0);
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("K".to_owned(), 3);
        bound.ints.insert("y".to_owned(), vec![1, 0, 1]);
        assert_eq!(
            try_count_reduced_coords(&charted, &bound.dim_sizes),
            Some(2)
        );
        let posterior = ReducedPosterior::bind(charted, &bound).expect("bind charted");
        let q = interior_point(&posterior, &bound).expect("interior_point");
        assert_eq!(q.len(), 2);
        let mut grad = vec![0.0; q.len()];
        assert!(matches!(
            posterior.evaluator().value_grad(&q, &mut grad),
            Outcome::Finite(_)
        ));
    }

    #[test]
    fn audit_negative_support_bounds_interval_lower_upper_issue_244() {
        let src = r"
model ar1_bounds[seq T](y: real[T]) {
    phi: interval(-1, 1) ~ normal(0, 0.5)
    lo_param: lower(-1) ~ normal(0, 2)
    hi_param: upper(-1) ~ normal(-2, 2)
    sigma: positive ~ half_normal(1)
    plate t in T {
        observe y[t] ~ normal(phi * lo_param + 0.1 * hi_param, sigma)
    }
}
";
        let mut bound = BoundData::new();
        bound.dim_sizes.insert("T".to_owned(), 4);
        bound
            .reals
            .insert("y".to_owned(), vec![0.2, -0.1, 0.4, 0.3]);

        let report = compile_and_audit(src, &bound);
        assert!(
            report.passed && report.grad_passed,
            "negative bounds audit failed: max_diff={}, grad_max_diff={}",
            report.max_diff,
            report.grad_max_diff
        );
        assert!(report.grad_coords_checked >= 4);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit_pass4_skips_latent_used_inside_user_ode_rhs_and_samples_cleanly() {
        // Regression (#301 review): `alpha[j] ~ normal(mu, tau)` is directly observed by
        // `y_direct` AND also referenced ONLY inside the `ode_rk45.user:*` RHS closure.
        // Pass 4 must NOT eliminate `alpha`, `effects::any_reachable` must see `alpha`
        // through `UserOdeDef::rhs`, and both `audit_plan` and `sample_posterior` must succeed.
        let src = r"
model pass4_user_ode_shared_latent[G, N, seq Time, seq State = 1](
    g: index[G][N],
    y_direct: real[N],
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_ode: real[Time]
) {
    mu ~ normal(0.0, 1.0)
    tau: positive ~ half_normal(1.0)
    sigma_d: positive ~ half_normal(1.0)
    sigma_ode: positive ~ half_normal(1.0)
    plate j in G {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in N {
        observe y_direct[i] ~ normal(alpha[g[i]], sigma_d)
    }
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(state, -exp(sum(alpha)) * state[0])
    }
    plate k in Time {
        observe y_ode[k] ~ normal(sol[k, 0], sigma_ode)
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let alpha_id = model
            .vars
            .iter()
            .find(|v| v.name == "alpha")
            .expect("alpha var")
            .id;
        // `effects::any_reachable` must see `alpha` through `UserOdeDef::rhs` from `y_ode` factor.
        let ode_obs_factor = model
            .factors
            .iter()
            .find(|f| match &f.kind {
                FactorKind::Dist { value, .. } => {
                    crate::effects::root_var_id(&model, *value)
                        == model.vars.iter().find(|v| v.name == "y_ode").map(|v| v.id)
                }
                _ => false,
            })
            .expect("y_ode observation factor");
        let ode_roots = match &ode_obs_factor.kind {
            FactorKind::Dist { args, .. } => args.clone(),
            _ => unreachable!(),
        };
        assert!(
            any_reachable(&model, &ode_roots, |k| {
                matches!(k, ExprKind::Atom { atom: Atom::Ref(v), .. } if *v == alpha_id)
            }),
            "any_reachable must traverse UserOdeDef::rhs and find `alpha`"
        );

        let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
        assert!(
            plan.eliminations.is_empty() && plan.multi_obs_eliminations.is_empty(),
            "Pass 4 must not eliminate `alpha` referenced in UserOdeDef::rhs: elims={:?}, multi={:?}",
            plan.eliminations,
            plan.multi_obs_eliminations
        );
        assert!(
            plan.post_constrained
                .state_vars
                .iter()
                .chain(&plan.post_constrained.deterministic_vars)
                .any(|v| v.id == alpha_id),
            "`alpha` must survive in post_constrained (state or Pass-5 non-centered deterministic)"
        );

        let bound = BoundData::new()
            .with_dim("G", 2)
            .with_dim("N", 4)
            .with_dim("Time", 3)
            .with_ints("g", vec![0, 0, 1, 1])
            .with_reals("y_direct", vec![-0.4, -0.6, 0.2, 0.1])
            .with_reals("y_init", vec![2.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![0.5, 1.0, 2.0])
            .with_reals("y_ode", vec![1.5, 1.1, 0.6]);

        let report = audit_plan(&plan, &bound).expect("audit_plan");
        assert!(
            report.passed && report.grad_passed,
            "audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            report.max_diff,
            report.tolerance,
            report.grad_max_diff,
            report.grad_tolerance
        );

        let posterior = ReducedPosterior::bind(plan, &bound).expect("bind");
        let sample_out = crate::sample_posterior(
            &posterior,
            &crate::SampleConfig {
                n_chains: 1,
                n_warmup: 20,
                n_draws: 20,
                seed: 7,
            },
            &model.name,
        )
        .expect("sample_posterior");
        assert_eq!(sample_out.reconstructed_draws.len(), 20);
        assert!(
            sample_out
                .reconstructed_draws
                .iter()
                .all(|d| d.values["alpha"].iter().all(|v| v.is_finite())),
            "expected finite reconstructed `alpha` draws"
        );
    }

    #[test]
    fn audit_user_ode_exponential_growth_passes_with_ode_aware_tolerance() {
        // Regression (#301 review): a 1-parameter exponential growth ODE at default `rtol = 1e-10`
        // can exhibit ~1e-8 discrepancy between independent `RefInterpreter` (`solve_dopri5`) and
        // `CompiledDensity` (`Rk45`), which must pass `audit_plan` under ODE-aware tolerances
        // while non-ODE models retain strict `AUDIT_TOL` / `AUDIT_REL_TOL`.
        let src = r"
model exp_growth[seq Time, seq State = 1](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time]
) {
    r ~ normal(1.0, 0.5)
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(state, r * state[0])
    }
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0], 0.5)
    }
}
";
        let bound = BoundData::new()
            .with_dim("Time", 4)
            .with_reals("y_init", vec![1.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
            .with_reals("y_obs", vec![2.7, 7.4, 20.1, 54.6]);

        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        assert_eq!(factor_ode_rtol(&model, &bound), Some(DEFAULT_ODE_RTOL));
        let report = compile_and_audit(src, &bound);
        assert!(
            report.passed && report.grad_passed,
            "exp_growth ODE audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            report.max_diff,
            report.tolerance,
            report.grad_max_diff,
            report.grad_tolerance
        );

        // Non-ODE models must keep `factor_ode_rtol == None` and strict AUDIT_TOL/AUDIT_REL_TOL.
        let non_ode_src = r"
model plain_normal(y: real) {
    mu ~ normal(0.0, 1.0)
    observe y ~ normal(mu, 1.0)
}
";
        let plain_model =
            compile_source(non_ode_src, &ModuleRegistry::new(), None).expect("compile plain");
        let plain_bound = BoundData::new().with_reals("y", vec![0.5]);
        assert_eq!(factor_ode_rtol(&plain_model, &plain_bound), None);
        assert!(
            (point_tolerance(100.0, 100.0, None) - (AUDIT_TOL + 100.0 * AUDIT_REL_TOL)).abs()
                < 1e-20
        );
    }

    #[test]
    fn audit_ode_tolerance_is_strictly_capped_and_lotka_volterra_stays_tight() {
        // 1. Loose user `rtol` can never inflate `point_tolerance` or `grad_tolerance` beyond the
        //    strict ceiling (`MAX_ODE_AUDIT_ABS_TOL` / `MAX_ODE_AUDIT_REL_TOL`).
        let loose_tol = point_tolerance(-13.7, -13.7, Some(0.05));
        assert!(
            loose_tol <= MAX_ODE_AUDIT_ABS_TOL + MAX_ODE_AUDIT_REL_TOL * 13.7 + 1e-18,
            "loose rtol inflated point_tolerance to {loose_tol}"
        );
        assert!(
            loose_tol < 1e-4,
            "expected capped tol < 1e-4, got {loose_tol}"
        );
        let huge_tol = point_tolerance(-13.7, -13.7, Some(10.0));
        assert!(
            (huge_tol - loose_tol).abs() < 1e-18,
            "tolerance must saturate cleanly at the cap"
        );
        let loose_grad_tol = grad_tolerance(1.0, 1.0, -13.7, Some(0.05));
        assert!(
            loose_grad_tol < 1e-3,
            "loose rtol inflated grad_tolerance to {loose_grad_tol}"
        );

        // 2. Lockstep `ode_rk45_lotka_volterra` with loose `rtol = 0.05` keeps `factor_ode_rtol == None`
        //    and strict `AUDIT_TOL + AUDIT_REL_TOL * |log p|` tolerance (never inflated to ~183!).
        let lv_loose_src = r"
model lv_loose[seq N, seq S = 2, seq P = 4](
    ts: real[N],
    y_init: positive[S],
    y: positive[N, S]
) {
    theta: positive[P] ~ log_normal(-1.0, 1.0)
    z_init: positive[S] ~ log_normal(2.0, 1.0)
    sigma: positive ~ exponential(1.0)
    z = ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 0.05, 1e-3, 500)
    plate n in N {
        plate k in S {
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma)
        }
    }
}
";
        let lv_bound = BoundData::new()
            .with_dim("N", 2)
            .with_reals("ts", vec![1.0, 2.0])
            .with_reals("y_init", vec![30.0, 4.0])
            .with_reals("y", vec![47.2, 6.1, 70.2, 9.8]);
        let lv_model =
            compile_source(lv_loose_src, &ModuleRegistry::new(), None).expect("compile lv_loose");
        assert_eq!(factor_ode_rtol(&lv_model, &lv_bound), None);
        let lv_report = compile_and_audit(lv_loose_src, &lv_bound);
        assert!(
            lv_report.tolerance < 1e-6,
            "expected strict audit tolerance for lockstep LV, got {}",
            lv_report.tolerance
        );
        assert!(
            lv_report.passed,
            "lockstep LV audit failed: max_diff={}, tol={}",
            lv_report.max_diff, lv_report.tolerance
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit_builtin_ode_rk45_sir_and_one_comp_mm_density_and_grad_parity() {
        // 1. Golden corpus `sir_model` (0-parameter) + parameterized `ode_rk45_sir` (4-arg & 7-arg)
        let sir_golden_src = r"
model sir_model[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    cases: int[Time]
) {
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time {
        observe cases[t] ~ poisson(sol[t, 1])
    }
}
";
        let sir_golden_bound = BoundData::new()
            .with_dim("Time", 4)
            .with_reals("y_init", vec![762.0, 1.0, 0.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
            .with_reals("theta", vec![2.0, 0.5, 763.0])
            .with_ints("cases", vec![3, 8, 15, 30]);
        let sir_golden_report = compile_and_audit(sir_golden_src, &sir_golden_bound);
        assert!(
            sir_golden_report.passed && sir_golden_report.grad_passed,
            "golden sir_model audit failed: max_diff={}, tol={}",
            sir_golden_report.max_diff,
            sir_golden_report.tolerance
        );

        let sir_param_src = r"
model sir_param[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    cases: int[Time]
) {
    theta: positive[Param] ~ log_normal(0.5, 0.5)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time {
        observe cases[t] ~ poisson(sol[t, 1])
    }
}
";
        let sir_param_bound = BoundData::new()
            .with_dim("Time", 4)
            .with_reals("y_init", vec![762.0, 1.0, 0.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![0.5, 1.0, 2.0, 3.0])
            .with_ints("cases", vec![3, 8, 15, 30]);
        let sir_param_report = compile_and_audit(sir_param_src, &sir_param_bound);
        assert!(
            sir_param_report.passed && sir_param_report.grad_passed,
            "parameterized SIR audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            sir_param_report.max_diff,
            sir_param_report.tolerance,
            sir_param_report.grad_max_diff,
            sir_param_report.grad_tolerance
        );
        assert_eq!(sir_param_report.grad_coords_checked, 3);

        // 7-arg SIR explicit rtol must be read by `factor_ode_rtol`.
        let sir_7arg_src = r"
model sir_7arg[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    cases: int[Time]
) {
    theta: positive[Param] ~ log_normal(0.5, 0.5)
    sol = ode_rk45_sir(y_init, t0, ts, theta, 1e-11, 1e-13, 200000)
    plate t in Time {
        observe cases[t] ~ poisson(sol[t, 1])
    }
}
";
        let sir_7arg_model =
            compile_source(sir_7arg_src, &ModuleRegistry::new(), None).expect("compile sir_7arg");
        assert_eq!(
            factor_ode_rtol(&sir_7arg_model, &sir_param_bound),
            Some(1e-11)
        );
        let sir_7arg_report = compile_and_audit(sir_7arg_src, &sir_param_bound);
        assert!(
            sir_7arg_report.passed && sir_7arg_report.grad_passed,
            "7-arg SIR audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            sir_7arg_report.max_diff,
            sir_7arg_report.tolerance,
            sir_7arg_report.grad_max_diff,
            sir_7arg_report.grad_tolerance
        );

        // 2. Golden corpus `pk_one_comp_mm` + parameterized 2-state & 1-state `ode_rk45_one_comp_mm`
        let mm_golden_src = r"
model pk_one_comp_mm[seq Time, seq State = 2, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    obs: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time {
        observe obs[t] ~ log_normal(log(sol[t, 1]), sigma)
    }
}
";
        let mm_golden_bound = BoundData::new()
            .with_dim("Time", 3)
            .with_reals("y_init", vec![30.0, 0.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![0.5, 1.0, 2.0])
            .with_reals("theta", vec![1.2, 5.0, 2.5])
            .with_reals("obs", vec![10.0, 15.0, 18.0]);
        let mm_golden_report = compile_and_audit(mm_golden_src, &mm_golden_bound);
        assert!(
            mm_golden_report.passed && mm_golden_report.grad_passed,
            "golden pk_one_comp_mm audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            mm_golden_report.max_diff,
            mm_golden_report.tolerance,
            mm_golden_report.grad_max_diff,
            mm_golden_report.grad_tolerance
        );

        let mm_2d_param_src = r"
model mm_2d_param[seq Time, seq State = 2, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    obs: real[Time]
) {
    theta: positive[Param] ~ log_normal(0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta, 1e-11, 1e-13, 200000)
    plate t in Time {
        observe obs[t] ~ log_normal(log(sol[t, 1]), sigma)
    }
}
";
        let mm_2d_bound = BoundData::new()
            .with_dim("Time", 3)
            .with_reals("y_init", vec![30.0, 0.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![0.5, 1.0, 2.0])
            .with_reals("obs", vec![10.0, 15.0, 18.0]);
        let mm_2d_model =
            compile_source(mm_2d_param_src, &ModuleRegistry::new(), None).expect("compile mm_2d");
        assert_eq!(factor_ode_rtol(&mm_2d_model, &mm_2d_bound), Some(1e-11));
        let mm_2d_report = compile_and_audit(mm_2d_param_src, &mm_2d_bound);
        assert!(
            mm_2d_report.passed && mm_2d_report.grad_passed,
            "2-state MM audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            mm_2d_report.max_diff,
            mm_2d_report.tolerance,
            mm_2d_report.grad_max_diff,
            mm_2d_report.grad_tolerance
        );
        assert_eq!(mm_2d_report.grad_coords_checked, 4);

        let mm_1d_param_src = r"
model mm_1d_param[seq Time, seq State = 1, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    obs: real[Time]
) {
    theta: positive[Param] ~ log_normal(0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time {
        observe obs[t] ~ log_normal(log(sol[t, 0]), sigma)
    }
}
";
        let mm_1d_bound = BoundData::new()
            .with_dim("Time", 3)
            .with_reals("y_init", vec![0.5])
            .with_reals("t0", vec![0.25])
            .with_reals("ts", vec![0.75, 1.25, 2.25])
            .with_reals("obs", vec![1.0, 1.5, 1.8]);
        let mm_1d_report = compile_and_audit(mm_1d_param_src, &mm_1d_bound);
        assert!(
            mm_1d_report.passed && mm_1d_report.grad_passed,
            "1-state MM audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            mm_1d_report.max_diff,
            mm_1d_report.tolerance,
            mm_1d_report.grad_max_diff,
            mm_1d_report.grad_tolerance
        );
        assert_eq!(mm_1d_report.grad_coords_checked, 5);
    }

    #[test]
    fn audit_ode_bdf_and_algebra_solver_density_and_grad_parity() {
        // 1. Stiff user `ode_bdf` (stiff 2-pool + nonlinear Michaelis–Menten).
        let bdf_src = r"
model audit_stiff_bdf[seq Time, seq State = 2](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    obs: real[Time]
) {
    k1: positive ~ log_normal(4.0, 0.5)
    k2: positive ~ log_normal(-2.0, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf(y_init, t0, ts) with |t, y| {
        vec_like(y, -k1 * y[0], k1 * y[0] - k2 * y[1])
    }
    plate i in Time {
        observe obs[i] ~ normal(sol[i, 0] + sol[i, 1], sigma)
    }
}
";
        let bdf_bound = BoundData::new()
            .with_dim("Time", 3)
            .with_reals("y_init", vec![1.0, 0.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![0.1, 1.0, 5.0])
            .with_reals("obs", vec![0.95, 0.85, 0.55]);
        let bdf_report = compile_and_audit(bdf_src, &bdf_bound);
        assert!(
            bdf_report.passed && bdf_report.grad_passed,
            "stiff ode_bdf audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            bdf_report.max_diff,
            bdf_report.tolerance,
            bdf_report.grad_max_diff,
            bdf_report.grad_tolerance
        );

        // 2. Nonlinear multi-parameter `algebra_solver` with exact IFT VJP.
        let alg_src = r"
model audit_alg[seq K = 2](y_guess: real[K], y_obs: real[K]) {
    a: positive ~ log_normal(1.5, 0.5)
    b: positive ~ log_normal(-0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    root = algebra_solver(y_guess) with |y| {
        vec_like(y, y[0] * y[0] + y[1] - a, exp(b * y[0]) - y[1] - 1.0)
    }
    plate k in K {
        observe y_obs[k] ~ normal(root[k], sigma)
    }
}
";
        let alg_bound = BoundData::new()
            .with_reals("y_guess", vec![1.5, 2.0])
            .with_reals("y_obs", vec![2.0, 1.1]);
        let alg_report = compile_and_audit(alg_src, &alg_bound);
        assert!(
            alg_report.passed && alg_report.grad_passed,
            "algebra_solver audit failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
            alg_report.max_diff,
            alg_report.tolerance,
            alg_report.grad_max_diff,
            alg_report.grad_tolerance
        );
    }

    #[test]
    fn outside_support_diagnostic_ignores_unindexed_gather_elements() {
        let src = r"
model partial_idx[G, N](g: index[G][N], s: real[G], r: real[N], y: real[N]) {
    mu ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ normal(mu, s[g[i]])
        observe y[i] ~ normal(mu, r[i])
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let bound = BoundData::new()
            .with_dim("G", 2)
            .with_dim("N", 1)
            .with_indices("g", &[0])
            .with_reals("s", vec![1.0, -2.0])
            .with_reals("r", vec![-3.0])
            .with_reals("y", vec![0.0]);
        let plan = numenomics_passes::compile_plan_for_data(
            &model,
            CompileOptions::default(),
            Some(&bound),
        )
        .expect("plan");
        let err = audit_plan(&plan, &bound).expect_err("r = [-3.0] must fail OutsideSupport");
        assert!(
            err.contains("data `r`") && err.contains("-3"),
            "expected `r` (-3) to be blamed, got: {err}"
        );
        assert!(
            !err.contains("data `s`"),
            "unused s[1] = -2 must NOT be blamed, got: {err}"
        );
    }

    #[test]
    fn audit_plan_passes_when_helmert_collapse_cooccurs_with_partial_or_non_center() {
        let src = r"
model hc_pc_2level[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 5)
    sigma_u: positive ~ half_normal(2)
    sigma_v: positive ~ half_normal(2)
    plate k in G {
        u[k] ~ normal(0, sigma_u)
        v[k] ~ normal(mu + u[k], sigma_v)
    }
    plate i in N {
        observe y[i] ~ poisson_log(v[g[i]])
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), Some("hc_pc_2level"))
            .expect("compile hc_pc_2level");
        let bound = BoundData::new()
            .with_dim("G", 4)
            .with_dim("N", 8)
            .with_indices("g", &[0, 0, 1, 1, 2, 2, 3, 3])
            .with_ints("y", vec![1, 2, 0, 1, 3, 2, 1, 0]);

        // 1. Data-aware compilation: HelmertCollapse + PartialCenter.
        let plan_data = numenomics_passes::compile_plan_for_data(
            &model,
            CompileOptions::default(),
            Some(&bound),
        )
        .expect("compile_plan_for_data");
        assert_eq!(plan_data.helmert_collapses.len(), 1);
        assert_eq!(plan_data.partial_centerings.len(), 1);
        let partial_report =
            audit_plan(&plan_data, &bound).expect("audit_plan with Helmert+PartialCenter");
        assert!(
            partial_report.passed && partial_report.grad_passed,
            "Helmert+PartialCenter audit failed: max_diff={}, grad_max_diff={}",
            partial_report.max_diff,
            partial_report.grad_max_diff
        );

        // 2. Data-less compilation: HelmertCollapse + NonCenter.
        let plan_nc = numenomics_passes::compile_plan(&model, CompileOptions::default())
            .expect("compile_plan");
        assert_eq!(plan_nc.helmert_collapses.len(), 1);
        assert_eq!(plan_nc.non_centerings.len(), 1);
        let non_center_report =
            audit_plan(&plan_nc, &bound).expect("audit_plan with Helmert+NonCenter");
        assert!(
            non_center_report.passed && non_center_report.grad_passed,
            "Helmert+NonCenter audit failed: max_diff={}, grad_max_diff={}",
            non_center_report.max_diff,
            non_center_report.grad_max_diff
        );
    }

    #[test]
    fn audit_pass5_circulant_gp_1d_poisson_lgcp_passes() {
        let d = 32usize;
        #[allow(clippy::cast_precision_loss)]
        let h = 1.0 / ((d - 1) as f64);
        #[allow(clippy::cast_precision_loss)]
        let xs: Vec<f64> = (0..d).map(|i| (i as f64) * h).collect();
        #[allow(clippy::cast_possible_truncation)]
        let ys: Vec<i64> = (0..d)
            .map(|i| ((2.0 + (2.0 * std::f64::consts::PI * xs[i]).sin()).round() as i64).max(0))
            .collect();
        let bound = BoundData::new()
            .with_dim("N", d)
            .with_reals("x", xs)
            .with_ints("y", ys);

        for (label, src, expected_extra_params) in [
            (
                "fixed",
                r"
model lgcp_audit_fixed[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    K = rbf(x, 0.8, 0.25) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
",
                1usize,
            ),
            (
                "sampled",
                r"
model lgcp_audit_sampled[N](x: real[N], y: int[N]) {
    beta0 ~ normal(0, 2)
    alpha: positive ~ half_normal(1.0)
    rho: positive ~ half_normal(1.0)
    K = matern32(x, alpha, rho) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), K)
    plate i in N {
        observe y[i] ~ poisson_log(beta0 + f[i])
    }
}
",
                3usize,
            ),
        ] {
            let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
            let plan = numenomics_passes::compile_plan_with_data(
                &model,
                CompileOptions::default(),
                &bound,
            )
            .expect("compile_plan_with_data");
            assert_eq!(
                plan.circulant_gp_rewrites.len(),
                1,
                "{label}: expected Pass 5 Circulant GP rewrite"
            );
            let m = plan.circulant_gp_rewrites[0].embed_m1;
            let expected_dim = m + expected_extra_params;
            assert_eq!(
                try_count_plan_state_coords(&plan, &bound.dim_sizes),
                Some(expected_dim),
                "{label}: try_count_plan_state_coords must resolve embed_dim"
            );
            assert_eq!(
                try_count_reduced_coords(&plan, &bound.dim_sizes),
                Some(expected_dim),
                "{label}: try_count_reduced_coords must resolve embed_dim"
            );
            assert_eq!(count_reduced_coords(&plan, &bound.dim_sizes), expected_dim);

            let report = audit_plan(&plan, &bound)
                .unwrap_or_else(|e| panic!("{label}: audit_plan failed: {e}"));
            assert!(
                report.passed && report.grad_passed,
                "{label}: audit_plan failed: max_diff={}, tol={}, grad_max_diff={}, grad_tol={}",
                report.max_diff,
                report.tolerance,
                report.grad_max_diff,
                report.grad_tolerance
            );
            assert!(report.receipt.all_certificates_verified);
            assert!(
                report
                    .certificates
                    .iter()
                    .any(|c| c.pass == 5 && c.rule_id == numenomics_cert::RULE_CIRCULANT_GP_WHITEN),
                "{label}: expected verified pass5.circulant_gp_whiten certificate"
            );
        }
    }
}

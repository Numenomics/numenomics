//! Differential Bayes-factorization audit of a bound [`ReducedPosterior`] against the
//! zero-shared-kernel [`RefInterpreter`].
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
//!   windows of the sequence. The left side varies with `z` unless the marginal is right.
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

use crate::{bound_to_ref_data, resolve_dim_len};
use numenomics_lower::any_reachable;
use numenomics_model::{
    Atom, DimId, EmitDecl, ExprId, ExprKind, FactorKind, Literal, Model, Outcome, Posterior as _,
    Size, Stage, Support, Ty, VarDecl, VarId, VarKind,
};
use numenomics_passes::{
    BoundData, CompiledPlan, HmmMarginalElimination, ReducedPosterior, derive_bijectors,
};
use numenomics_ref::math::{cholesky_lower, log_sum_exp};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use std::collections::BTreeMap;

/// Maximum allowable Bayes-factorization discrepancy against the Reference Interpreter.
pub(crate) const AUDIT_TOL: f64 = 1e-10;

const N_THETA_PROBES: usize = 3;

/// Offsets, in conditional standard deviations, at which removed latents are probed.
const LATENT_SHIFTS: [f64; 3] = [0.0, 0.75, -1.3];

/// Largest violation of the module-level identity over all probe points.
///
/// # Errors
/// Returns an error if a probe cannot be built for some support, or if either evaluator
/// faults or leaves the support at a probe.
pub(crate) fn max_discrepancy(
    posterior: &ReducedPosterior,
    bound: &BoundData,
) -> Result<f64, String> {
    let plan = posterior.plan();
    let data = bound_to_ref_data(bound);
    let interp = RefInterpreter::new(&plan.model);
    let mut evaluator = posterior.evaluator();
    let mut grad = vec![0.0_f64; posterior.layout().total_dim];
    let mut max_disc = 0.0_f64;

    for probe_idx in 0..N_THETA_PROBES {
        let probe = ThetaProbe::build(plan, bound, probe_idx)?;
        let q = probe.sampling_coords(posterior)?;
        let marginal =
            finite(evaluator.value_grad(&q, &mut grad), "reduced evaluator")? - probe.log_jacobian;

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
        let non_center_log_jacobian = apply_non_centerings(plan, &data, &probe, &mut params)?;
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
            let disc = (joint + non_center_log_jacobian - (marginal + conditional)).abs();
            if !disc.is_finite() {
                return Err("non-finite audit discrepancy".to_owned());
            }
            max_disc = max_disc.max(disc);
        }
    }
    Ok(max_disc)
}

/// Sampling coordinates of audit probe `0`, a point inside the support of every parameter.
///
/// # Errors
/// Returns an error if a state variable has a support without a probe.
pub(crate) fn interior_point(
    posterior: &ReducedPosterior,
    bound: &BoundData,
) -> Result<Vec<f64>, String> {
    ThetaProbe::build(posterior.plan(), bound, 0)?.sampling_coords(posterior)
}

/// `plan` with Pass 6 charts on its constrained density, so that vector parameters can be
/// bound at `optimize < 6`. Charts change coordinates only, not the density under audit.
pub(crate) fn with_charts(plan: &CompiledPlan) -> CompiledPlan {
    let bijectors = derive_bijectors(&plan.post_constrained);
    CompiledPlan {
        unconstrained: plan
            .post_constrained
            .clone()
            .into_unconstrained(bijectors.clone()),
        bijectors,
        optimize: 6,
        coordinates: numenomics_passes::CoordinateSpace::Unconstrained,
        ..plan.clone()
    }
}

fn finite(outcome: Outcome, who: &str) -> Result<f64, String> {
    match outcome {
        Outcome::Finite(v) => Ok(v),
        Outcome::OutsideSupport => Err(format!("{who} reported OutsideSupport at an audit probe")),
        Outcome::Fault { kind, message, .. } => Err(format!("{who} fault ({kind}): {message}")),
    }
}

fn var_len(model: &Model, dim_sizes: &BTreeMap<String, usize>, var: &VarDecl) -> usize {
    var.ty
        .dims
        .iter()
        .map(|&d| resolve_dim_len(model, d, dim_sizes))
        .product()
}

/// One constrained state `θ`, in `plan.post_constrained.state_vars` order.
struct ThetaProbe {
    values: Vec<Vec<f64>>,
    log_jacobian: f64,
}

impl ThetaProbe {
    fn build(plan: &CompiledPlan, bound: &BoundData, probe_idx: usize) -> Result<Self, String> {
        let charted = plan.coordinates == numenomics_passes::CoordinateSpace::Unconstrained;
        let mut values = Vec::with_capacity(plan.post_constrained.state_vars.len());
        let mut log_jacobian = 0.0;
        for (var_idx, var) in plan.post_constrained.state_vars.iter().enumerate() {
            let support = ProbeSupport::resolve(plan, bound, var)?;
            let len = var_len(&plan.model, &bound.dim_sizes, var);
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
    Simplex(usize),
    ZeroSum(usize),
    CholCorr(usize),
}

#[allow(clippy::cast_precision_loss)]
impl ProbeSupport {
    fn resolve(plan: &CompiledPlan, bound: &BoundData, var: &VarDecl) -> Result<Self, String> {
        let axis = |dim| resolve_dim_len(&plan.model, dim, &bound.dim_sizes);
        Ok(match var.ty.support {
            Support::Real => Self::Real,
            Support::Lower(lo) => Self::Lower(const_bound(plan, lo)?),
            Support::Upper(hi) => Self::Upper(const_bound(plan, hi)?),
            Support::Interval(lo, hi) => {
                Self::Interval(const_bound(plan, lo)?, const_bound(plan, hi)?)
            }
            Support::Ordered(dim) => Self::Ordered(axis(dim)),
            Support::Simplex(dim) => Self::Simplex(axis(dim)),
            Support::ZeroSum(dim) => Self::ZeroSum(axis(dim)),
            Support::CholCorr(dim) => Self::CholCorr(axis(dim)),
            ref other @ (Support::Spd(_) | Support::UnitVector(_) | Support::Finite(_)) => {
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
            Self::Ordered(k) | Self::Simplex(k) | Self::ZeroSum(k) => k,
            Self::CholCorr(k) => k * k,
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
        // Distinct values in [0, 1) without a period shared with K, rows or probes.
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
                    // Off-diagonal mass below 1 leaves a positive diagonal of a unit row.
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
                .map(|w| (w[1] - w[0]).ln())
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
        _ => Err(format!("expected constant bound expression at {expr:?}")),
    }
}

/// `params` with zeros for continuous parameters it lacks. The reference binds every
/// parameter before it evaluates anything, also the ones an expression does not read.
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

/// Writes `u_g = loc + scale · ζ_g` for every Pass 5 block into `params` and returns
/// `Σ_b G_b ln(scale_b)`. `loc` and `scale` are evaluated by the Reference Interpreter.
fn apply_non_centerings(
    plan: &CompiledPlan,
    data: &DataEnv,
    probe: &ThetaProbe,
    params: &mut ParamEnv,
) -> Result<f64, String> {
    if plan.non_centerings.is_empty() {
        return Ok(0.0);
    }
    let mut scratch = bind_missing_reals(&plan.model, data, params);
    let mut log_jacobian = 0.0;
    for nc in &plan.non_centerings {
        let zeta = probe
            .value(plan, nc.non_centered_var)
            .ok_or_else(|| format!("no state for `{}`", nc.non_centered_name))?;
        let affine = Model {
            exprs: plan.post_constrained.exprs.clone(),
            emits: [("loc", nc.loc), ("scale", nc.scale)]
                .map(|(name, expr)| EmitDecl {
                    name: name.to_owned(),
                    expr,
                    ty: Ty::scalar_real(Stage::Param),
                    span: plan.model.span,
                })
                .to_vec(),
            ..plan.model.clone()
        };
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
    Ok(log_jacobian)
}

/// Writes one value of every Pass 4 latent into `params` and returns its conditional
/// log-density `log p(α | θ, y)`.
#[allow(clippy::cast_precision_loss)]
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
    Ok(log_cond)
}

/// `p(z | θ, y)` of one marginalized path, from reference-evaluated potentials.
///
/// Restricting the model to the factors that mention `z` and to the window `[t]` gives
/// `ℓ_t(i) = ln π_i + e_t(i)`. The window `[t−1, t]` gives
/// `ℓ_t(i, j) = ln π_i + e_{t−1}(i) + ln A_ij + e_t(j)`. Hence the transition potential
/// `ln A_ij + e_t(j) = ℓ_t(i, j) − ℓ_{t−1}(i)`, with no quantity taken from the runtime.
struct HmmPathPosterior {
    name: String,
    n_states: usize,
    /// `ℓ_0(i)`.
    initial: Vec<f64>,
    /// `K × K` row-major transition potentials for `t = 1..T`.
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

    /// Paths that between them use every state, self-transitions and cross-transitions.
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

/// Rows `start .. start + len` along `dim` of every data variable indexed by `dim`.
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

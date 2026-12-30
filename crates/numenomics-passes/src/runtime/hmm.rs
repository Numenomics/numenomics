//! Pass 3 exact HMM forward marginalization, reverse-mode AD, and FFBS reconstruction.
//!
//! Supports arbitrary nonnegative emission families proved in
//! `NumenomicsPPL.HmmMarginal` (`hmm_marginal_sound`, `hmm_ffbs_factorization`) and
//! `NumenomicsPPL.HmmTimeVarying` (`hmm_timeVarying_marginal_sound`), optional
//! `| mi(mask)` missing-observation masking (zero-contribution, NaN-safe), and
//! zero-allocation steady-state evaluation via [`HmmScratch`] and [`Bundle`].

use super::BoundData;
use crate::hmm_marginal::{HmmEmissionArgSpec, HmmMarginalElimination};
use crate::lower_density::eval_static_data_mask_over_plate;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_core::hmm::{Bundle, Emissions, Form};
use numenomics_core::rng::Substream;
use numenomics_core::special::{
    HALF_LN_2PI, LN_PI, digamma, lgamma, log_sum_exp, log1p_sq_div, sigmoid, softplus,
};
use numenomics_model::{Atom, DistFamily, Dtype, ExprKind, Literal, Outcome, VarId};
use std::collections::BTreeMap;

/// Source of a scalar or per-state real emission parameter.
#[derive(Debug, Clone)]
pub(super) enum HmmParamRef {
    /// Constant scalar literal.
    Const(f64),
    /// Latent scalar parameter at `theta[offset]`.
    StateScalar { offset: usize },
    /// Latent per-state parameter at `theta[offset + s]`.
    StatePerState { offset: usize },
    /// Fixed scalar data value.
    DataScalar(f64),
    /// Fixed per-state data vector (`values[s]`).
    DataPerState(Vec<f64>),
}

impl HmmParamRef {
    #[inline]
    fn eval(&self, theta: &[f64], state_idx: usize) -> f64 {
        match self {
            Self::Const(v) | Self::DataScalar(v) => *v,
            Self::StateScalar { offset } => theta[*offset],
            Self::StatePerState { offset } => theta[*offset + state_idx],
            Self::DataPerState(values) => values[state_idx],
        }
    }

    #[inline]
    const fn is_state(&self) -> bool {
        matches!(self, Self::StateScalar { .. } | Self::StatePerState { .. })
    }

    #[inline]
    fn add_grad(&self, state_idx: usize, grad: f64, g_theta: &mut [f64]) {
        match self {
            Self::StateScalar { offset } => g_theta[*offset] += grad,
            Self::StatePerState { offset } => g_theta[*offset + state_idx] += grad,
            Self::Const(_) | Self::DataScalar(_) | Self::DataPerState(_) => {}
        }
    }
}

/// Source of a 2D per-state vector emission parameter (`[State, Vocab]`).
#[derive(Debug, Clone)]
pub(super) enum HmmVecParamRef {
    /// Latent 2D parameter at `theta[offset + s * event_len + v]`.
    State { offset: usize, event_len: usize },
    /// Fixed 2D data array (`values[s * event_len + v]`).
    Data { values: Vec<f64>, event_len: usize },
}

impl HmmVecParamRef {
    #[inline]
    const fn event_len(&self) -> usize {
        match self {
            Self::State { event_len, .. } | Self::Data { event_len, .. } => *event_len,
        }
    }

    #[inline]
    fn row<'a>(&'a self, theta: &'a [f64], state_idx: usize) -> &'a [f64] {
        match self {
            Self::State { offset, event_len } => {
                let start = *offset + state_idx * *event_len;
                &theta[start..start + *event_len]
            }
            Self::Data { values, event_len } => {
                let start = state_idx * *event_len;
                &values[start..start + *event_len]
            }
        }
    }

    #[inline]
    fn add_grad(&self, state_idx: usize, v: usize, grad: f64, g_theta: &mut [f64]) {
        if let Self::State { offset, event_len } = self {
            g_theta[*offset + state_idx * *event_len + v] += grad;
        }
    }
}

/// Source of Binomial / `BinomialLogit` trial counts `n` (scalar or per-time `[Time]`).
#[derive(Debug, Clone)]
pub(super) enum HmmTrialRef {
    Scalar(f64),
    PerTime(Vec<f64>),
}

impl HmmTrialRef {
    #[inline]
    fn eval(&self, t: usize) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::PerTime(vals) => vals[t],
        }
    }
}

/// Emission representation bound to a Pass 3 HMM block.
#[derive(Debug, Clone)]
pub(super) enum HmmEmission {
    /// Unmodified `Normal(mu, sigma)` using [`Bundle`]'s fused quadratic [`Emissions`] path.
    NormalFast {
        mu: HmmParamRef,
        sigma: HmmParamRef,
        y: Vec<f64>,
    },
    /// General emission family (non-Normal or `| mi(mask)`-masked) evaluated into
    /// `emit_logp[t, s]` and swept via [`Bundle`] with `emissions: None`.
    General {
        family: DistFamily,
        params: Vec<HmmParamRef>,
        vec_param: Option<HmmVecParamRef>,
        trials: Option<HmmTrialRef>,
        /// Observed real values (0.0 in masked slots).
        y_real: Vec<f64>,
        /// Observed integer categories for `Categorical`/`CategoricalLogit` (0 in masked slots).
        y_int: Vec<i64>,
        /// Precomputed observation-only log-combinatorial constants (`lgamma(y+1)` or `log C(n, y)`).
        y_const_log: Vec<f64>,
        /// Precomputed `y[t].ln()` for `LogNormal` / `Gamma` (0.0 in masked slots).
        y_ln: Vec<f64>,
        /// Optional static missingness mask (`true` -> emit `0.0` log-lik and `0.0` grad).
        is_missing: Option<Vec<bool>>,
        /// `true` if any unmasked observation lies outside distribution support -> `OutsideSupport`.
        has_invalid_unmasked_obs: bool,
    },
}

/// Data-bound Pass 3 marginalized HMM block (`forward algorithm` + `FFBS`).
#[derive(Debug, Clone)]
pub(super) struct HmmBlock {
    pub(super) discrete_name: String,
    pub(super) time_len: usize,
    state_count: usize,
    pi_offset: usize,
    trans_offset: usize,
    emission: HmmEmission,
    /// Sweeps over the transitions; `None` for a chain without any (`time_len <= 1`).
    sweeps: Option<Bundle>,
}

/// One chain whose first forward variable holds the initial state and the first observation. The
/// emission after transition `t` is `linear[s] + weight[s] * (y[t + 1] + shift[s])^2`.
fn transition_sweeps_normal(states: usize, y: &[f64]) -> Option<Bundle> {
    let steps = y.len().checked_sub(1).filter(|&steps| steps > 0)?;
    let offset = y[1..]
        .iter()
        .flat_map(|&yt| std::iter::repeat_n(yt, states));
    let square = Form {
        offset: Some(offset.collect()),
        columns: Vec::new(),
    };
    let emissions = Emissions::new(steps, states, Form::default(), vec![square]);
    Some(Bundle::new(
        states,
        vec![0; steps],
        vec![0],
        Some(emissions),
    ))
}

/// One chain taking arbitrary precomputed `emit_logp[t, s]` for `t = 1..time_len`.
fn transition_sweeps_general(states: usize, time_len: usize) -> Option<Bundle> {
    let steps = time_len.checked_sub(1).filter(|&steps| steps > 0)?;
    Some(Bundle::new(states, vec![0; steps], vec![0], None))
}

#[inline]
fn is_integer_valued(x: f64) -> bool {
    x.is_finite() && (x - x.round()).abs() < 1e-12
}

/// Cancellation-free `NegBinomial2(mu, phi)` log-PMF (`y >= 0`, `mu > 0`, `phi > 0`).
#[inline]
fn nb2_logp(y: f64, y_const_log: f64, mu: f64, phi: f64) -> f64 {
    if phi > 1e6 * (y + 1.0) {
        let r_delta = if y == 0.0 {
            0.0
        } else {
            let ym1 = y - 1.0;
            (y * ym1) / (2.0 * phi) - (y * ym1 * (2.0 * y - 1.0)) / (12.0 * phi * phi)
        };
        if mu <= phi {
            let l1p = (mu / phi).ln_1p();
            r_delta - y_const_log + y * (mu.ln() - l1p) - phi * l1p
        } else {
            let l1p_inv = (phi / mu).ln_1p();
            let log_phi = phi.ln();
            r_delta - y_const_log + y * (log_phi - l1p_inv) + phi * (log_phi - mu.ln() - l1p_inv)
        }
    } else {
        let rising = if y == 0.0 {
            0.0
        } else {
            lgamma(y + phi) - lgamma(phi)
        };
        if mu <= phi {
            let l1p = (mu / phi).ln_1p();
            let y_term = if y == 0.0 {
                0.0
            } else {
                y * (mu.ln() - phi.ln() - l1p)
            };
            rising - y_const_log + y_term - phi * l1p
        } else {
            let l1p_inv = (phi / mu).ln_1p();
            let y_term = if y == 0.0 { 0.0 } else { -y * l1p_inv };
            rising - y_const_log + y_term + phi * (phi.ln() - mu.ln() - l1p_inv)
        }
    }
}

/// Exact cancellation-free partials `(d_mu, d_phi)` of `NegBinomial2(mu, phi)` log-PMF.
#[inline]
fn nb2_grad(y: f64, mu: f64, phi: f64, need_phi: bool) -> (f64, f64) {
    let d_mu = if mu <= phi {
        (y / mu - 1.0) / (1.0 + mu / phi)
    } else {
        let r = phi / mu;
        (y / mu - 1.0) * (r / (1.0 + r))
    };
    if !need_phi {
        return (d_mu, 0.0);
    }
    let d_phi = if phi > 1e6 * (y + 1.0) {
        let inv_phi = 1.0 / phi;
        let inv_phi2 = inv_phi * inv_phi;
        if mu < 1e-4 * phi {
            let ym1 = y - 1.0;
            let diff = y - mu;
            let c2 = 0.5 * (y - diff * diff);
            let mu2 = mu * mu;
            let c3 = (y * ym1 * (2.0 * y - 1.0)) / 6.0 - y * mu2 + (2.0 / 3.0) * mu2 * mu;
            let yy1 = y * ym1;
            let c4 = -0.25 * yy1 * yy1 + y * mu2 * mu - 0.75 * mu2 * mu2;
            inv_phi2 * (c2 + inv_phi * (c3 + inv_phi * c4))
        } else {
            let d_r = if y == 0.0 {
                0.0
            } else {
                let ym1 = y - 1.0;
                y * inv_phi - 0.5 * y * ym1 * inv_phi2
                    + (y * ym1 * (2.0 * y - 1.0) / 6.0) * inv_phi2 * inv_phi
            };
            if mu <= phi {
                let u = mu / phi;
                d_r - u.ln_1p() + (u - y * inv_phi) / (1.0 + u)
            } else {
                let r = phi / mu;
                d_r + (phi.ln() - mu.ln() - r.ln_1p()) + (1.0 - y / mu) / (1.0 + r)
            }
        }
    } else {
        let d_r = if y == 0.0 {
            0.0
        } else {
            digamma(y + phi) - digamma(phi)
        };
        if mu <= phi {
            let u = mu / phi;
            d_r - u.ln_1p() + (u - y / phi) / (1.0 + u)
        } else {
            let r = phi / mu;
            d_r + (phi.ln() - mu.ln() - r.ln_1p()) + (1.0 - y / mu) / (1.0 + r)
        }
    };
    (d_mu, d_phi)
}

/// Cancellation-free `NegBinomial2Log(eta, phi)` log-PMF (`y >= 0`, `phi > 0`).
#[inline]
fn nb2_log_logp(y: f64, y_const_log: f64, eta: f64, phi: f64) -> f64 {
    let log_phi = phi.ln();
    let d = eta - log_phi;
    let sp_pos = softplus(d);
    if phi > 1e6 * (y + 1.0) {
        let r_delta = if y == 0.0 {
            0.0
        } else {
            let ym1 = y - 1.0;
            (y * ym1) / (2.0 * phi) - (y * ym1 * (2.0 * y - 1.0)) / (12.0 * phi * phi)
        };
        let y_term = if y == 0.0 {
            0.0
        } else if d <= 0.0 {
            y * (eta - sp_pos)
        } else {
            y * (log_phi - softplus(-d))
        };
        r_delta - y_const_log + y_term - phi * sp_pos
    } else {
        let rising = if y == 0.0 {
            0.0
        } else {
            lgamma(y + phi) - lgamma(phi)
        };
        let y_term = if y == 0.0 { 0.0 } else { -y * softplus(-d) };
        rising - y_const_log + y_term - phi * sp_pos
    }
}

/// Exact cancellation-free partials `(d_eta, d_phi)` of `NegBinomial2Log(eta, phi)` log-PMF.
#[inline]
fn nb2_log_grad(y: f64, eta: f64, phi: f64, need_phi: bool) -> (f64, f64) {
    let log_phi = phi.ln();
    let d = eta - log_phi;
    let p_mu = sigmoid(d);
    let q_phi = sigmoid(-d);
    let d_eta = y * q_phi - phi * p_mu;
    if !need_phi {
        return (d_eta, 0.0);
    }
    let d_phi = if phi > 1e6 * (y + 1.0) {
        let inv_phi = 1.0 / phi;
        let inv_phi2 = inv_phi * inv_phi;
        // `d < ln(1e-4)` <=> `mu / phi = exp(d) < 1e-4`
        if d < -9.210_340_371_976_184 {
            let mu = eta.exp();
            let ym1 = y - 1.0;
            let diff = y - mu;
            let c2 = 0.5 * (y - diff * diff);
            let mu2 = mu * mu;
            let c3 = (y * ym1 * (2.0 * y - 1.0)) / 6.0 - y * mu2 + (2.0 / 3.0) * mu2 * mu;
            let yy1 = y * ym1;
            let c4 = -0.25 * yy1 * yy1 + y * mu2 * mu - 0.75 * mu2 * mu2;
            inv_phi2 * (c2 + inv_phi * (c3 + inv_phi * c4))
        } else {
            let d_r = if y == 0.0 {
                0.0
            } else {
                let ym1 = y - 1.0;
                y * inv_phi - 0.5 * y * ym1 * inv_phi2
                    + (y * ym1 * (2.0 * y - 1.0) / 6.0) * inv_phi2 * inv_phi
            };
            d_r - softplus(d) + p_mu - (y * inv_phi) * q_phi
        }
    } else {
        let d_r = if y == 0.0 {
            0.0
        } else {
            digamma(y + phi) - digamma(phi)
        };
        d_r - softplus(d) + p_mu - (y / phi) * q_phi
    };
    (d_eta, d_phi)
}

fn resolve_const_f64(plan: &CompiledPlan, expr: numenomics_model::ExprId) -> Result<f64, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) if v.is_finite() => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(*v as f64),
        _ => Err(format!(
            "HMM constant emission argument at {expr:?} is not a finite numeric literal"
        )),
    }
}

fn bind_param_ref(
    plan: &CompiledPlan,
    spec: &HmmEmissionArgSpec,
    state_count: usize,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
    require_positive_data: bool,
) -> Result<HmmParamRef, String> {
    match spec {
        HmmEmissionArgSpec::Const { expr } => {
            let v = resolve_const_f64(plan, *expr)?;
            if require_positive_data && (v <= 0.0 || !v.is_finite()) {
                return Err(format!("HMM constant emission arg must be > 0, got {v}"));
            }
            Ok(HmmParamRef::Const(v))
        }
        HmmEmissionArgSpec::Scalar { var, name } => {
            if let Some(&offset) = var_c_offset_map.get(var) {
                Ok(HmmParamRef::StateScalar { offset })
            } else {
                let vals = data
                    .reals
                    .get(name)
                    .ok_or_else(|| format!("missing HMM emission data `{name}`"))?;
                if vals.len() != 1 {
                    return Err(format!(
                        "HMM scalar data `{name}` len {} != expected 1",
                        vals.len()
                    ));
                }
                let v = vals[0];
                if !v.is_finite() || (require_positive_data && v <= 0.0) {
                    return Err(format!(
                        "HMM scalar data `{name}` must be strictly positive and finite"
                    ));
                }
                Ok(HmmParamRef::DataScalar(v))
            }
        }
        HmmEmissionArgSpec::PerState { var, name } => {
            if let Some(&offset) = var_c_offset_map.get(var) {
                Ok(HmmParamRef::StatePerState { offset })
            } else {
                let vals = data
                    .reals
                    .get(name)
                    .ok_or_else(|| format!("missing HMM emission data `{name}`"))?;
                if vals.len() != state_count {
                    return Err(format!(
                        "HMM per-state data `{name}` len {} != expected {state_count}",
                        vals.len()
                    ));
                }
                if vals
                    .iter()
                    .any(|&v| !v.is_finite() || (require_positive_data && v <= 0.0))
                {
                    return Err(format!(
                        "HMM per-state data `{name}` must be strictly positive and finite"
                    ));
                }
                Ok(HmmParamRef::DataPerState(vals.clone()))
            }
        }
        other => Err(format!("unexpected scalar/per-state HMM arg {other:?}")),
    }
}

#[allow(clippy::too_many_lines)]
fn bind_trial_ref(
    plan: &CompiledPlan,
    spec: &HmmEmissionArgSpec,
    time_len: usize,
    is_missing: Option<&[bool]>,
    data: &BoundData,
) -> Result<HmmTrialRef, String> {
    match spec {
        HmmEmissionArgSpec::Const { expr } => {
            Ok(HmmTrialRef::Scalar(resolve_const_f64(plan, *expr)?))
        }
        HmmEmissionArgSpec::Scalar { var, name } => {
            let dtype = plan
                .post_constrained
                .data_vars
                .iter()
                .find(|v| v.id == *var)
                .map(|v| v.ty.dtype)
                .ok_or_else(|| format!("missing HMM trial var `{name}` in data_vars"))?;
            let val = if dtype == Dtype::Int {
                let vals = data
                    .ints
                    .get(name)
                    .ok_or_else(|| format!("missing HMM int trial data `{name}`"))?;
                if vals.len() != 1 {
                    return Err(format!(
                        "HMM scalar trial data `{name}` len {} != 1",
                        vals.len()
                    ));
                }
                #[allow(clippy::cast_precision_loss)]
                {
                    vals[0] as f64
                }
            } else {
                let vals = data
                    .reals
                    .get(name)
                    .ok_or_else(|| format!("missing HMM real trial data `{name}`"))?;
                if vals.len() != 1 {
                    return Err(format!(
                        "HMM scalar trial data `{name}` len {} != 1",
                        vals.len()
                    ));
                }
                vals[0]
            };
            if !val.is_finite() {
                return Err(format!("non-finite HMM scalar trial count `{name}`: {val}"));
            }
            Ok(HmmTrialRef::Scalar(val))
        }
        HmmEmissionArgSpec::PerTimeData { var, name } => {
            let dtype = plan
                .post_constrained
                .data_vars
                .iter()
                .find(|v| v.id == *var)
                .map(|v| v.ty.dtype)
                .ok_or_else(|| format!("missing HMM trial var `{name}` in data_vars"))?;
            let mut out = Vec::with_capacity(time_len);
            if dtype == Dtype::Int {
                let vals = data
                    .ints
                    .get(name)
                    .ok_or_else(|| format!("missing HMM int trial data `{name}`"))?;
                if vals.len() != time_len {
                    return Err(format!(
                        "HMM trial data `{name}` len {} != time_len {time_len}",
                        vals.len()
                    ));
                }
                for (t, &v) in vals.iter().enumerate() {
                    if is_missing.is_some_and(|m| m[t]) {
                        out.push(0.0);
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        out.push(v as f64);
                    }
                }
            } else {
                let vals = data
                    .reals
                    .get(name)
                    .ok_or_else(|| format!("missing HMM real trial data `{name}`"))?;
                if vals.len() != time_len {
                    return Err(format!(
                        "HMM trial data `{name}` len {} != time_len {time_len}",
                        vals.len()
                    ));
                }
                for (t, &v) in vals.iter().enumerate() {
                    if is_missing.is_some_and(|m| m[t]) {
                        out.push(0.0);
                    } else {
                        if !v.is_finite() {
                            return Err(format!(
                                "non-finite HMM trial data `{name}` at index {t}: {v}"
                            ));
                        }
                        out.push(v);
                    }
                }
            }
            Ok(HmmTrialRef::PerTime(out))
        }
        other => Err(format!("unexpected binomial trial HMM arg {other:?}")),
    }
}

fn load_obs_real(
    plan: &CompiledPlan,
    obs_var: VarId,
    obs_name: &str,
    time_dim_name: &str,
    time_len: usize,
    is_missing: Option<&[bool]>,
    data: &BoundData,
) -> Result<Vec<f64>, String> {
    let dtype = plan
        .post_constrained
        .data_vars
        .iter()
        .find(|v| v.id == obs_var)
        .map(|v| v.ty.dtype)
        .ok_or_else(|| format!("missing HMM obs var `{obs_name}` in data_vars"))?;
    let mut out = Vec::with_capacity(time_len);
    if dtype == Dtype::Int {
        let ints = data
            .ints
            .get(obs_name)
            .ok_or_else(|| format!("missing HMM observed int data `{obs_name}`"))?;
        if ints.len() != time_len {
            return Err(format!(
                "HMM observed `{obs_name}` len {} != seq dim `{time_dim_name}` len {time_len}",
                ints.len()
            ));
        }
        for (t, &v) in ints.iter().enumerate() {
            if is_missing.is_some_and(|m| m[t]) {
                out.push(0.0);
            } else {
                #[allow(clippy::cast_precision_loss)]
                out.push(v as f64);
            }
        }
    } else {
        let reals = data
            .reals
            .get(obs_name)
            .ok_or_else(|| format!("missing HMM observed data `{obs_name}`"))?;
        if reals.len() != time_len {
            return Err(format!(
                "HMM observed `{obs_name}` len {} != seq dim `{time_dim_name}` len {time_len}",
                reals.len()
            ));
        }
        for (t, &v) in reals.iter().enumerate() {
            if is_missing.is_some_and(|m| m[t]) {
                out.push(0.0);
            } else {
                if !v.is_finite() {
                    return Err(format!(
                        "non-finite HMM observed `{obs_name}` at index {t}: {v}"
                    ));
                }
                out.push(v);
            }
        }
    }
    Ok(out)
}

fn load_obs_int(
    obs_name: &str,
    time_dim_name: &str,
    time_len: usize,
    is_missing: Option<&[bool]>,
    data: &BoundData,
) -> Result<Vec<i64>, String> {
    let ints = data
        .ints
        .get(obs_name)
        .ok_or_else(|| format!("missing HMM observed int data `{obs_name}`"))?;
    if ints.len() != time_len {
        return Err(format!(
            "HMM observed `{obs_name}` len {} != seq dim `{time_dim_name}` len {time_len}",
            ints.len()
        ));
    }
    let mut out = Vec::with_capacity(time_len);
    for (t, &v) in ints.iter().enumerate() {
        if is_missing.is_some_and(|m| m[t]) {
            out.push(0);
        } else {
            out.push(v);
        }
    }
    Ok(out)
}

pub(super) fn bind_hmm_blocks(
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Vec<HmmBlock>, String> {
    let mut hmm_blocks = Vec::with_capacity(plan.hmm_marginals.len());
    for hmm in &plan.hmm_marginals {
        hmm_blocks.push(bind_single_hmm_block(plan, hmm, var_c_offset_map, data)?);
    }
    Ok(hmm_blocks)
}

#[allow(clippy::too_many_lines)]
fn bind_single_hmm_block(
    plan: &CompiledPlan,
    hmm: &HmmMarginalElimination,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<HmmBlock, String> {
    let time_len = resolve_dim_len_checked(&plan.model, hmm.time_dim, &data.dim_sizes)?;
    let state_count = resolve_dim_len_checked(&plan.model, hmm.state_dim, &data.dim_sizes)?;
    if state_count == 0 {
        return Err(format!("HMM `{}` has no states", hmm.discrete_name));
    }

    // CRITICAL SOUNDNESS: evaluate static `| mi(mask)` BEFORE inspecting `y[t]` (NaN-safe).
    let is_missing = if let Some(mask_expr) = hmm.missing_mask {
        Some(eval_static_data_mask_over_plate(
            plan,
            data,
            hmm.time_dim,
            time_len,
            mask_expr,
        )?)
    } else {
        None
    };

    let pi_offset = *var_c_offset_map
        .get(&hmm.init_probs_var)
        .ok_or_else(|| format!("missing HMM init probs var `{}`", hmm.init_probs_name))?;
    let trans_offset = *var_c_offset_map
        .get(&hmm.trans_var)
        .ok_or_else(|| format!("missing HMM transition var `{}`", hmm.trans_name))?;

    let (emission, sweeps) = if hmm.emission_family == DistFamily::Normal && is_missing.is_none() {
        let y = load_obs_real(
            plan,
            hmm.obs_var,
            &hmm.obs_var_name,
            &hmm.time_dim_name,
            time_len,
            None,
            data,
        )?;
        let mu = bind_param_ref(
            plan,
            &hmm.emission_args[0],
            state_count,
            var_c_offset_map,
            data,
            false,
        )?;
        let sigma = bind_param_ref(
            plan,
            &hmm.emission_args[1],
            state_count,
            var_c_offset_map,
            data,
            true,
        )?;
        let sweeps = transition_sweeps_normal(state_count, &y);
        (HmmEmission::NormalFast { mu, sigma, y }, sweeps)
    } else {
        let family = hmm.emission_family;
        let mut params = Vec::new();
        let mut vec_param = None;
        let mut trials = None;
        let mut y_real = Vec::new();
        let mut y_int = Vec::new();
        let mut y_const_log = Vec::new();
        let mut y_ln = Vec::new();
        let mut has_invalid_unmasked_obs = false;

        match family {
            DistFamily::Categorical | DistFamily::CategoricalLogit => {
                let HmmEmissionArgSpec::PerStateVec {
                    var,
                    name,
                    event_dim,
                    ..
                } = &hmm.emission_args[0]
                else {
                    return Err("Categorical HMM emission requires PerStateVec arg".to_owned());
                };
                let event_len = resolve_dim_len_checked(&plan.model, *event_dim, &data.dim_sizes)?;
                if event_len == 0 {
                    return Err(format!(
                        "Categorical HMM `{}` has empty vocabulary",
                        hmm.discrete_name
                    ));
                }
                let vp = if let Some(&offset) = var_c_offset_map.get(var) {
                    HmmVecParamRef::State { offset, event_len }
                } else {
                    let vals = data
                        .reals
                        .get(name)
                        .ok_or_else(|| format!("missing HMM emission data `{name}`"))?;
                    if vals.len() != state_count * event_len {
                        return Err(format!(
                            "HMM emission `{name}` len {} != {}",
                            vals.len(),
                            state_count * event_len
                        ));
                    }
                    HmmVecParamRef::Data {
                        values: vals.clone(),
                        event_len,
                    }
                };
                y_int = load_obs_int(
                    &hmm.obs_var_name,
                    &hmm.time_dim_name,
                    time_len,
                    is_missing.as_deref(),
                    data,
                )?;
                for (t, &k) in y_int.iter().enumerate() {
                    if is_missing.as_deref().is_some_and(|m| m[t]) {
                        continue;
                    }
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    if k < 0 || (k as usize) >= event_len {
                        has_invalid_unmasked_obs = true;
                    }
                }
                vec_param = Some(vp);
            }
            DistFamily::Binomial | DistFamily::BinomialLogit => {
                let tr = bind_trial_ref(
                    plan,
                    &hmm.emission_args[0],
                    time_len,
                    is_missing.as_deref(),
                    data,
                )?;
                let p_param = bind_param_ref(
                    plan,
                    &hmm.emission_args[1],
                    state_count,
                    var_c_offset_map,
                    data,
                    false,
                )?;
                y_real = load_obs_real(
                    plan,
                    hmm.obs_var,
                    &hmm.obs_var_name,
                    &hmm.time_dim_name,
                    time_len,
                    is_missing.as_deref(),
                    data,
                )?;
                y_const_log = vec![0.0; time_len];
                for t in 0..time_len {
                    if is_missing.as_deref().is_some_and(|m| m[t]) {
                        continue;
                    }
                    let nt = tr.eval(t);
                    let yt = y_real[t];
                    if nt < 0.0
                        || !is_integer_valued(nt)
                        || yt < 0.0
                        || yt > nt
                        || !is_integer_valued(yt)
                    {
                        has_invalid_unmasked_obs = true;
                    } else {
                        y_const_log[t] =
                            lgamma(nt + 1.0) - lgamma(yt + 1.0) - lgamma(nt - yt + 1.0);
                    }
                }
                trials = Some(tr);
                params.push(p_param);
            }
            _ => {
                y_real = load_obs_real(
                    plan,
                    hmm.obs_var,
                    &hmm.obs_var_name,
                    &hmm.time_dim_name,
                    time_len,
                    is_missing.as_deref(),
                    data,
                )?;
                for (idx, spec) in hmm.emission_args.iter().enumerate() {
                    let req_pos = matches!(
                        (family, idx),
                        (
                            DistFamily::Normal
                                | DistFamily::LogNormal
                                | DistFamily::NegBinomial2Log,
                            1
                        ) | (DistFamily::Exponential | DistFamily::Poisson, 0)
                            | (DistFamily::Gamma | DistFamily::NegBinomial2, 0 | 1)
                            | (DistFamily::StudentT, 0 | 2)
                    );
                    params.push(bind_param_ref(
                        plan,
                        spec,
                        state_count,
                        var_c_offset_map,
                        data,
                        req_pos,
                    )?);
                }
                match family {
                    DistFamily::Poisson | DistFamily::PoissonLog => {
                        y_const_log = vec![0.0; time_len];
                        for t in 0..time_len {
                            if is_missing.as_deref().is_some_and(|m| m[t]) {
                                continue;
                            }
                            let yt = y_real[t];
                            if yt < 0.0 || !is_integer_valued(yt) {
                                has_invalid_unmasked_obs = true;
                            } else {
                                y_const_log[t] = lgamma(yt + 1.0);
                            }
                        }
                    }
                    DistFamily::NegBinomial2 | DistFamily::NegBinomial2Log => {
                        y_const_log = vec![0.0; time_len];
                        for t in 0..time_len {
                            if is_missing.as_deref().is_some_and(|m| m[t]) {
                                continue;
                            }
                            let yt = y_real[t];
                            if yt < 0.0 || !is_integer_valued(yt) {
                                has_invalid_unmasked_obs = true;
                            } else {
                                y_const_log[t] = lgamma(yt + 1.0);
                            }
                        }
                    }
                    DistFamily::Bernoulli | DistFamily::BernoulliLogit => {
                        for (t, &yt) in y_real.iter().enumerate() {
                            if is_missing.as_deref().is_some_and(|m| m[t]) {
                                continue;
                            }
                            if yt.abs() >= 1e-12 && (yt - 1.0).abs() >= 1e-12 {
                                has_invalid_unmasked_obs = true;
                            }
                        }
                    }
                    DistFamily::Exponential => {
                        for (t, &yt) in y_real.iter().enumerate() {
                            if is_missing.as_deref().is_some_and(|m| m[t]) {
                                continue;
                            }
                            if yt <= 0.0 {
                                has_invalid_unmasked_obs = true;
                            }
                        }
                    }
                    DistFamily::Gamma | DistFamily::LogNormal => {
                        y_ln = vec![0.0; time_len];
                        for t in 0..time_len {
                            if is_missing.as_deref().is_some_and(|m| m[t]) {
                                continue;
                            }
                            let yt = y_real[t];
                            if yt <= 0.0 {
                                has_invalid_unmasked_obs = true;
                            } else {
                                y_ln[t] = yt.ln();
                            }
                        }
                    }
                    DistFamily::Normal | DistFamily::StudentT => {}
                    _ => {
                        return Err(format!(
                            "unsupported Pass 3 HMM emission family `{}`",
                            family.as_str()
                        ));
                    }
                }
            }
        }

        let sweeps = transition_sweeps_general(state_count, time_len);
        (
            HmmEmission::General {
                family,
                params,
                vec_param,
                trials,
                y_real,
                y_int,
                y_const_log,
                y_ln,
                is_missing,
                has_invalid_unmasked_obs,
            },
            sweeps,
        )
    };

    Ok(HmmBlock {
        discrete_name: hmm.discrete_name.clone(),
        time_len,
        state_count,
        pi_offset,
        trans_offset,
        emission,
        sweeps,
    })
}

/// Reusable per-thread scratch buffers for zero-allocation steady-state
/// [`hmm_forward_val_grad`] evaluation across both the [`Bundle`] fast paths
/// and the tiny-`sd` log-space fallback.
#[derive(Debug, Default, Clone)]
pub(super) struct HmmScratch {
    args: Vec<f64>,
    adjoint: Vec<f64>,
    work: Vec<f64>,
    log_emit: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    state_buf: Vec<f64>,
    // Per-state hoisted constants & sufficient-statistic VJP accumulators (length `S`).
    c0: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    c3: Vec<f64>,
    acc0: Vec<f64>,
    acc1: Vec<f64>,
    acc2: Vec<f64>,
    // Per-state-vocab buffers for Categorical / CategoricalLogit (length `S * V`).
    vec_logp: Vec<f64>,
    vec_prob: Vec<f64>,
    vec_hit: Vec<f64>,
}

fn ensure_len(buf: &mut Vec<f64>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
}

/// Marginal log-likelihood of the observations. Adds its exact gradient to `g_theta`.
///
/// Steady-state evaluations with a warmed [`HmmScratch`] perform zero heap allocations.
pub(super) fn hmm_forward_val_grad(
    hmm: &HmmBlock,
    theta: &[f64],
    g_theta: &mut [f64],
    scratch: &mut HmmScratch,
) -> Result<f64, Outcome> {
    if hmm.time_len == 0 {
        return Ok(0.0);
    }
    match &hmm.emission {
        HmmEmission::NormalFast { mu, sigma, y } => {
            hmm_forward_val_grad_normal_fast(hmm, mu, sigma, y, theta, g_theta, scratch)
        }
        HmmEmission::General { .. } => hmm_forward_val_grad_general(hmm, theta, g_theta, scratch),
    }
}

#[allow(clippy::too_many_lines)]
fn hmm_forward_val_grad_normal_fast(
    hmm: &HmmBlock,
    mu_ref: &HmmParamRef,
    sigma_ref: &HmmParamRef,
    y: &[f64],
    theta: &[f64],
    g_theta: &mut [f64],
    scratch: &mut HmmScratch,
) -> Result<f64, Outcome> {
    let states = hmm.state_count;
    let Some(&y0) = y.first() else {
        return Ok(0.0);
    };

    // Layout for `Bundle`: `[initial (S), transitions (S*S), linear (S), weight (S), shift (S)]`.
    let emission = states * (1 + states);
    let n_args = emission + 3 * states;
    ensure_len(&mut scratch.args, n_args);
    let args = &mut scratch.args[..n_args];
    for s in 0..states {
        let prob = theta[hmm.pi_offset + s];
        if prob <= 0.0 || !prob.is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        args[s] = prob.ln();
    }
    for entry in 0..(states * states) {
        let prob = theta[hmm.trans_offset + entry];
        if prob <= 0.0 || !prob.is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        args[states + entry] = prob.ln();
    }
    let mut can_use_bundle = true;
    for s in 0..states {
        let mu = mu_ref.eval(theta, s);
        let sd = sigma_ref.eval(theta, s);
        if !mu.is_finite() || sd <= 0.0 || !sd.is_finite() || !(1.0 / sd).is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        if !(1.0 / (sd * sd)).is_finite() {
            can_use_bundle = false;
        }
    }
    if !can_use_bundle {
        return hmm_forward_val_grad_unscaled_sd(
            hmm, mu_ref, sigma_ref, y, theta, scratch, g_theta,
        );
    }

    let (linear, weight, shift) = (emission, emission + states, emission + 2 * states);
    for s in 0..states {
        let sd = sigma_ref.eval(theta, s);
        let lin = -HALF_LN_2PI - sd.ln();
        let sh = -mu_ref.eval(theta, s);
        args[linear + s] = lin;
        args[weight + s] = -0.5 / (sd * sd);
        args[shift + s] = sh;
        let z = (y0 + sh) / sd;
        args[s] += lin - 0.5 * z * z;
    }

    ensure_len(&mut scratch.adjoint, n_args);
    let adjoint = &mut scratch.adjoint[..n_args];
    adjoint.fill(0.0);
    let args = &scratch.args[..n_args];

    let log_z = if let Some(sweeps) = &hmm.sweeps {
        let n_work = sweeps.n_work();
        ensure_len(&mut scratch.work, n_work);
        let work = &mut scratch.work[..n_work];
        let mut out = [0.0];
        sweeps.forward(args, &mut out, work);
        if !out[0].is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        sweeps.vjp(args, work, &[1.0], adjoint);
        out[0]
    } else {
        let log_z = log_sum_exp(&args[..states]);
        if !log_z.is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        for (g, &alpha) in adjoint.iter_mut().zip(&args[..states]) {
            *g = (alpha - log_z).exp();
        }
        log_z
    };

    for s in 0..states {
        let initial = adjoint[s];
        g_theta[hmm.pi_offset + s] += initial / theta[hmm.pi_offset + s];
        let mu = mu_ref.eval(theta, s);
        let sd = sigma_ref.eval(theta, s);
        let z = (y0 - mu) / sd;
        let inv_sd2 = 1.0 / (sd * sd);
        let d_mu_0 = if z == 0.0 { 0.0 } else { initial * (z / sd) };
        mu_ref.add_grad(s, d_mu_0 - adjoint[shift + s], g_theta);
        let occupancy = initial + adjoint[linear + s];
        let z2_0 = initial * z * z;
        let d_sd = (z2_0 + adjoint[weight + s] * inv_sd2 - occupancy) / sd;
        sigma_ref.add_grad(s, d_sd, g_theta);
    }
    for (entry, &count) in adjoint[states..emission].iter().enumerate() {
        g_theta[hmm.trans_offset + entry] += count / theta[hmm.trans_offset + entry];
    }
    Ok(log_z)
}

/// Exact log-space forward-backward sweep using `z = (y[t] - mu[s]) / sd` directly without
/// squaring `sd`, avoiding `(-inf) * 0.0 = NaN` when `sd < ~1e-154` and `y[t] == mu[s]`.
#[allow(clippy::too_many_lines)]
fn hmm_forward_val_grad_unscaled_sd(
    hmm: &HmmBlock,
    mu_ref: &HmmParamRef,
    sigma_ref: &HmmParamRef,
    y: &[f64],
    theta: &[f64],
    scratch: &mut HmmScratch,
    g_theta: &mut [f64],
) -> Result<f64, Outcome> {
    let time_len = hmm.time_len;
    let states = hmm.state_count;
    let emission = states * (1 + states);
    let ts = time_len * states;
    let HmmScratch {
        args,
        log_emit,
        alpha,
        beta,
        state_buf,
        ..
    } = scratch;
    let log_pi = &args[..states];
    let log_trans = &args[states..emission];

    ensure_len(log_emit, ts);
    let log_emit = &mut log_emit[..ts];
    for (t, &yt) in y.iter().enumerate().take(time_len) {
        for s in 0..states {
            let mu = mu_ref.eval(theta, s);
            let sd = sigma_ref.eval(theta, s);
            let z = (yt - mu) / sd;
            log_emit[t * states + s] = -HALF_LN_2PI - sd.ln() - 0.5 * z * z;
        }
    }

    ensure_len(alpha, ts);
    let alpha = &mut alpha[..ts];
    alpha.fill(f64::NEG_INFINITY);
    for s in 0..states {
        alpha[s] = log_pi[s] + log_emit[s];
    }
    ensure_len(state_buf, states);
    let state_buf = &mut state_buf[..states];
    for t in 1..time_len {
        for next in 0..states {
            for prev in 0..states {
                state_buf[prev] = alpha[(t - 1) * states + prev] + log_trans[prev * states + next];
            }
            alpha[t * states + next] = log_sum_exp(state_buf) + log_emit[t * states + next];
        }
    }
    let log_z = log_sum_exp(&alpha[(time_len - 1) * states..time_len * states]);
    if !log_z.is_finite() {
        return Err(Outcome::OutsideSupport);
    }

    ensure_len(beta, ts);
    let beta = &mut beta[..ts];
    beta.fill(0.0);
    for t in (0..time_len.saturating_sub(1)).rev() {
        for prev in 0..states {
            for next in 0..states {
                state_buf[next] = log_trans[prev * states + next]
                    + log_emit[(t + 1) * states + next]
                    + beta[(t + 1) * states + next];
            }
            beta[t * states + prev] = log_sum_exp(state_buf);
        }
    }

    for s in 0..states {
        let gamma0 = (alpha[s] + beta[s] - log_z).exp();
        g_theta[hmm.pi_offset + s] += gamma0 / theta[hmm.pi_offset + s];
    }
    for t in 0..time_len.saturating_sub(1) {
        for prev in 0..states {
            for next in 0..states {
                let xi = (alpha[t * states + prev]
                    + log_trans[prev * states + next]
                    + log_emit[(t + 1) * states + next]
                    + beta[(t + 1) * states + next]
                    - log_z)
                    .exp();
                g_theta[hmm.trans_offset + prev * states + next] +=
                    xi / theta[hmm.trans_offset + prev * states + next];
            }
        }
    }
    for (t, &yt) in y.iter().enumerate().take(time_len) {
        for s in 0..states {
            let gamma = (alpha[t * states + s] + beta[t * states + s] - log_z).exp();
            if gamma == 0.0 {
                continue;
            }
            let mu = mu_ref.eval(theta, s);
            let sd = sigma_ref.eval(theta, s);
            let z = (yt - mu) / sd;
            if z != 0.0 {
                mu_ref.add_grad(s, gamma * (z / sd), g_theta);
            }
            sigma_ref.add_grad(s, gamma * (z * z - 1.0) / sd, g_theta);
        }
    }
    Ok(log_z)
}

/// Zero-allocation forward + exact reverse-mode VJP for all general/non-Normal and
/// `| mi(mask)`-masked HMM emissions via [`Bundle`] (`emissions: None`).
#[allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]
fn hmm_forward_val_grad_general(
    hmm: &HmmBlock,
    theta: &[f64],
    g_theta: &mut [f64],
    scratch: &mut HmmScratch,
) -> Result<f64, Outcome> {
    let HmmEmission::General {
        family,
        params,
        vec_param,
        trials,
        y_real,
        y_int,
        y_const_log,
        y_ln,
        is_missing,
        has_invalid_unmasked_obs,
    } = &hmm.emission
    else {
        unreachable!("hmm_forward_val_grad_general called on NormalFast");
    };

    if *has_invalid_unmasked_obs {
        return Err(Outcome::OutsideSupport);
    }

    let time_len = hmm.time_len;
    let states = hmm.state_count;
    let emission_off = states * (1 + states);
    let n_args = emission_off + time_len.saturating_sub(1) * states;

    ensure_len(&mut scratch.args, n_args);
    ensure_len(&mut scratch.c0, states);
    ensure_len(&mut scratch.c1, states);
    ensure_len(&mut scratch.c2, states);
    ensure_len(&mut scratch.c3, states);

    // 1. Validate and load `log_pi` and `log_trans`.
    {
        let args = &mut scratch.args[..n_args];
        for s in 0..states {
            let prob = theta[hmm.pi_offset + s];
            if prob <= 0.0 || !prob.is_finite() {
                return Err(Outcome::OutsideSupport);
            }
            args[s] = prob.ln();
        }
        for entry in 0..(states * states) {
            let prob = theta[hmm.trans_offset + entry];
            if prob <= 0.0 || !prob.is_finite() {
                return Err(Outcome::OutsideSupport);
            }
            args[states + entry] = prob.ln();
        }
    }

    // 2. Validate emission parameters, hoist O(S) / O(S*V) constants, and populate `emit_logp[t, s]`.
    let mask = is_missing.as_deref();
    let is_miss = |t: usize| mask.is_some_and(|m| m[t]);

    {
        let args = &mut scratch.args[..n_args];
        let c0 = &mut scratch.c0[..states];
        let c1 = &mut scratch.c1[..states];
        let c2 = &mut scratch.c2[..states];
        let c3 = &mut scratch.c3[..states];

        // Helper closure writing `emit_logp[t, s]` into the Bundle arg layout.
        let write_emit = |args: &mut [f64], t: usize, s: usize, lp: f64| {
            if t == 0 {
                args[s] += lp;
            } else {
                args[emission_off + (t - 1) * states + s] = lp;
            }
        };

        match *family {
            DistFamily::Poisson => {
                for s in 0..states {
                    let lam = params[0].eval(theta, s);
                    if lam <= 0.0 || !lam.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = lam;
                    c1[s] = lam.ln();
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    let lg = y_const_log[t];
                    for s in 0..states {
                        write_emit(args, t, s, yt * c1[s] - c0[s] - lg);
                    }
                }
            }
            DistFamily::PoissonLog => {
                for s in 0..states {
                    let eta = params[0].eval(theta, s);
                    if !eta.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = eta;
                    c1[s] = eta.exp();
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    let lg = y_const_log[t];
                    for s in 0..states {
                        let lp = yt * c0[s] - c1[s] - lg;
                        write_emit(args, t, s, lp);
                    }
                }
            }
            DistFamily::Categorical => {
                let vp = vec_param.as_ref().expect("categorical vec_param");
                let v_len = vp.event_len();
                ensure_len(&mut scratch.vec_logp, states * v_len);
                let vec_logp = &mut scratch.vec_logp[..states * v_len];
                for s in 0..states {
                    let row = vp.row(theta, s);
                    let mut sum = 0.0;
                    for (v, &p) in row.iter().enumerate() {
                        if p <= 0.0 || !p.is_finite() {
                            return Err(Outcome::OutsideSupport);
                        }
                        sum += p;
                        vec_logp[s * v_len + v] = p.ln();
                    }
                    if (sum - 1.0).abs() > 1e-6 {
                        return Err(Outcome::OutsideSupport);
                    }
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    let k = y_int[t] as usize;
                    for s in 0..states {
                        write_emit(args, t, s, vec_logp[s * v_len + k]);
                    }
                }
            }
            DistFamily::CategoricalLogit => {
                let vp = vec_param.as_ref().expect("categorical_logit vec_param");
                let v_len = vp.event_len();
                ensure_len(&mut scratch.vec_logp, states * v_len);
                ensure_len(&mut scratch.vec_prob, states * v_len);
                let vec_logp = &mut scratch.vec_logp[..states * v_len];
                let vec_prob = &mut scratch.vec_prob[..states * v_len];
                for s in 0..states {
                    let row = vp.row(theta, s);
                    if row.iter().any(|&v| !v.is_finite()) {
                        return Err(Outcome::OutsideSupport);
                    }
                    let lse = log_sum_exp(row);
                    if !lse.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    for (v, &logit) in row.iter().enumerate() {
                        let lp = logit - lse;
                        vec_logp[s * v_len + v] = lp;
                        vec_prob[s * v_len + v] = lp.exp();
                    }
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    let k = y_int[t] as usize;
                    for s in 0..states {
                        write_emit(args, t, s, vec_logp[s * v_len + k]);
                    }
                }
            }
            DistFamily::Bernoulli => {
                for s in 0..states {
                    let p = params[0].eval(theta, s);
                    if p <= 0.0 || p >= 1.0 || !p.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = p;
                    c1[s] = p.ln();
                    c2[s] = (-p).ln_1p();
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let is_one = (y_real[t] - 1.0).abs() < 1e-12;
                    for s in 0..states {
                        write_emit(args, t, s, if is_one { c1[s] } else { c2[s] });
                    }
                }
            }
            DistFamily::BernoulliLogit => {
                for s in 0..states {
                    let eta = params[0].eval(theta, s);
                    if !eta.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = sigmoid(eta);
                    c1[s] = -softplus(-eta);
                    c2[s] = -softplus(eta);
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let is_one = (y_real[t] - 1.0).abs() < 1e-12;
                    for s in 0..states {
                        write_emit(args, t, s, if is_one { c1[s] } else { c2[s] });
                    }
                }
            }
            DistFamily::Binomial => {
                let tr = trials.as_ref().expect("binomial trials");
                for s in 0..states {
                    let p = params[0].eval(theta, s);
                    if p <= 0.0 || p >= 1.0 || !p.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = p;
                    c1[s] = p.ln();
                    c2[s] = (-p).ln_1p();
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    let nmy = tr.eval(t) - yt;
                    let comb = y_const_log[t];
                    for s in 0..states {
                        write_emit(args, t, s, comb + yt * c1[s] + nmy * c2[s]);
                    }
                }
            }
            DistFamily::BinomialLogit => {
                let tr = trials.as_ref().expect("binomial_logit trials");
                for s in 0..states {
                    let eta = params[0].eval(theta, s);
                    if !eta.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = sigmoid(eta);
                    c1[s] = -softplus(-eta);
                    c2[s] = -softplus(eta);
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    let nmy = tr.eval(t) - yt;
                    let comb = y_const_log[t];
                    for s in 0..states {
                        write_emit(args, t, s, comb + yt * c1[s] + nmy * c2[s]);
                    }
                }
            }
            DistFamily::Exponential => {
                for s in 0..states {
                    let rate = params[0].eval(theta, s);
                    if rate <= 0.0 || !rate.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = rate;
                    c1[s] = rate.ln();
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    for s in 0..states {
                        write_emit(args, t, s, c1[s] - c0[s] * yt);
                    }
                }
            }
            DistFamily::Gamma => {
                let need_digamma = params[0].is_state();
                for s in 0..states {
                    let a = params[0].eval(theta, s);
                    let b = params[1].eval(theta, s);
                    if a <= 0.0 || b <= 0.0 || !a.is_finite() || !b.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    let lb = b.ln();
                    c0[s] = a;
                    c1[s] = b;
                    c2[s] = a * lb - lgamma(a);
                    c3[s] = if need_digamma { lb - digamma(a) } else { 0.0 };
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    let lyt = y_ln[t];
                    for s in 0..states {
                        write_emit(args, t, s, c2[s] + (c0[s] - 1.0) * lyt - c1[s] * yt);
                    }
                }
            }
            DistFamily::Normal | DistFamily::LogNormal => {
                let is_ln = *family == DistFamily::LogNormal;
                for s in 0..states {
                    let mu = params[0].eval(theta, s);
                    let sd = params[1].eval(theta, s);
                    if !mu.is_finite() || sd <= 0.0 || !sd.is_finite() || !(1.0 / sd).is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = mu;
                    c1[s] = sd;
                    c2[s] = -HALF_LN_2PI - sd.ln();
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let val = if is_ln { y_ln[t] } else { y_real[t] };
                    let jac = if is_ln { -val } else { 0.0 };
                    for s in 0..states {
                        let z = (val - c0[s]) / c1[s];
                        write_emit(args, t, s, jac + c2[s] - 0.5 * z * z);
                    }
                }
            }
            DistFamily::StudentT => {
                let need_dof_grad = params[0].is_state();
                for s in 0..states {
                    let nu = params[0].eval(theta, s);
                    let mu = params[1].eval(theta, s);
                    let sd = params[2].eval(theta, s);
                    if nu <= 0.0
                        || sd <= 0.0
                        || !nu.is_finite()
                        || !mu.is_finite()
                        || !sd.is_finite()
                    {
                        return Err(Outcome::OutsideSupport);
                    }
                    let half_p1 = f64::midpoint(nu, 1.0);
                    c0[s] = nu;
                    c1[s] = mu;
                    c2[s] = sd;
                    c3[s] = lgamma(half_p1)
                        - lgamma(0.5 * nu)
                        - f64::midpoint(nu.ln(), LN_PI)
                        - sd.ln();
                    if need_dof_grad {
                        // Stash `digamma((nu+1)/2) - digamma(nu/2)` in `state_buf[s]`.
                        ensure_len(&mut scratch.state_buf, states);
                        scratch.state_buf[s] = digamma(half_p1) - digamma(0.5 * nu);
                    }
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    for s in 0..states {
                        let nu = c0[s];
                        let z = (yt - c1[s]) / c2[s];
                        let half_p1 = f64::midpoint(nu, 1.0);
                        write_emit(args, t, s, c3[s] - half_p1 * log1p_sq_div(z, nu));
                    }
                }
            }
            DistFamily::NegBinomial2 => {
                for s in 0..states {
                    let mu = params[0].eval(theta, s);
                    let phi = params[1].eval(theta, s);
                    if mu <= 0.0 || phi <= 0.0 || !mu.is_finite() || !phi.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = mu;
                    c1[s] = phi;
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    let lg = y_const_log[t];
                    for s in 0..states {
                        write_emit(args, t, s, nb2_logp(yt, lg, c0[s], c1[s]));
                    }
                }
            }
            DistFamily::NegBinomial2Log => {
                for s in 0..states {
                    let eta = params[0].eval(theta, s);
                    let phi = params[1].eval(theta, s);
                    if !eta.is_finite() || phi <= 0.0 || !phi.is_finite() {
                        return Err(Outcome::OutsideSupport);
                    }
                    c0[s] = eta;
                    c1[s] = phi;
                }
                for t in 0..time_len {
                    if is_miss(t) {
                        if t > 0 {
                            args[emission_off + (t - 1) * states..emission_off + t * states]
                                .fill(0.0);
                        }
                        continue;
                    }
                    let yt = y_real[t];
                    let lg = y_const_log[t];
                    for s in 0..states {
                        write_emit(args, t, s, nb2_log_logp(yt, lg, c0[s], c1[s]));
                    }
                }
            }
            _ => return Err(Outcome::OutsideSupport),
        }
    }

    // 3. Forward sweep + exact VJP via `Bundle` (or T = 1 closed form), preserving #345 guards.
    ensure_len(&mut scratch.adjoint, n_args);
    let adjoint = &mut scratch.adjoint[..n_args];
    adjoint.fill(0.0);
    let args = &scratch.args[..n_args];

    let log_z = if let Some(sweeps) = &hmm.sweeps {
        let n_work = sweeps.n_work();
        ensure_len(&mut scratch.work, n_work);
        let work = &mut scratch.work[..n_work];
        let mut out = [0.0];
        sweeps.forward(args, &mut out, work);
        if !out[0].is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        sweeps.vjp(args, work, &[1.0], adjoint);
        out[0]
    } else {
        let log_z = log_sum_exp(&args[..states]);
        if !log_z.is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        for (g, &alpha) in adjoint.iter_mut().zip(&args[..states]) {
            *g = (alpha - log_z).exp();
        }
        log_z
    };

    // 4. Accumulate exact gradients for `pi` and `trans`.
    for s in 0..states {
        g_theta[hmm.pi_offset + s] += adjoint[s] / theta[hmm.pi_offset + s];
    }
    if time_len > 1 {
        for (entry, &count) in adjoint[states..emission_off].iter().enumerate() {
            g_theta[hmm.trans_offset + entry] += count / theta[hmm.trans_offset + entry];
        }
    }

    // 5. Backpropagate exact emission adjoints `gamma[t, s]` into `g_theta`.
    let gamma_at = |adj: &[f64], t: usize, s: usize| -> f64 {
        if t == 0 {
            adj[s]
        } else {
            adj[emission_off + (t - 1) * states + s]
        }
    };

    ensure_len(&mut scratch.acc0, states);
    ensure_len(&mut scratch.acc1, states);
    ensure_len(&mut scratch.acc2, states);
    let adjoint = &scratch.adjoint[..n_args];
    let c0 = &scratch.c0[..states];
    let c1 = &scratch.c1[..states];
    let c2 = &scratch.c2[..states];
    let c3 = &scratch.c3[..states];
    let acc0 = &mut scratch.acc0[..states];
    let acc1 = &mut scratch.acc1[..states];
    let acc2 = &mut scratch.acc2[..states];

    match *family {
        DistFamily::Poisson => {
            acc0.fill(0.0);
            acc1.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc0[s] += g;
                    acc1[s] += g * yt;
                }
            }
            for s in 0..states {
                if acc0[s] == 0.0 {
                    continue;
                }
                params[0].add_grad(s, acc1[s] / c0[s] - acc0[s], g_theta);
            }
        }
        DistFamily::PoissonLog => {
            acc0.fill(0.0);
            acc1.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc0[s] += g;
                    acc1[s] += g * yt;
                }
            }
            for s in 0..states {
                if acc0[s] == 0.0 {
                    continue;
                }
                params[0].add_grad(s, acc1[s] - acc0[s] * c1[s], g_theta);
            }
        }
        DistFamily::Categorical => {
            let vp = vec_param.as_ref().expect("categorical vec_param");
            let v_len = vp.event_len();
            ensure_len(&mut scratch.vec_hit, states * v_len);
            let vec_hit = &mut scratch.vec_hit[..states * v_len];
            vec_hit.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let k = y_int[t] as usize;
                for s in 0..states {
                    vec_hit[s * v_len + k] += gamma_at(adjoint, t, s);
                }
            }
            for s in 0..states {
                let row = vp.row(theta, s);
                for (v, &p) in row.iter().enumerate() {
                    let hit = vec_hit[s * v_len + v];
                    if hit != 0.0 {
                        vp.add_grad(s, v, hit / p, g_theta);
                    }
                }
            }
        }
        DistFamily::CategoricalLogit => {
            let vp = vec_param.as_ref().expect("categorical_logit vec_param");
            let v_len = vp.event_len();
            ensure_len(&mut scratch.vec_hit, states * v_len);
            let vec_hit = &mut scratch.vec_hit[..states * v_len];
            let vec_prob = &scratch.vec_prob[..states * v_len];
            acc0.fill(0.0);
            vec_hit.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let k = y_int[t] as usize;
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc0[s] += g;
                    vec_hit[s * v_len + k] += g;
                }
            }
            for s in 0..states {
                let occ = acc0[s];
                if occ == 0.0 {
                    continue;
                }
                for v in 0..v_len {
                    let grad = vec_hit[s * v_len + v] - occ * vec_prob[s * v_len + v];
                    vp.add_grad(s, v, grad, g_theta);
                }
            }
        }
        DistFamily::Bernoulli => {
            acc0.fill(0.0);
            acc1.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let is_one = (y_real[t] - 1.0).abs() < 1e-12;
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    if is_one {
                        acc1[s] += g;
                    } else {
                        acc0[s] += g;
                    }
                }
            }
            for s in 0..states {
                let p = c0[s];
                params[0].add_grad(s, acc1[s] / p - acc0[s] / (1.0 - p), g_theta);
            }
        }
        DistFamily::BernoulliLogit => {
            acc0.fill(0.0);
            acc1.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc0[s] += g;
                    acc1[s] += g * yt;
                }
            }
            for s in 0..states {
                params[0].add_grad(s, acc1[s] - acc0[s] * c0[s], g_theta);
            }
        }
        DistFamily::Binomial => {
            let tr = trials.as_ref().expect("binomial trials");
            acc0.fill(0.0);
            acc1.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                let nmy = tr.eval(t) - yt;
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc1[s] += g * yt;
                    acc0[s] += g * nmy;
                }
            }
            for s in 0..states {
                let p = c0[s];
                params[0].add_grad(s, acc1[s] / p - acc0[s] / (1.0 - p), g_theta);
            }
        }
        DistFamily::BinomialLogit => {
            let tr = trials.as_ref().expect("binomial_logit trials");
            acc0.fill(0.0);
            acc1.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                let nt = tr.eval(t);
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc1[s] += g * yt;
                    acc0[s] += g * nt;
                }
            }
            for s in 0..states {
                params[0].add_grad(s, acc1[s] - acc0[s] * c0[s], g_theta);
            }
        }
        DistFamily::Exponential => {
            acc0.fill(0.0);
            acc1.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc0[s] += g;
                    acc1[s] += g * yt;
                }
            }
            for s in 0..states {
                params[0].add_grad(s, acc0[s] / c0[s] - acc1[s], g_theta);
            }
        }
        DistFamily::Gamma => {
            acc0.fill(0.0);
            acc1.fill(0.0);
            acc2.fill(0.0);
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                let lyt = y_ln[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    acc0[s] += g;
                    acc1[s] += g * yt;
                    acc2[s] += g * lyt;
                }
            }
            for s in 0..states {
                if acc0[s] == 0.0 {
                    continue;
                }
                params[0].add_grad(s, acc0[s] * c3[s] + acc2[s], g_theta);
                params[1].add_grad(s, acc0[s] * (c0[s] / c1[s]) - acc1[s], g_theta);
            }
        }
        DistFamily::Normal | DistFamily::LogNormal => {
            let is_ln = *family == DistFamily::LogNormal;
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let val = if is_ln { y_ln[t] } else { y_real[t] };
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    if g == 0.0 {
                        continue;
                    }
                    let z = (val - c0[s]) / c1[s];
                    if z != 0.0 {
                        params[0].add_grad(s, g * (z / c1[s]), g_theta);
                    }
                    params[1].add_grad(s, g * (z * z - 1.0) / c1[s], g_theta);
                }
            }
        }
        DistFamily::StudentT => {
            let need_dof = params[0].is_state();
            let d_norm_buf = &scratch.state_buf;
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    if g == 0.0 {
                        continue;
                    }
                    let (nu, mu, sd) = (c0[s], c1[s], c2[s]);
                    let z = (yt - mu) / sd;
                    let s_nu = nu.sqrt();
                    let (d_mu, d_sd, d_kernel_ratio) = if z.abs() > 1e50 * s_nu {
                        let ratio_t = s_nu / z.abs();
                        let denom = 1.0 + ratio_t * ratio_t;
                        let inv_z = 1.0 / z.abs();
                        let ratio = (1.0 - inv_z * inv_z) / denom;
                        (((nu + 1.0) / denom) / z / sd, (nu * ratio) / sd, ratio)
                    } else {
                        let r = z / s_nu;
                        let r2 = r * r;
                        let denom = 1.0 + r2;
                        let inv_denom = 1.0 / denom;
                        let r2_over_denom = r2 * inv_denom;
                        (
                            (((nu + 1.0) / s_nu) * (r * inv_denom)) / sd,
                            (nu * r2_over_denom - inv_denom) / sd,
                            r2_over_denom - inv_denom / nu,
                        )
                    };
                    if need_dof {
                        let log_kernel = log1p_sq_div(z, nu);
                        let d_dof = f64::midpoint(d_norm_buf[s], d_kernel_ratio - log_kernel);
                        params[0].add_grad(s, g * d_dof, g_theta);
                    }
                    params[1].add_grad(s, g * d_mu, g_theta);
                    params[2].add_grad(s, g * d_sd, g_theta);
                }
            }
        }
        DistFamily::NegBinomial2 => {
            let need_phi = params[1].is_state();
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    if g == 0.0 {
                        continue;
                    }
                    let (d_mu, d_phi) = nb2_grad(yt, c0[s], c1[s], need_phi);
                    params[0].add_grad(s, g * d_mu, g_theta);
                    if need_phi {
                        params[1].add_grad(s, g * d_phi, g_theta);
                    }
                }
            }
        }
        DistFamily::NegBinomial2Log => {
            let need_phi = params[1].is_state();
            for t in 0..time_len {
                if is_miss(t) {
                    continue;
                }
                let yt = y_real[t];
                for s in 0..states {
                    let g = gamma_at(adjoint, t, s);
                    if g == 0.0 {
                        continue;
                    }
                    let (d_eta, d_phi) = nb2_log_grad(yt, c0[s], c1[s], need_phi);
                    params[0].add_grad(s, g * d_eta, g_theta);
                    if need_phi {
                        params[1].add_grad(s, g * d_phi, g_theta);
                    }
                }
            }
        }
        _ => {}
    }

    Ok(log_z)
}

/// Evaluates the exact emission log-density table `log_emit[t * states + s]` for FFBS.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn eval_emission_log_table(hmm: &HmmBlock, theta: &[f64]) -> Result<Vec<f64>, String> {
    let time_len = hmm.time_len;
    let states = hmm.state_count;
    let mut log_emit = vec![0.0_f64; time_len * states];
    match &hmm.emission {
        HmmEmission::NormalFast { mu, sigma, y } => {
            for s in 0..states {
                let sd = sigma.eval(theta, s);
                let m = mu.eval(theta, s);
                if !m.is_finite() || sd <= 0.0 || !sd.is_finite() || !(1.0 / sd).is_finite() {
                    return Err("HMM Normal parameters outside support during FFBS".to_owned());
                }
            }
            for (t, &yt) in y.iter().enumerate().take(time_len) {
                for s in 0..states {
                    let m = mu.eval(theta, s);
                    let sd = sigma.eval(theta, s);
                    let z = (yt - m) / sd;
                    log_emit[t * states + s] = -HALF_LN_2PI - sd.ln() - 0.5 * z * z;
                }
            }
        }
        HmmEmission::General {
            family,
            params,
            vec_param,
            trials,
            y_real,
            y_int,
            y_const_log,
            y_ln,
            is_missing,
            has_invalid_unmasked_obs,
        } => {
            if *has_invalid_unmasked_obs {
                return Err("HMM observations lie outside support during FFBS".to_owned());
            }
            let mask = is_missing.as_deref();
            let is_miss = |t: usize| mask.is_some_and(|m| m[t]);
            match *family {
                DistFamily::Poisson => {
                    for s in 0..states {
                        let lam = params[0].eval(theta, s);
                        if lam <= 0.0 || !lam.is_finite() {
                            return Err("Poisson HMM rate outside support during FFBS".to_owned());
                        }
                        let log_lam = lam.ln();
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] =
                                    y_real[t] * log_lam - lam - y_const_log[t];
                            }
                        }
                    }
                }
                DistFamily::PoissonLog => {
                    for s in 0..states {
                        let eta = params[0].eval(theta, s);
                        if !eta.is_finite() {
                            return Err("PoissonLog HMM log_rate non-finite during FFBS".to_owned());
                        }
                        let exp_eta = eta.exp();
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] =
                                    y_real[t] * eta - exp_eta - y_const_log[t];
                            }
                        }
                    }
                }
                DistFamily::Categorical => {
                    let vp = vec_param.as_ref().expect("categorical vec_param");
                    for s in 0..states {
                        let row = vp.row(theta, s);
                        let sum: f64 = row.iter().sum();
                        if row.iter().any(|&p| p <= 0.0 || !p.is_finite())
                            || (sum - 1.0).abs() > 1e-6
                        {
                            return Err(
                                "Categorical HMM probs outside simplex during FFBS".to_owned()
                            );
                        }
                        for t in 0..time_len {
                            if !is_miss(t) {
                                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                                let k = y_int[t] as usize;
                                log_emit[t * states + s] = row[k].ln();
                            }
                        }
                    }
                }
                DistFamily::CategoricalLogit => {
                    let vp = vec_param.as_ref().expect("categorical_logit vec_param");
                    for s in 0..states {
                        let row = vp.row(theta, s);
                        if row.iter().any(|&v| !v.is_finite()) {
                            return Err(
                                "CategoricalLogit HMM logits non-finite during FFBS".to_owned()
                            );
                        }
                        let lse = log_sum_exp(row);
                        if !lse.is_finite() {
                            return Err(
                                "CategoricalLogit HMM lse non-finite during FFBS".to_owned()
                            );
                        }
                        for t in 0..time_len {
                            if !is_miss(t) {
                                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                                let k = y_int[t] as usize;
                                log_emit[t * states + s] = row[k] - lse;
                            }
                        }
                    }
                }
                DistFamily::Bernoulli => {
                    for s in 0..states {
                        let p = params[0].eval(theta, s);
                        if p <= 0.0 || p >= 1.0 || !p.is_finite() {
                            return Err("Bernoulli HMM p outside (0, 1) during FFBS".to_owned());
                        }
                        let lp1 = p.ln();
                        let lp0 = (-p).ln_1p();
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] = if (y_real[t] - 1.0).abs() < 1e-12 {
                                    lp1
                                } else {
                                    lp0
                                };
                            }
                        }
                    }
                }
                DistFamily::BernoulliLogit => {
                    for s in 0..states {
                        let eta = params[0].eval(theta, s);
                        if !eta.is_finite() {
                            return Err("BernoulliLogit HMM eta non-finite during FFBS".to_owned());
                        }
                        let lp1 = -softplus(-eta);
                        let lp0 = -softplus(eta);
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] = if (y_real[t] - 1.0).abs() < 1e-12 {
                                    lp1
                                } else {
                                    lp0
                                };
                            }
                        }
                    }
                }
                DistFamily::Binomial => {
                    let tr = trials.as_ref().expect("binomial trials");
                    for s in 0..states {
                        let p = params[0].eval(theta, s);
                        if p <= 0.0 || p >= 1.0 || !p.is_finite() {
                            return Err("Binomial HMM p outside (0, 1) during FFBS".to_owned());
                        }
                        let lp1 = p.ln();
                        let lp0 = (-p).ln_1p();
                        for t in 0..time_len {
                            if !is_miss(t) {
                                let yt = y_real[t];
                                let nmy = tr.eval(t) - yt;
                                log_emit[t * states + s] = y_const_log[t] + yt * lp1 + nmy * lp0;
                            }
                        }
                    }
                }
                DistFamily::BinomialLogit => {
                    let tr = trials.as_ref().expect("binomial_logit trials");
                    for s in 0..states {
                        let eta = params[0].eval(theta, s);
                        if !eta.is_finite() {
                            return Err("BinomialLogit HMM eta non-finite during FFBS".to_owned());
                        }
                        let lp1 = -softplus(-eta);
                        let lp0 = -softplus(eta);
                        for t in 0..time_len {
                            if !is_miss(t) {
                                let yt = y_real[t];
                                let nmy = tr.eval(t) - yt;
                                log_emit[t * states + s] = y_const_log[t] + yt * lp1 + nmy * lp0;
                            }
                        }
                    }
                }
                DistFamily::Exponential => {
                    for s in 0..states {
                        let rate = params[0].eval(theta, s);
                        if rate <= 0.0 || !rate.is_finite() {
                            return Err(
                                "Exponential HMM rate outside support during FFBS".to_owned()
                            );
                        }
                        let log_r = rate.ln();
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] = log_r - rate * y_real[t];
                            }
                        }
                    }
                }
                DistFamily::Gamma => {
                    for s in 0..states {
                        let a = params[0].eval(theta, s);
                        let b = params[1].eval(theta, s);
                        if a <= 0.0 || b <= 0.0 || !a.is_finite() || !b.is_finite() {
                            return Err("Gamma HMM params outside support during FFBS".to_owned());
                        }
                        let norm = a * b.ln() - lgamma(a);
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] =
                                    norm + (a - 1.0) * y_ln[t] - b * y_real[t];
                            }
                        }
                    }
                }
                DistFamily::Normal | DistFamily::LogNormal => {
                    let is_ln = *family == DistFamily::LogNormal;
                    for s in 0..states {
                        let mu = params[0].eval(theta, s);
                        let sd = params[1].eval(theta, s);
                        if !mu.is_finite()
                            || sd <= 0.0
                            || !sd.is_finite()
                            || !(1.0 / sd).is_finite()
                        {
                            return Err("Normal/LogNormal HMM params outside support during FFBS"
                                .to_owned());
                        }
                        let norm = -HALF_LN_2PI - sd.ln();
                        for t in 0..time_len {
                            if !is_miss(t) {
                                let val = if is_ln { y_ln[t] } else { y_real[t] };
                                let jac = if is_ln { -val } else { 0.0 };
                                let z = (val - mu) / sd;
                                log_emit[t * states + s] = jac + norm - 0.5 * z * z;
                            }
                        }
                    }
                }
                DistFamily::StudentT => {
                    for s in 0..states {
                        let nu = params[0].eval(theta, s);
                        let mu = params[1].eval(theta, s);
                        let sd = params[2].eval(theta, s);
                        if nu <= 0.0
                            || sd <= 0.0
                            || !nu.is_finite()
                            || !mu.is_finite()
                            || !sd.is_finite()
                        {
                            return Err(
                                "StudentT HMM params outside support during FFBS".to_owned()
                            );
                        }
                        let half_p1 = f64::midpoint(nu, 1.0);
                        let norm = lgamma(half_p1)
                            - lgamma(0.5 * nu)
                            - f64::midpoint(nu.ln(), LN_PI)
                            - sd.ln();
                        for t in 0..time_len {
                            if !is_miss(t) {
                                let z = (y_real[t] - mu) / sd;
                                log_emit[t * states + s] = norm - half_p1 * log1p_sq_div(z, nu);
                            }
                        }
                    }
                }
                DistFamily::NegBinomial2 => {
                    for s in 0..states {
                        let mu = params[0].eval(theta, s);
                        let phi = params[1].eval(theta, s);
                        if mu <= 0.0 || phi <= 0.0 || !mu.is_finite() || !phi.is_finite() {
                            return Err(
                                "NegBinomial2 HMM params outside support during FFBS".to_owned()
                            );
                        }
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] =
                                    nb2_logp(y_real[t], y_const_log[t], mu, phi);
                            }
                        }
                    }
                }
                DistFamily::NegBinomial2Log => {
                    for s in 0..states {
                        let eta = params[0].eval(theta, s);
                        let phi = params[1].eval(theta, s);
                        if !eta.is_finite() || phi <= 0.0 || !phi.is_finite() {
                            return Err(
                                "NegBinomial2Log HMM params outside support during FFBS".to_owned()
                            );
                        }
                        for t in 0..time_len {
                            if !is_miss(t) {
                                log_emit[t * states + s] =
                                    nb2_log_logp(y_real[t], y_const_log[t], eta, phi);
                            }
                        }
                    }
                }
                _ => {
                    return Err(format!(
                        "unsupported HMM emission family `{}` during FFBS",
                        family.as_str()
                    ));
                }
            }
        }
    }
    Ok(log_emit)
}

fn validate_hmm_pi_trans(hmm: &HmmBlock, theta: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let states = hmm.state_count;
    let mut log_pi = Vec::with_capacity(states);
    for state_idx in 0..states {
        let prob = theta[hmm.pi_offset + state_idx];
        if prob <= 0.0 || !prob.is_finite() {
            return None;
        }
        log_pi.push(prob.ln());
    }
    let mut log_trans = Vec::with_capacity(states * states);
    for entry in 0..(states * states) {
        let prob = theta[hmm.trans_offset + entry];
        if prob <= 0.0 || !prob.is_finite() {
            return None;
        }
        log_trans.push(prob.ln());
    }
    Some((log_pi, log_trans))
}

fn sample_categorical_log_probs(log_probs: &[f64], rng: &mut Substream) -> Result<usize, String> {
    if log_probs.is_empty() {
        return Err("cannot sample HMM state from empty log-weights".to_owned());
    }
    if log_probs.iter().any(|lp| lp.is_nan()) {
        return Err("non-finite NaN log-weight during HMM FFBS sampling".to_owned());
    }
    let max_lp = log_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_lp.is_finite() {
        return Err("all HMM FFBS log-weights are non-finite (zero posterior support)".to_owned());
    }
    let weights: Vec<f64> = log_probs
        .iter()
        .map(|&lp| {
            if lp.is_finite() {
                (lp - max_lp).exp()
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err("HMM FFBS weights failed to normalize".to_owned());
    }
    let target = rng.uniform_f64() * total;
    let mut cdf = 0.0;
    let mut last_positive = None;
    for (idx, &wt) in weights.iter().enumerate() {
        if wt <= 0.0 {
            continue;
        }
        last_positive = Some(idx);
        cdf += wt;
        if target < cdf {
            return Ok(idx);
        }
    }
    last_positive.ok_or_else(|| "HMM FFBS weights had no positive entry".to_owned())
}

/// Forward filtering, backward sampling.
///
/// [`Bundle`] keeps its filtered probabilities to itself, and which recursion it uses depends on
/// the weights and the CPU. A path must depend on `theta` and the seed alone, so this filters on
/// logarithms, one uniform per step from the last to the first.
pub(super) fn ffbs_sample(
    hmm: &HmmBlock,
    theta: &[f64],
    rng: &mut Substream,
) -> Result<Vec<usize>, String> {
    let mut alpha_buf = Vec::new();
    let mut scratch = Vec::new();
    let mut path = Vec::new();
    ffbs_sample_with_scratch(hmm, theta, rng, &mut alpha_buf, &mut scratch, &mut path)?;
    Ok(path)
}

pub(super) fn ffbs_sample_with_scratch(
    hmm: &HmmBlock,
    theta: &[f64],
    rng: &mut Substream,
    alpha_buf: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
    path: &mut Vec<usize>,
) -> Result<(), String> {
    let time_len = hmm.time_len;
    let states = hmm.state_count;
    path.clear();
    if time_len == 0 {
        return Ok(());
    }
    let (log_pi, log_trans) = validate_hmm_pi_trans(hmm, theta)
        .ok_or_else(|| "HMM parameters lie outside support during FFBS".to_owned())?;
    let log_emit = eval_emission_log_table(hmm, theta)?;

    alpha_buf.clear();
    alpha_buf.resize(time_len * states, f64::NEG_INFINITY);
    scratch.clear();
    scratch.resize(states, 0.0_f64);

    for state_idx in 0..states {
        alpha_buf[state_idx] = log_pi[state_idx] + log_emit[state_idx];
    }

    for step in 1..time_len {
        let prev_off = (step - 1) * states;
        let curr_off = step * states;
        for next_s in 0..states {
            for prev_s in 0..states {
                scratch[prev_s] =
                    alpha_buf[prev_off + prev_s] + log_trans[prev_s * states + next_s];
            }
            alpha_buf[curr_off + next_s] = log_sum_exp(scratch) + log_emit[curr_off + next_s];
        }
    }

    path.resize(time_len, 0);
    let last_off = (time_len - 1) * states;
    path[time_len - 1] =
        sample_categorical_log_probs(&alpha_buf[last_off..last_off + states], rng)?;

    for step in (0..time_len.saturating_sub(1)).rev() {
        let curr_off = step * states;
        let next_state = path[step + 1];
        for prev_s in 0..states {
            scratch[prev_s] =
                alpha_buf[curr_off + prev_s] + log_trans[prev_s * states + next_state];
        }
        path[step] = sample_categorical_log_probs(scratch, rng)?;
    }

    Ok(())
}

/// Exact single-sweep `O(T * S^2)` marginalized leave-one-out deletion log-likelihoods
/// `log p(y_t | y_{-t}, theta)` for an arbitrary emission log-density table `log_emit[t * S + s]`.
///
/// Implements the identity proved in `NumenomicsPPL.hmm_deletion_loo_identity` and
/// `NumenomicsPPL.hmm_deletion_state_marginal`. Masked time steps (`is_missing[t] == true`) are
/// excluded from the output vector (matching `PointwiseLogLik`).
///
/// # Errors
/// Returns an error string if dimensions mismatch, parameters are outside support, or any
/// resulting deletion log-likelihood is non-finite.
#[allow(clippy::too_many_lines)]
pub fn hmm_pointwise_deletion_log_lik_from_emissions(
    pi: &[f64],
    trans: &[f64],
    log_emit: &[f64],
    time_len: usize,
    is_missing: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    let states = pi.len();
    if states == 0 {
        return Err("HMM deletion LOO requires at least one state".to_owned());
    }
    if trans.len() != states * states {
        return Err(format!(
            "HMM transition matrix length {} != states^2 ({})",
            trans.len(),
            states * states
        ));
    }
    if log_emit.len() != time_len * states {
        return Err(format!(
            "HMM log_emit length {} != time_len * states ({})",
            log_emit.len(),
            time_len * states
        ));
    }
    if time_len == 0 {
        return Ok(Vec::new());
    }

    let mut log_pi = Vec::with_capacity(states);
    for &prob in pi {
        if prob <= 0.0 || !prob.is_finite() {
            return Err("HMM initial state probability outside support during deletion LOO".into());
        }
        log_pi.push(prob.ln());
    }
    let mut log_trans = Vec::with_capacity(states * states);
    for &prob in trans {
        if prob <= 0.0 || !prob.is_finite() {
            return Err("HMM transition probability outside support during deletion LOO".into());
        }
        log_trans.push(prob.ln());
    }

    let mut alpha_pred = vec![f64::NEG_INFINITY; time_len * states];
    let mut alpha = vec![f64::NEG_INFINITY; time_len * states];
    for s in 0..states {
        alpha_pred[s] = log_pi[s];
        alpha[s] = log_pi[s] + log_emit[s];
    }
    let mut scratch = vec![0.0_f64; states];
    for t in 1..time_len {
        let prev_off = (t - 1) * states;
        let curr_off = t * states;
        for next_s in 0..states {
            for prev_s in 0..states {
                scratch[prev_s] = alpha[prev_off + prev_s] + log_trans[prev_s * states + next_s];
            }
            let pred = log_sum_exp(&scratch);
            alpha_pred[curr_off + next_s] = pred;
            alpha[curr_off + next_s] = pred + log_emit[curr_off + next_s];
        }
    }

    let mut beta = vec![0.0_f64; time_len * states];
    for t in (0..time_len.saturating_sub(1)).rev() {
        let curr_off = t * states;
        let next_off = (t + 1) * states;
        for prev_s in 0..states {
            for next_s in 0..states {
                scratch[next_s] = log_trans[prev_s * states + next_s]
                    + log_emit[next_off + next_s]
                    + beta[next_off + next_s];
            }
            beta[curr_off + prev_s] = log_sum_exp(&scratch);
        }
    }

    let mut del_ll = Vec::with_capacity(time_len);
    for t in 0..time_len {
        if is_missing.is_some_and(|m| m[t]) {
            continue;
        }
        let off = t * states;
        for s in 0..states {
            scratch[s] = alpha_pred[off + s] + beta[off + s];
        }
        let log_p_y_minus_t = log_sum_exp(&scratch);
        if !log_p_y_minus_t.is_finite() {
            return Err(format!(
                "non-finite HMM deletion marginal log p(y_-{t} | theta)"
            ));
        }
        for s in 0..states {
            scratch[s] = (scratch[s] - log_p_y_minus_t) + log_emit[off + s];
        }
        let ll_t = log_sum_exp(&scratch);
        if !ll_t.is_finite() {
            return Err(format!(
                "non-finite HMM deletion log-likelihood log p(y_{t} | y_-{t}, theta)"
            ));
        }
        del_ll.push(ll_t);
    }

    Ok(del_ll)
}

/// Pre-bound per-HMM evaluator for exact single-sweep `O(T * S^2)` marginalized deletion LOO
/// (`log p(y_t | y_{-t}, theta)`).
///
/// Bound once from `(plan, hmm, data)` before iterating over posterior draws and references ONLY
/// the HMM's own latent variables (`init_probs_var`, `trans_var`, and latent `emission_args`), so
/// unrelated Pass 5 non-centered auxiliaries (dropped from `NumFit`) are never required.
#[derive(Debug, Clone)]
pub struct HmmDeletionEvaluator {
    block: HmmBlock,
    param_slices: Vec<(String, usize)>,
    theta_len: usize,
}

impl HmmDeletionEvaluator {
    /// Binds data and parameter offsets once for `hmm`.
    ///
    /// # Errors
    /// Returns an error string if dimensions or observed/fixed HMM data are missing or invalid.
    pub fn bind(
        plan: &CompiledPlan,
        hmm: &HmmMarginalElimination,
        data: &BoundData,
    ) -> Result<Self, String> {
        let state_count = resolve_dim_len_checked(&plan.model, hmm.state_dim, &data.dim_sizes)?;
        let mut var_c_offset_map = BTreeMap::new();
        let mut param_slices = Vec::new();
        let mut cursor = 0_usize;

        let mut register = |var: VarId, name: &str, len: usize| {
            if let std::collections::btree_map::Entry::Vacant(entry) = var_c_offset_map.entry(var) {
                entry.insert(cursor);
                param_slices.push((name.to_owned(), len));
                cursor += len;
            }
        };

        register(hmm.init_probs_var, &hmm.init_probs_name, state_count);
        register(hmm.trans_var, &hmm.trans_name, state_count * state_count);

        for arg in &hmm.emission_args {
            match arg {
                HmmEmissionArgSpec::Scalar { var, name }
                    if plan
                        .post_constrained
                        .state_vars
                        .iter()
                        .any(|v| v.id == *var) =>
                {
                    register(*var, name, 1);
                }
                HmmEmissionArgSpec::PerState { var, name }
                    if plan
                        .post_constrained
                        .state_vars
                        .iter()
                        .any(|v| v.id == *var) =>
                {
                    register(*var, name, state_count);
                }
                HmmEmissionArgSpec::PerStateVec {
                    var,
                    name,
                    event_dim,
                    ..
                } if plan
                    .post_constrained
                    .state_vars
                    .iter()
                    .any(|v| v.id == *var) =>
                {
                    let event_len =
                        resolve_dim_len_checked(&plan.model, *event_dim, &data.dim_sizes)?;
                    register(*var, name, state_count * event_len);
                }
                _ => {}
            }
        }

        let block = bind_single_hmm_block(plan, hmm, &var_c_offset_map, data)?;
        Ok(Self {
            block,
            param_slices,
            theta_len: cursor,
        })
    }

    /// Evaluates exact marginalized deletion log-likelihoods for one posterior draw.
    ///
    /// # Errors
    /// Returns an error string if an HMM parameter is missing, has a mismatched length, or lies
    /// outside support.
    pub fn eval_draw(&self, params: &BTreeMap<String, Vec<f64>>) -> Result<Vec<f64>, String> {
        let mut theta = Vec::with_capacity(self.theta_len);
        for (name, expected_len) in &self.param_slices {
            let vals = params
                .get(name)
                .ok_or_else(|| format!("missing HMM parameter `{name}` for deletion LOO"))?;
            if vals.len() != *expected_len {
                return Err(format!(
                    "HMM parameter `{name}` len {} != expected {expected_len} for deletion LOO",
                    vals.len()
                ));
            }
            theta.extend_from_slice(vals);
        }
        let pi = &theta[self.block.pi_offset..self.block.pi_offset + self.block.state_count];
        let trans = &theta[self.block.trans_offset
            ..self.block.trans_offset + self.block.state_count * self.block.state_count];
        let log_emit = eval_emission_log_table(&self.block, &theta)?;
        let mask = match &self.block.emission {
            HmmEmission::General { is_missing, .. } => is_missing.as_deref(),
            HmmEmission::NormalFast { .. } => None,
        };
        hmm_pointwise_deletion_log_lik_from_emissions(
            pi,
            trans,
            &log_emit,
            self.block.time_len,
            mask,
        )
    }
}

/// Exact single-sweep `O(T * S^2)` marginalized leave-one-out deletion log-likelihoods
/// `log p(y_t | y_{-t}, theta)` for any certified Pass 3 HMM elimination (Normal or non-Normal,
/// with optional `| mi(mask)`).
///
/// # Errors
/// Returns an error string if data/parameter bindings are missing or invalid.
pub fn hmm_pointwise_deletion_log_lik_for_elimination(
    plan: &CompiledPlan,
    hmm: &HmmMarginalElimination,
    data: &BoundData,
    params: &BTreeMap<String, Vec<f64>>,
) -> Result<Vec<f64>, String> {
    HmmDeletionEvaluator::bind(plan, hmm, data)?.eval_draw(params)
}

/// Exact single-sweep `O(T * S^2)` marginalized leave-one-out deletion log-likelihoods
/// `log p(y_t | y_{-t}, theta)` for a 1D Gaussian-emission HMM.
///
/// # Errors
/// Returns an error string if dimensions mismatch, parameters are non-finite or outside
/// support, or any resulting deletion log-likelihood is non-finite.
pub fn hmm_pointwise_deletion_log_lik(
    pi: &[f64],
    trans: &[f64],
    mu: &[f64],
    sigma: &[f64],
    sigma_per_state: bool,
    y: &[f64],
) -> Result<Vec<f64>, String> {
    let states = pi.len();
    if states == 0 {
        return Err("HMM deletion LOO requires at least one state".to_owned());
    }
    if mu.len() != states {
        return Err(format!(
            "HMM emission mean length {} != states ({states})",
            mu.len()
        ));
    }
    let expected_sigma = if sigma_per_state { states } else { 1 };
    if sigma.len() != expected_sigma {
        return Err(format!(
            "HMM emission sigma length {} != expected ({expected_sigma})",
            sigma.len()
        ));
    }
    for &m in mu {
        if !m.is_finite() {
            return Err("HMM emission mean is non-finite during deletion LOO".into());
        }
    }
    for &sd in sigma {
        if sd <= 0.0 || !sd.is_finite() || !(1.0 / sd).is_finite() {
            return Err("HMM emission sigma outside support during deletion LOO".into());
        }
    }
    let time_len = y.len();
    let mut log_emit = vec![0.0_f64; time_len * states];
    for (t, &yt) in y.iter().enumerate() {
        if !yt.is_finite() {
            return Err(format!(
                "HMM observation y[{t}] is non-finite during deletion LOO"
            ));
        }
        for s in 0..states {
            let sd = if sigma_per_state { sigma[s] } else { sigma[0] };
            let z = (yt - mu[s]) / sd;
            log_emit[t * states + s] = -HALF_LN_2PI - sd.ln() - 0.5 * z * z;
        }
    }
    hmm_pointwise_deletion_log_lik_from_emissions(pi, trans, &log_emit, time_len, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;

    fn make_hmm_block(y: Vec<f64>) -> HmmBlock {
        let states = 3;
        let sweeps = transition_sweeps_normal(states, &y);
        HmmBlock {
            discrete_name: "z".to_owned(),
            time_len: y.len(),
            state_count: states,
            pi_offset: 0,
            trans_offset: states,
            emission: HmmEmission::NormalFast {
                mu: HmmParamRef::StatePerState {
                    offset: states + states * states,
                },
                sigma: HmmParamRef::DataScalar(1.0),
                y,
            },
            sweeps,
        }
    }

    #[test]
    fn sample_categorical_log_probs_rejects_all_neginf_and_skips_zero_weight_slots() {
        let mut rng = Substream::new(42, PhaseDomain::Production, 0, 0);
        assert!(sample_categorical_log_probs(&[], &mut rng).is_err());
        assert!(sample_categorical_log_probs(&[f64::NEG_INFINITY; 3], &mut rng).is_err());
        assert!(sample_categorical_log_probs(&[0.0, f64::NAN, -1.0], &mut rng).is_err());
        assert!(sample_categorical_log_probs(&[0.0, f64::INFINITY, -1.0], &mut rng).is_err());

        for seed in 0_u64..64 {
            let mut s_rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
            let idx = sample_categorical_log_probs(
                &[f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY],
                &mut s_rng,
            )
            .expect("single finite weight must succeed");
            assert_eq!(idx, 1, "must never pick -inf states (0 or 2)");
        }
    }

    #[test]
    fn hmm_zero_density_t1_and_t2_return_outside_support_and_fail_ffbs() {
        // State vector layout: pi[3], trans[3*3], mu[3]
        let mut theta = vec![0.0_f64; 3 + 9 + 3];
        theta[..12].fill(1.0 / 3.0);
        // Extreme observation forces `-0.5 * z^2 == -inf` for all states (zero posterior density).
        for y in [vec![1e200], vec![1e200, 1e200]] {
            let hmm = make_hmm_block(y);
            let mut g_theta = vec![0.0_f64; theta.len()];
            let mut scratch = HmmScratch::default();
            let res = hmm_forward_val_grad(&hmm, &theta, &mut g_theta, &mut scratch);
            assert!(
                matches!(res, Err(Outcome::OutsideSupport)),
                "T={} zero-density HMM must return OutsideSupport, got {res:?}",
                hmm.time_len
            );
            assert!(
                g_theta.iter().all(|g| g.is_finite()),
                "gradient buffer must remain finite on OutsideSupport"
            );

            let mut rng = Substream::new(7, PhaseDomain::Production, 0, 0);
            let ffbs_res = ffbs_sample(&hmm, &theta, &mut rng);
            assert!(
                ffbs_res.is_err(),
                "T={} FFBS must fail closed on all -inf weights instead of returning state S-1, got {ffbs_res:?}",
                hmm.time_len
            );
        }
    }

    #[test]
    fn nb2_helpers_stay_cancellation_free_at_phi_1e16() {
        let phi = 1e16_f64;
        for &(y, mu) in &[(0.0_f64, 3.0_f64), (4.0, 3.0), (12.0, 2.5)] {
            let y_lg = lgamma(y + 1.0);
            let pois_lp = y * mu.ln() - mu - y_lg;
            let eta = mu.ln();

            let lp1 = nb2_logp(y, y_lg, mu, phi);
            let lp2 = nb2_log_logp(y, y_lg, eta, phi);
            assert!(
                (lp1 - pois_lp).abs() < 1e-12,
                "nb2_logp(y={y}, mu={mu}, phi=1e16)={lp1} vs pois={pois_lp}"
            );
            assert!(
                (lp2 - pois_lp).abs() < 1e-12,
                "nb2_log_logp(y={y}, eta={eta}, phi=1e16)={lp2} vs pois={pois_lp}"
            );

            let (d_mu, d_phi1) = nb2_grad(y, mu, phi, true);
            let (d_eta, d_phi2) = nb2_log_grad(y, eta, phi, true);
            assert!((d_mu - (y / mu - 1.0)).abs() < 1e-12);
            assert!((d_eta - (y - mu)).abs() < 1e-12);

            let exp_d_phi = (y - (y - mu).powi(2)) / (2.0 * phi * phi);
            assert!(
                (d_phi1 - exp_d_phi).abs() <= 1e-12 * exp_d_phi.abs(),
                "nb2_grad d_phi={d_phi1:.6e} vs expected={exp_d_phi:.6e}"
            );
            assert!(
                (d_phi2 - exp_d_phi).abs() <= 1e-12 * exp_d_phi.abs(),
                "nb2_log_grad d_phi={d_phi2:.6e} vs expected={exp_d_phi:.6e}"
            );
        }
    }
}

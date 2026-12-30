//! Pass 3 exact HMM forward marginalization, reverse-mode AD, and FFBS reconstruction.

use super::BoundData;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_core::hmm::{Bundle, Emissions, Form};
use numenomics_core::rng::Substream;
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use numenomics_model::{Outcome, VarId};
use std::collections::BTreeMap;

/// Emission scale source for a Pass 3 marginalized HMM block.
#[derive(Debug, Clone)]
pub(super) enum HmmSigmaRef {
    /// Latent parameter in constrained state vector `theta`.
    State { offset: usize, per_state: bool },
    /// Observed/fixed data values.
    Data { values: Vec<f64>, per_state: bool },
}

impl HmmSigmaRef {
    fn eval(&self, theta: &[f64], state_idx: usize) -> f64 {
        match self {
            Self::State { offset, per_state } => {
                if *per_state {
                    theta[*offset + state_idx]
                } else {
                    theta[*offset]
                }
            }
            Self::Data { values, per_state } => {
                if *per_state {
                    values[state_idx]
                } else {
                    values[0]
                }
            }
        }
    }

    fn add_grad(&self, state_idx: usize, grad: f64, g_theta: &mut [f64]) {
        if let Self::State { offset, per_state } = self {
            let idx = if *per_state {
                *offset + state_idx
            } else {
                *offset
            };
            g_theta[idx] += grad;
        }
    }
}

/// Data-bound Pass 3 marginalized HMM block (`forward algorithm` + `FFBS`).
#[derive(Debug, Clone)]
pub(super) struct HmmBlock {
    pub(super) discrete_name: String,
    pub(super) time_len: usize,
    state_count: usize,
    pi_offset: usize,
    trans_offset: usize,
    mu_offset: usize,
    sigma: HmmSigmaRef,
    y: Vec<f64>,
    /// Sweeps over the transitions; `None` for a chain without any.
    sweeps: Option<Bundle>,
}

/// One chain whose first forward variable holds the initial state and the first observation. The
/// emission after transition `t` is `linear[s] + weight[s] * (y[t + 1] + shift[s])^2`.
fn transition_sweeps(states: usize, y: &[f64]) -> Option<Bundle> {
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

#[allow(clippy::too_many_lines)]
pub(super) fn bind_hmm_blocks(
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Vec<HmmBlock>, String> {
    let mut hmm_blocks = Vec::with_capacity(plan.hmm_marginals.len());
    for hmm in &plan.hmm_marginals {
        let time_len = resolve_dim_len_checked(&plan.model, hmm.time_dim, &data.dim_sizes)?;
        let state_count = resolve_dim_len_checked(&plan.model, hmm.state_dim, &data.dim_sizes)?;
        let y = data
            .reals
            .get(&hmm.obs_var_name)
            .ok_or_else(|| format!("missing HMM observed data `{}`", hmm.obs_var_name))?;
        if y.len() != time_len {
            return Err(format!(
                "HMM observed `{}` len {} != seq dim `{}` len {time_len}",
                hmm.obs_var_name,
                y.len(),
                hmm.time_dim_name
            ));
        }
        if state_count == 0 {
            return Err(format!("HMM `{}` has no states", hmm.discrete_name));
        }
        let pi_offset = *var_c_offset_map
            .get(&hmm.init_probs_var)
            .ok_or_else(|| format!("missing HMM init probs var `{}`", hmm.init_probs_name))?;
        let trans_offset = *var_c_offset_map
            .get(&hmm.trans_var)
            .ok_or_else(|| format!("missing HMM transition var `{}`", hmm.trans_name))?;
        let mu_offset = *var_c_offset_map
            .get(&hmm.emission_mu_var)
            .ok_or_else(|| format!("missing HMM emission mu var `{}`", hmm.emission_mu_name))?;
        let sigma = if let Some(&offset) = var_c_offset_map.get(&hmm.emission_sigma_var) {
            HmmSigmaRef::State {
                offset,
                per_state: hmm.emission_sigma_per_state,
            }
        } else {
            let sigma_vals = data.reals.get(&hmm.emission_sigma_name).ok_or_else(|| {
                format!(
                    "missing HMM emission sigma binding `{}`",
                    hmm.emission_sigma_name
                )
            })?;
            let expected = if hmm.emission_sigma_per_state {
                state_count
            } else {
                1
            };
            if sigma_vals.len() != expected {
                return Err(format!(
                    "HMM sigma data `{}` len {} != expected {expected}",
                    hmm.emission_sigma_name,
                    sigma_vals.len()
                ));
            }
            if sigma_vals.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
                return Err(format!(
                    "HMM sigma data `{}` must be strictly positive",
                    hmm.emission_sigma_name
                ));
            }
            HmmSigmaRef::Data {
                values: sigma_vals.clone(),
                per_state: hmm.emission_sigma_per_state,
            }
        };
        hmm_blocks.push(HmmBlock {
            discrete_name: hmm.discrete_name.clone(),
            time_len,
            state_count,
            pi_offset,
            trans_offset,
            mu_offset,
            sigma,
            y: y.clone(),
            sweeps: transition_sweeps(state_count, y),
        });
    }
    Ok(hmm_blocks)
}

fn validate_hmm_params(hmm: &HmmBlock, theta: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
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
    for state_idx in 0..states {
        let sd = hmm.sigma.eval(theta, state_idx);
        if sd <= 0.0 || !sd.is_finite() || !(1.0 / sd).is_finite() {
            return None;
        }
    }
    Some((log_pi, log_trans))
}

/// Reusable per-thread scratch buffers for zero-allocation steady-state
/// [`hmm_forward_val_grad`] evaluation (covering both the [`Bundle`] fast path
/// and the tiny-`sd` log-space fallback).
#[derive(Debug, Default, Clone)]
pub(super) struct HmmScratch {
    args: Vec<f64>,
    adjoint: Vec<f64>,
    work: Vec<f64>,
    log_emit: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    state_buf: Vec<f64>,
}

/// Marginal log-likelihood of the observations. Adds its exact gradient to `g_theta`.
///
/// The sweeps over the transitions are [`Bundle`]'s. Their adjoints are expected counts: of the
/// initial state, of each transition, and of each state after the first step, the last also
/// weighted by the residual and its square.
///
/// Steady-state evaluations with a warmed [`HmmScratch`] perform zero heap allocations.
pub(super) fn hmm_forward_val_grad(
    hmm: &HmmBlock,
    theta: &[f64],
    g_theta: &mut [f64],
    scratch: &mut HmmScratch,
) -> Result<f64, Outcome> {
    let states = hmm.state_count;
    let Some(&y0) = hmm.y.first() else {
        return Ok(0.0);
    };

    // Layout for `Bundle`: `[initial (S), transitions (S*S), linear (S), weight (S), shift (S)]`.
    let emission = states * (1 + states);
    let n_args = emission + 3 * states;
    if scratch.args.len() < n_args {
        scratch.args.resize(n_args, 0.0);
    }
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
        let sd = hmm.sigma.eval(theta, s);
        if sd <= 0.0 || !sd.is_finite() || !(1.0 / sd).is_finite() {
            return Err(Outcome::OutsideSupport);
        }
        // Check whether `1 / sd^2` overflows for any state (`sd < ~7.5e-155`, including
        // `sd = 6e-155` where `-0.5 / sd^2` is still finite while `1 / sd^2` overflows to `+inf`).
        // `Bundle` multiplies by `-0.5 / sd^2` and the VJP scales by `1 / sd^2`, which would
        // produce `inf * 0.0 = NaN` when `y[t] == mu[s]`; fall back to a log-space sweep using
        // `z = (y - mu) / sd`.
        if !(1.0 / (sd * sd)).is_finite() {
            can_use_bundle = false;
        }
    }
    if !can_use_bundle {
        return hmm_forward_val_grad_unscaled_sd(hmm, theta, scratch, g_theta);
    }

    let (linear, weight, shift) = (emission, emission + states, emission + 2 * states);
    for s in 0..states {
        let sd = hmm.sigma.eval(theta, s);
        let lin = -HALF_LN_2PI - sd.ln();
        let sh = -theta[hmm.mu_offset + s];
        args[linear + s] = lin;
        args[weight + s] = -0.5 / (sd * sd);
        args[shift + s] = sh;
        let z = (y0 + sh) / sd;
        args[s] += lin - 0.5 * z * z;
    }

    if scratch.adjoint.len() < n_args {
        scratch.adjoint.resize(n_args, 0.0);
    }
    let adjoint = &mut scratch.adjoint[..n_args];
    adjoint.fill(0.0);
    let args = &scratch.args[..n_args];

    let log_z = if let Some(sweeps) = &hmm.sweeps {
        let n_work = sweeps.n_work();
        if scratch.work.len() < n_work {
            scratch.work.resize(n_work, 0.0);
        }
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
        let mu = theta[hmm.mu_offset + s];
        let sd = hmm.sigma.eval(theta, s);
        let z = (y0 - mu) / sd;
        let inv_sd2 = 1.0 / (sd * sd);
        let d_mu_0 = if z == 0.0 { 0.0 } else { initial * (z / sd) };
        g_theta[hmm.mu_offset + s] += d_mu_0 - adjoint[shift + s];
        let occupancy = initial + adjoint[linear + s];
        let z2_0 = initial * z * z;
        let d_sd = (z2_0 + adjoint[weight + s] * inv_sd2 - occupancy) / sd;
        hmm.sigma.add_grad(s, d_sd, g_theta);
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

    if log_emit.len() < ts {
        log_emit.resize(ts, 0.0);
    }
    let log_emit = &mut log_emit[..ts];
    for t in 0..time_len {
        let yt = hmm.y[t];
        for s in 0..states {
            let mu = theta[hmm.mu_offset + s];
            let sd = hmm.sigma.eval(theta, s);
            let z = (yt - mu) / sd;
            log_emit[t * states + s] = -HALF_LN_2PI - sd.ln() - 0.5 * z * z;
        }
    }

    if alpha.len() < ts {
        alpha.resize(ts, f64::NEG_INFINITY);
    }
    let alpha = &mut alpha[..ts];
    alpha.fill(f64::NEG_INFINITY);
    for s in 0..states {
        alpha[s] = log_pi[s] + log_emit[s];
    }
    if state_buf.len() < states {
        state_buf.resize(states, 0.0);
    }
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

    if beta.len() < ts {
        beta.resize(ts, 0.0);
    }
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
    for t in 0..time_len {
        let yt = hmm.y[t];
        for s in 0..states {
            let gamma = (alpha[t * states + s] + beta[t * states + s] - log_z).exp();
            if gamma == 0.0 {
                continue;
            }
            let mu = theta[hmm.mu_offset + s];
            let sd = hmm.sigma.eval(theta, s);
            let z = (yt - mu) / sd;
            if z != 0.0 {
                g_theta[hmm.mu_offset + s] += gamma * (z / sd);
            }
            hmm.sigma.add_grad(s, gamma * (z * z - 1.0) / sd, g_theta);
        }
    }
    Ok(log_z)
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
    let (log_pi, log_trans) = validate_hmm_params(hmm, theta)
        .ok_or_else(|| "HMM parameters lie outside support during FFBS".to_owned())?;

    alpha_buf.clear();
    alpha_buf.resize(time_len * states, f64::NEG_INFINITY);
    scratch.clear();
    scratch.resize(states, 0.0_f64);

    for state_idx in 0..states {
        let mu = theta[hmm.mu_offset + state_idx];
        let sd = hmm.sigma.eval(theta, state_idx);
        let z = (hmm.y[0] - mu) / sd;
        alpha_buf[state_idx] = log_pi[state_idx] - HALF_LN_2PI - sd.ln() - 0.5 * z * z;
    }

    for step in 1..time_len {
        let prev_off = (step - 1) * states;
        let curr_off = step * states;
        let obs_val = hmm.y[step];
        for next_s in 0..states {
            for prev_s in 0..states {
                scratch[prev_s] =
                    alpha_buf[prev_off + prev_s] + log_trans[prev_s * states + next_s];
            }
            let lse = log_sum_exp(scratch);
            let mu = theta[hmm.mu_offset + next_s];
            let sd = hmm.sigma.eval(theta, next_s);
            let z = (obs_val - mu) / sd;
            alpha_buf[curr_off + next_s] = lse - HALF_LN_2PI - sd.ln() - 0.5 * z * z;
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
/// `log p(y_t | y_{-t}, theta)` for a 1D Gaussian-emission HMM.
///
/// Implements the identity proved in `NumenomicsPPL.hmm_deletion_loo_identity` and
/// `NumenomicsPPL.hmm_deletion_state_marginal`:
/// ```text
/// log p(z_t = s | y_{-t}, theta) = alpha_pred[t, s] + beta[t, s] - lse_{s'}(alpha_pred[t, s'] + beta[t, s'])
/// log p(y_t | y_{-t}, theta)     = lse_s(log p(z_t = s | y_{-t}, theta) + log p(y_t | z_t = s, theta))
/// ```
/// Normalizing `alpha_pred[t, s] + beta[t, s]` before adding the local emission log-density
/// avoids catastrophic cancellation for long sequences.
///
/// # Errors
/// Returns an error string if dimensions mismatch, parameters are non-finite or outside
/// support, or any resulting deletion log-likelihood is non-finite.
#[allow(clippy::too_many_lines)]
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
    if trans.len() != states * states {
        return Err(format!(
            "HMM transition matrix length {} != states^2 ({})",
            trans.len(),
            states * states
        ));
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
    let time_len = y.len();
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

    let mut log_emit = vec![0.0_f64; time_len * states];
    for t in 0..time_len {
        let yt = y[t];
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

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;

    fn make_hmm_block(y: Vec<f64>) -> HmmBlock {
        let states = 3;
        HmmBlock {
            discrete_name: "z".to_owned(),
            time_len: y.len(),
            state_count: states,
            pi_offset: 0,
            trans_offset: states,
            mu_offset: states + states * states,
            sigma: HmmSigmaRef::Data {
                values: vec![1.0],
                per_state: false,
            },
            sweeps: transition_sweeps(states, &y),
            y,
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
}

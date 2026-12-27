//! Pass 3 exact HMM forward marginalization, reverse-mode AD, and FFBS reconstruction.

use super::BoundData;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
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
    time_len: usize,
    state_count: usize,
    pi_offset: usize,
    trans_offset: usize,
    mu_offset: usize,
    sigma: HmmSigmaRef,
    y: Vec<f64>,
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
        if sd <= 0.0 || !sd.is_finite() {
            return None;
        }
    }
    Some((log_pi, log_trans))
}

#[allow(clippy::too_many_lines)]
pub(super) fn hmm_forward_val_grad(
    hmm: &HmmBlock,
    theta: &[f64],
    g_theta: &mut [f64],
) -> Result<f64, Outcome> {
    let time_len = hmm.time_len;
    let states = hmm.state_count;
    if time_len == 0 {
        return Ok(0.0);
    }
    let Some((log_pi, log_trans)) = validate_hmm_params(hmm, theta) else {
        return Err(Outcome::OutsideSupport);
    };

    let mut emit_lp = vec![0.0_f64; time_len * states];
    let mut alpha_buf = vec![f64::NEG_INFINITY; time_len * states];
    let mut scratch = vec![0.0_f64; states];

    // Step 0: alpha[0, s] = log pi[s] + log N(y[0] | mu[s], sigma[s])
    for state_idx in 0..states {
        let mu = theta[hmm.mu_offset + state_idx];
        let sd = hmm.sigma.eval(theta, state_idx);
        let diff = hmm.y[0] - mu;
        let lp = -HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
        emit_lp[state_idx] = lp;
        alpha_buf[state_idx] = log_pi[state_idx] + lp;
    }

    // Steps 1..T-1: forward DP recursion
    for step in 1..time_len {
        let prev_off = (step - 1) * states;
        let curr_off = step * states;
        let obs_val = hmm.y[step];
        for next_s in 0..states {
            for prev_s in 0..states {
                scratch[prev_s] =
                    alpha_buf[prev_off + prev_s] + log_trans[prev_s * states + next_s];
            }
            let lse = log_sum_exp(&scratch);
            let mu = theta[hmm.mu_offset + next_s];
            let sd = hmm.sigma.eval(theta, next_s);
            let diff = obs_val - mu;
            let lp = -HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
            emit_lp[curr_off + next_s] = lp;
            alpha_buf[curr_off + next_s] = lse + lp;
        }
    }

    let last_off = (time_len - 1) * states;
    let log_z = log_sum_exp(&alpha_buf[last_off..last_off + states]);

    // Reverse-mode backpropagation through forward DP recursion
    let mut grad_alpha = vec![0.0_f64; time_len * states];
    let mut grad_log_trans = vec![0.0_f64; states * states];

    for state_idx in 0..states {
        grad_alpha[last_off + state_idx] = (alpha_buf[last_off + state_idx] - log_z).exp();
    }

    for step in (0..time_len).rev() {
        let curr_off = step * states;
        let obs_val = hmm.y[step];
        for state_idx in 0..states {
            let g_curr = grad_alpha[curr_off + state_idx];
            let mu = theta[hmm.mu_offset + state_idx];
            let sd = hmm.sigma.eval(theta, state_idx);
            let diff = obs_val - mu;
            let inv_sd2 = 1.0 / (sd * sd);
            g_theta[hmm.mu_offset + state_idx] += g_curr * diff * inv_sd2;
            hmm.sigma.add_grad(
                state_idx,
                g_curr * (diff * diff * inv_sd2 - 1.0) / sd,
                g_theta,
            );
        }
        if step > 0 {
            let prev_off = (step - 1) * states;
            for next_s in 0..states {
                let g_next = grad_alpha[curr_off + next_s];
                let lse = alpha_buf[curr_off + next_s] - emit_lp[curr_off + next_s];
                for prev_s in 0..states {
                    let tr_idx = prev_s * states + next_s;
                    let weight = (alpha_buf[prev_off + prev_s] + log_trans[tr_idx] - lse).exp();
                    let contrib = g_next * weight;
                    grad_alpha[prev_off + prev_s] += contrib;
                    grad_log_trans[tr_idx] += contrib;
                }
            }
        }
    }

    for state_idx in 0..states {
        let prob = theta[hmm.pi_offset + state_idx];
        g_theta[hmm.pi_offset + state_idx] += grad_alpha[state_idx] / prob;
    }
    for entry in 0..(states * states) {
        let prob = theta[hmm.trans_offset + entry];
        g_theta[hmm.trans_offset + entry] += grad_log_trans[entry] / prob;
    }

    Ok(log_z)
}

fn sample_categorical_log_probs(log_probs: &[f64], rng: &mut Substream) -> usize {
    let max_lp = log_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_probs.iter().map(|&lp| (lp - max_lp).exp()).collect();
    let total: f64 = weights.iter().sum();
    let target = rng.uniform_f64() * total;
    let mut cdf = 0.0;
    for (idx, &wt) in weights.iter().enumerate() {
        cdf += wt;
        if target <= cdf {
            return idx;
        }
    }
    weights.len().saturating_sub(1)
}

pub(super) fn ffbs_sample(
    hmm: &HmmBlock,
    theta: &[f64],
    rng: &mut Substream,
) -> Result<Vec<usize>, String> {
    let time_len = hmm.time_len;
    let states = hmm.state_count;
    if time_len == 0 {
        return Ok(Vec::new());
    }
    let (log_pi, log_trans) = validate_hmm_params(hmm, theta)
        .ok_or_else(|| "HMM parameters lie outside support during FFBS".to_owned())?;

    let mut alpha_buf = vec![f64::NEG_INFINITY; time_len * states];
    let mut scratch = vec![0.0_f64; states];

    for state_idx in 0..states {
        let mu = theta[hmm.mu_offset + state_idx];
        let sd = hmm.sigma.eval(theta, state_idx);
        let diff = hmm.y[0] - mu;
        alpha_buf[state_idx] =
            log_pi[state_idx] - HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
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
            let lse = log_sum_exp(&scratch);
            let mu = theta[hmm.mu_offset + next_s];
            let sd = hmm.sigma.eval(theta, next_s);
            let diff = obs_val - mu;
            alpha_buf[curr_off + next_s] =
                lse - HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
        }
    }

    let mut path = vec![0usize; time_len];
    let last_off = (time_len - 1) * states;
    path[time_len - 1] = sample_categorical_log_probs(&alpha_buf[last_off..last_off + states], rng);

    for step in (0..time_len.saturating_sub(1)).rev() {
        let curr_off = step * states;
        let next_state = path[step + 1];
        for prev_s in 0..states {
            scratch[prev_s] =
                alpha_buf[curr_off + prev_s] + log_trans[prev_s * states + next_state];
        }
        path[step] = sample_categorical_log_probs(&scratch, rng);
    }

    Ok(path)
}

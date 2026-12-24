//! Meng–Wong optimal bridge sampling: an independent `ln Z` cross-check from batches TCE
//! has already collected.
//!
//! Given `N_q` draws `x_i ~ q` from a normalized proposal and `N_p` draws `y_j ~ pi` from
//! the posterior, with log ratios `l(x) = ln pi~(x) - ln q(x)` at both, the optimal bridge
//! function `h ∝ 1 / (s_p pi~ + s_q Z q)` (Meng & Wong 1996, `s_p = N_p / N`,
//! `s_q = N_q / N`) gives the fixed point
//!
//! `Z = [mean_i l(x_i) / (s_p l(x_i) + s_q Z)] / [mean_j 1 / (s_p l(y_j) + s_q Z)]`,
//!
//! which attains the minimum asymptotic relative MSE among all bridge estimators (pudding
//! `Phase3CascadeVNext.optimal_bridge_sampling_mse`). Both sums are bounded functions of
//! `l - ln Z`, so the iteration runs in log space without overflow and never touches the
//! target: the proposal batch carries its IS log-weights, the posterior batch its stored
//! `ln pi~`, and only the cheap `ln q` is evaluated at posterior draws. The result
//! cross-checks the telescoping SMC / IS `ln Z` (pudding
//! `Phase3CascadeBounds.smc_log_evidence_telescoping`).
//!
//! Correlated posterior draws (MCMC, resampled SMC) enter through their ESS, which replaces
//! `N_p` in `s_p` and in the error estimate (Gronau et al. 2017; Frühwirth-Schnatter 2004).

use crate::error::VNextError;
use crate::num::{logsumexp, mean, variance};
use crate::tce::proposal::Proposal;
use crate::tce::smc::IsRun;

/// Convergence tolerance on `ln Z` between fixed-point iterates (the IRLS tolerance used
/// across TCE; far below any Monte Carlo error).
fn tolerance() -> f64 {
    f64::EPSILON.sqrt()
}

/// Iteration cap (the `bridgesampling` R package default; the map is a contraction whose
/// rate degrades only with vanishing proposal–posterior overlap).
const MAX_ITERATIONS: usize = 1_000;

/// Meng–Wong bridge estimate of `ln Z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeEstimate {
    /// `ln Z`.
    pub log_z: f64,
    /// Asymptotic standard error of `ln Z` (Frühwirth-Schnatter relative-MSE approximation,
    /// posterior term scaled by its ESS).
    pub log_z_se: f64,
    /// Fixed-point iterations to convergence.
    pub iterations: usize,
}

/// Meng–Wong optimal bridge sampling estimate of `ln Z` from log ratios
/// `ln pi~ - ln q` at proposal draws (`proposal_log_ratios`, e.g. [`IsRun::log_weights`])
/// and at posterior draws (`posterior_log_ratios`). `posterior_ess` is the effective size
/// of the posterior batch (`None`: independent draws).
///
/// `-inf` ratios (zero target density, or a proposal draw off the target's support) and
/// `+inf` posterior ratios (posterior draw outside the proposal's support) are legitimate.
///
/// # Errors
/// [`VNextError::InvalidInput`] for an empty batch, a NaN ratio, or a non-positive /
/// non-finite `posterior_ess`; [`VNextError::Numerical`] if the batches do not overlap
/// (`ln Z` would be `±inf`) or the iteration does not converge.
pub fn bridge_log_evidence(
    proposal_log_ratios: &[f64],
    posterior_log_ratios: &[f64],
    posterior_ess: Option<f64>,
) -> Result<BridgeEstimate, VNextError> {
    if proposal_log_ratios.is_empty() || posterior_log_ratios.is_empty() {
        return Err(VNextError::InvalidInput(
            "bridge sampling needs non-empty proposal and posterior batches".into(),
        ));
    }
    if proposal_log_ratios
        .iter()
        .chain(posterior_log_ratios)
        .any(|x| x.is_nan())
    {
        return Err(VNextError::InvalidInput(
            "bridge sampling: NaN log ratio".into(),
        ));
    }
    let n_q = proposal_log_ratios.len() as f64;
    let n_p = match posterior_ess {
        None => posterior_log_ratios.len() as f64,
        Some(ess) if ess > 0.0 && ess.is_finite() => ess,
        Some(ess) => {
            return Err(VNextError::InvalidInput(format!(
                "bridge sampling: posterior ESS {ess} must be finite and positive"
            )));
        }
    };
    let s_p = n_p / (n_p + n_q);
    let s_q = n_q / (n_p + n_q);
    // f_q(x) = l / (s_p l + s_q Z) at proposal draws; Z f_p(y) = Z / (s_p l + s_q Z) at
    // posterior draws. Both depend on `l - ln Z` only and lie in [0, 1/s_p], [0, 1/s_q].
    let f_q = |lz: f64| -> Vec<f64> {
        proposal_log_ratios
            .iter()
            .map(|&l| (s_p + s_q * (lz - l).exp()).recip())
            .collect()
    };
    let f_p = |lz: f64| -> Vec<f64> {
        posterior_log_ratios
            .iter()
            .map(|&l| (s_p * (l - lz).exp() + s_q).recip())
            .collect()
    };
    let no_overlap = || {
        VNextError::Numerical(
            "bridge sampling: proposal and posterior batches do not overlap".into(),
        )
    };
    // Start from the (unbiased) importance-sampling estimate of the proposal batch.
    let mut log_z = logsumexp(proposal_log_ratios) - n_q.ln();
    if !log_z.is_finite() {
        return Err(no_overlap());
    }
    for iteration in 1..=MAX_ITERATIONS {
        let next = log_z + mean(&f_q(log_z)).ln() - mean(&f_p(log_z)).ln();
        if !next.is_finite() {
            return Err(no_overlap());
        }
        let step = (next - log_z).abs();
        log_z = next;
        if step <= tolerance() {
            let (fq, fp) = (f_q(log_z), f_p(log_z));
            let rel_mse = variance(&fq) / (n_q * mean(&fq).powi(2))
                + variance(&fp) / (n_p * mean(&fp).powi(2));
            return Ok(BridgeEstimate {
                log_z,
                log_z_se: rel_mse.sqrt(),
                iterations: iteration,
            });
        }
    }
    Err(VNextError::Numerical(format!(
        "bridge sampling did not converge in {MAX_ITERATIONS} iterations"
    )))
}

/// [`bridge_log_evidence`] on TCE batches without extra target evaluations: `proposal` is
/// a Depth-1 IS run from `q` (its `log_weights` are `ln pi~ - ln q`), and
/// `posterior_draws` carry their already-computed `posterior_log_density` (`ln pi~`);
/// only `ln q` is evaluated at the posterior draws.
///
/// # Errors
/// [`VNextError::InvalidInput`] if `posterior_draws` and `posterior_log_density` differ in
/// length; otherwise see [`bridge_log_evidence`].
pub fn bridge_log_evidence_from_batches(
    q: &dyn Proposal,
    proposal: &IsRun,
    posterior_draws: &[Vec<f64>],
    posterior_log_density: &[f64],
    posterior_ess: Option<f64>,
) -> Result<BridgeEstimate, VNextError> {
    if posterior_draws.len() != posterior_log_density.len() {
        return Err(VNextError::InvalidInput(format!(
            "bridge sampling: {} posterior draws but {} log densities",
            posterior_draws.len(),
            posterior_log_density.len()
        )));
    }
    let posterior_log_ratios: Vec<f64> = posterior_draws
        .iter()
        .zip(posterior_log_density)
        .map(|(y, &lp)| lp - q.log_prob(y))
        .collect();
    bridge_log_evidence(&proposal.log_weights, &posterior_log_ratios, posterior_ess)
}

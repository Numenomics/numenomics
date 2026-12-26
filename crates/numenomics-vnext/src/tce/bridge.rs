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
use crate::num::{mean, variance};
use crate::tce::proposal::Proposal;
use crate::tce::smc::IsRun;
use numenomics_core::special::log_sum_exp;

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
    let mut log_z = log_sum_exp(proposal_log_ratios) - n_q.ln();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{self, StreamTag};
    use crate::target::FnTarget;
    use crate::tce::proposal::GaussianProposal;
    use crate::tce::smc::depth1_is;
    use numenomics_core::rng::{PhaseDomain, Substream};
    use numenomics_core::special::HALF_LN_2PI;

    const N: usize = 4_000;

    fn rng(seed: u64) -> Substream {
        sampling::stream(seed, PhaseDomain::Production, 0, StreamTag::Proposal, 0)
    }

    fn log_normal(x: f64, mu: f64, sd: f64) -> f64 {
        -0.5 * ((x - mu) / sd).powi(2) - sd.ln() - HALF_LN_2PI
    }

    /// Unnormalized 1-D target `e^{lz} p(x)` and its exact sampler, against a Gaussian
    /// proposal `N(q_mu, q_sd^2)`: returns `(proposal ratios, posterior ratios)`.
    fn batches(
        lz: f64,
        log_p: impl Fn(f64) -> f64,
        sample_p: impl Fn(&mut Substream) -> f64,
        (q_mu, q_sd): (f64, f64),
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>) {
        let ratio = |x: f64| lz + log_p(x) - log_normal(x, q_mu, q_sd);
        let mut r = rng(seed);
        let prop = (0..N)
            .map(|_| ratio(q_mu + q_sd * r.normal_f64()))
            .collect();
        let post = (0..N).map(|_| ratio(sample_p(&mut r))).collect();
        (prop, post)
    }

    fn assert_recovers(est: &BridgeEstimate, lz: f64) {
        assert!(
            est.log_z_se.is_finite() && est.log_z_se < 0.1,
            "se {}",
            est.log_z_se
        );
        assert!(
            (est.log_z - lz).abs() < 4.0 * est.log_z_se + tolerance(),
            "ln Z {} +- {} vs {lz}",
            est.log_z,
            est.log_z_se
        );
    }

    #[test]
    fn exact_proposal_gives_exact_log_z_in_one_step() {
        let lz = 1.3;
        let (prop, post) = batches(
            lz,
            |x| log_normal(x, 0.5, 2.0),
            |r| 0.5 + 2.0 * r.normal_f64(),
            (0.5, 2.0),
            1,
        );
        let est = bridge_log_evidence(&prop, &post, None).unwrap();
        assert!((est.log_z - lz).abs() < 1e-12, "ln Z {}", est.log_z);
        assert!(est.log_z_se < 1e-12);
        assert!(est.iterations <= 2);
    }

    #[test]
    fn shifted_gaussian_recovers_log_z() {
        let lz = -2.7;
        let (prop, post) = batches(
            lz,
            |x| log_normal(x, 1.0, 0.7),
            |r| 1.0 + 0.7 * r.normal_f64(),
            (0.0, 1.5),
            2,
        );
        let est = bridge_log_evidence(&prop, &post, None).unwrap();
        assert_recovers(&est, lz);
        // Correlated posterior draws (smaller ESS) widen the error bar, not the estimate.
        let half = bridge_log_evidence(&prop, &post, Some(N as f64 / 4.0)).unwrap();
        assert!(half.log_z_se > est.log_z_se);
        assert_recovers(&half, lz);
    }

    #[test]
    fn two_component_mixture_recovers_log_z() {
        let lz = 0.4;
        let (w1, m1, s1, m2, s2): (f64, f64, f64, f64, f64) = (0.3, -2.0, 0.6, 1.5, 0.9);
        let log_p = move |x: f64| {
            log_sum_exp(&[
                w1.ln() + log_normal(x, m1, s1),
                (1.0 - w1).ln() + log_normal(x, m2, s2),
            ])
        };
        let sample_p = move |r: &mut Substream| {
            if r.uniform_f64() < w1 {
                m1 + s1 * r.normal_f64()
            } else {
                m2 + s2 * r.normal_f64()
            }
        };
        let (prop, post) = batches(lz, log_p, sample_p, (0.0, 2.5), 3);
        assert_recovers(&bridge_log_evidence(&prop, &post, None).unwrap(), lz);
    }

    #[test]
    fn from_batches_uses_depth1_is_without_extra_target_evaluations() {
        // 2-D Gaussian target `e^{lz} N(mu, diag(0.8^2, 1.2^2))`.
        let lz = 2.1;
        let (mu, sd) = ([0.5, -1.0], [0.8, 1.2]);
        let lp = move |x: &[f64]| lz + (0..2).map(|k| log_normal(x[k], mu[k], sd[k])).sum::<f64>();
        let target = FnTarget::new(2, lp, move |x: &[f64], g: &mut [f64]| {
            for k in 0..2 {
                g[k] = -(x[k] - mu[k]) / (sd[k] * sd[k]);
            }
            lp(x)
        });
        let q = GaussianProposal::isotropic(vec![0.0, 0.0], 2.0);
        let run = depth1_is(&target, &q, N, 4);
        let mut r = rng(5);
        let draws: Vec<Vec<f64>> = (0..N)
            .map(|_| (0..2).map(|k| mu[k] + sd[k] * r.normal_f64()).collect())
            .collect();
        let log_density: Vec<f64> = draws.iter().map(|y| lp(y)).collect();
        let est = bridge_log_evidence_from_batches(&q, &run, &draws, &log_density, None).unwrap();
        assert_recovers(&est, lz);
        // Bridge sampling is never less precise than the proposal-only IS estimate here.
        assert!(est.log_z_se <= run.log_z_se);
        assert!(matches!(
            bridge_log_evidence_from_batches(&q, &run, &draws, &log_density[1..], None),
            Err(VNextError::InvalidInput(_))
        ));
    }

    #[test]
    fn edge_cases_are_explicit_errors() {
        let ok = [0.0, -1.0, 0.5];
        let invalid =
            |r: Result<BridgeEstimate, VNextError>| matches!(r, Err(VNextError::InvalidInput(_)));
        let numerical =
            |r: Result<BridgeEstimate, VNextError>| matches!(r, Err(VNextError::Numerical(_)));
        assert!(invalid(bridge_log_evidence(&[], &ok, None)));
        assert!(invalid(bridge_log_evidence(&ok, &[], None)));
        assert!(invalid(bridge_log_evidence(&[f64::NAN, 0.0], &ok, None)));
        assert!(invalid(bridge_log_evidence(&ok, &[0.0, f64::NAN], None)));
        assert!(invalid(bridge_log_evidence(&ok, &ok, Some(0.0))));
        assert!(invalid(bridge_log_evidence(&ok, &ok, Some(f64::INFINITY))));
        // No proposal draw lands on the target's support.
        assert!(numerical(bridge_log_evidence(
            &[f64::NEG_INFINITY; 3],
            &ok,
            None
        )));
        // No posterior draw lies in the proposal's support.
        assert!(numerical(bridge_log_evidence(
            &ok,
            &[f64::INFINITY; 3],
            None
        )));
        // Partial support mismatch is legitimate: those draws just carry no bridge mass.
        let mixed = bridge_log_evidence(&[0.0, f64::NEG_INFINITY], &[0.0, f64::INFINITY], None);
        assert!(mixed.is_ok_and(|e| e.log_z.is_finite()));
    }
}

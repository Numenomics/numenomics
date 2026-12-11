//! BayesFlow / TailFlow-SBI exact importance-weighted debiasing bridge.
//!
//! Wraps any amortized neural posterior `q_phi(theta | y)` implementing
//! [`numenomics_sbi::ExternalProposalAdapter`] in a defensive mixture:
//!
//! ```text
//! q_def(theta) = (1 - lambda) * q_phi(theta | y) + lambda * t_nu(theta)
//! ```
//!
//! where `lambda = contract.alpha` (the user's tail-insurance price) and `nu > 2` (default `3`,
//! the smallest integer degree of freedom with finite proposal variance). Passing `q_def` as
//! `TceConfig::q0` into [`crate::tce::run_tce`] turns an approximate, potentially overconfident
//! amortized neural posterior into **exact pi-invariant posterior draws with F-11 unbiased
//! evidence** `ln Z` and certified PSIS `k_hat` / split-conformal diagnostics.
//!
//! Because `q_def(theta) >= lambda * t_nu(theta)` everywhere, the importance weight ratio
//! satisfies the uniform Hesterberg (1995) bound `pi(theta) / q_def(theta) <= lambda^{-1} * (pi(theta) / t_nu(theta))`,
//! guaranteeing finite second moment / chi^2 whenever `t_nu` dominates the target tails.

use std::sync::Arc;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_sbi::{ExternalProposalAdapter, ProposalContext, SplitConformalCalibrator};

use crate::error::VNextError;
use crate::num::logsumexp;
use crate::sampling;
use crate::target::Target;
use crate::tce::proposal::{GaussianProposal, Proposal, StudentTProposal};
use crate::tce::{TceConfig, TceOutput, run_tce};

/// Defensive mixture proposal `q_def(theta) = (1 - lambda) q_phi(theta | y) + lambda t_nu(theta)`
/// bridging any [`ExternalProposalAdapter`] (BayesFlow, TailFlow-SBI, etc.) to [`Proposal`].
pub struct DefensiveSbiProposal<A> {
    adapter: Arc<A>,
    y_obs: Vec<f64>,
    tail: StudentTProposal,
    lambda: f64,
    log_one_minus_lambda: f64,
    log_lambda: f64,
}

impl<A> Clone for DefensiveSbiProposal<A> {
    fn clone(&self) -> Self {
        Self {
            adapter: Arc::clone(&self.adapter),
            y_obs: self.y_obs.clone(),
            tail: self.tail.clone(),
            lambda: self.lambda,
            log_one_minus_lambda: self.log_one_minus_lambda,
            log_lambda: self.log_lambda,
        }
    }
}

impl<A> core::fmt::Debug for DefensiveSbiProposal<A> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DefensiveSbiProposal")
            .field("dim", &self.tail.dim())
            .field("lambda", &self.lambda)
            .finish_non_exhaustive()
    }
}

impl<A: ExternalProposalAdapter + Send + Sync> DefensiveSbiProposal<A> {
    /// Construct a defensive mixture `(1 - lambda) q_phi(. | y_obs) + lambda t_nu(.)`.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if dimensions mismatch or `lambda` is not in `(0, 1)`.
    pub fn new(
        adapter: Arc<A>,
        y_obs: Vec<f64>,
        tail: StudentTProposal,
        lambda: f64,
    ) -> Result<Self, VNextError> {
        if adapter.dim() != tail.dim() {
            return Err(VNextError::InvalidInput(format!(
                "SBI adapter dim {} != tail dim {}",
                adapter.dim(),
                tail.dim()
            )));
        }
        if !(lambda.is_finite() && lambda > 0.0 && lambda < 1.0) {
            return Err(VNextError::InvalidInput(format!(
                "defensive mixture weight lambda must be in (0, 1), got {lambda}"
            )));
        }
        Ok(Self {
            adapter,
            y_obs,
            tail,
            lambda,
            log_one_minus_lambda: (1.0 - lambda).ln(),
            log_lambda: lambda.ln(),
        })
    }

    /// Construct a defensive mixture by estimating the `t_nu` location and diagonal scale
    /// from `n_pilot` draws of `adapter` conditioned on `y_obs`.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if `nu <= 2.0`, `n_pilot < 2`, or `lambda` is invalid.
    pub fn from_adapter_pilot(
        adapter: Arc<A>,
        y_obs: Vec<f64>,
        lambda: f64,
        nu: f64,
        n_pilot: usize,
        seed: u64,
    ) -> Result<Self, VNextError> {
        if !(nu.is_finite() && nu > 2.0) {
            return Err(VNextError::InvalidInput(format!(
                "Student-t tail degrees of freedom must satisfy nu > 2, got {nu}"
            )));
        }
        if n_pilot < 2 {
            return Err(VNextError::InvalidInput(
                "need at least 2 pilot draws to estimate defensive tail scale".into(),
            ));
        }
        let mut rng = sampling::stream(
            seed,
            PhaseDomain::Pilot,
            0,
            sampling::StreamTag::Proposal,
            0,
        );
        let draws = adapter
            .sample(n_pilot, ProposalContext::global(&y_obs), &mut rng)
            .map_err(|e| VNextError::InvalidInput(format!("SBI pilot sampling failed: {e}")))?;
        let d = adapter.dim();
        let mut mean = vec![0.0; d];
        for s in &draws {
            for j in 0..d {
                mean[j] += s[j];
            }
        }
        let inv_n = 1.0 / draws.len() as f64;
        for m in &mut mean {
            *m *= inv_n;
        }
        let mut var = vec![0.0; d];
        let inv_nm1 = 1.0 / (draws.len() - 1) as f64;
        for s in &draws {
            for j in 0..d {
                let diff = s[j] - mean[j];
                var[j] += diff * diff;
            }
        }
        let mut chol = vec![0.0; d * d];
        for j in 0..d {
            let v = var[j] * inv_nm1;
            let sd = if v.is_finite() && v > 0.0 {
                v.sqrt()
            } else {
                1.0
            };
            chol[j * d + j] = sd;
        }
        let core = GaussianProposal::from_chol(mean, chol);
        let tail = StudentTProposal::new(core, nu);
        Self::new(adapter, y_obs, tail, lambda)
    }

    /// Defensive mixture weight `lambda`.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Uniform Hesterberg density-ratio bound factor `1 / lambda`:
    /// `pi(theta) / q_def(theta) <= (1 / lambda) * (pi(theta) / t_nu(theta))`.
    pub fn uniform_weight_bound_factor(&self) -> f64 {
        self.lambda.recip()
    }

    /// Raw amortized neural posterior log-density `ln q_phi(x | y_obs)`.
    pub fn raw_log_prob(&self, x: &[f64]) -> f64 {
        self.adapter
            .log_prob(x, ProposalContext::global(&self.y_obs))
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Heavy-tailed defensive component log-density `ln t_nu(x)`.
    pub fn tail_log_prob(&self, x: &[f64]) -> f64 {
        self.tail.log_prob(x)
    }

    fn raw_log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let f0 = self.raw_log_prob(x);
        if !f0.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let mut xp = x.to_vec();
        for i in 0..x.len() {
            let h = f64::EPSILON.cbrt() * x[i].abs().max(1.0);
            xp[i] = x[i] + h;
            let fp = self.raw_log_prob(&xp);
            xp[i] = x[i] - h;
            let fm = self.raw_log_prob(&xp);
            xp[i] = x[i];
            let g = (fp - fm) / (2.0 * h);
            grad[i] = if g.is_finite() { g } else { 0.0 };
        }
        f0
    }
}

impl<A: ExternalProposalAdapter + Send + Sync> Proposal for DefensiveSbiProposal<A> {
    fn dim(&self) -> usize {
        self.tail.dim()
    }

    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        if sampling::categorical(rng, &[1.0 - self.lambda, self.lambda]) == 1 {
            self.tail.sample(rng)
        } else {
            self.adapter
                .sample(1, ProposalContext::global(&self.y_obs), rng)
                .ok()
                .and_then(|mut v| v.pop())
                .unwrap_or_else(|| self.tail.sample(rng))
        }
    }

    fn log_prob(&self, x: &[f64]) -> f64 {
        let t0 = self.log_one_minus_lambda + self.raw_log_prob(x);
        let t1 = self.log_lambda + self.tail.log_prob(x);
        logsumexp(&[t0, t1])
    }

    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = x.len();
        let mut g0 = vec![0.0; d];
        let mut g1 = vec![0.0; d];
        let t0 = self.log_one_minus_lambda + self.raw_log_prob_grad(x, &mut g0);
        let t1 = self.log_lambda + self.tail.log_prob_grad(x, &mut g1);
        let lse = logsumexp(&[t0, t1]);
        if !lse.is_finite() {
            grad[..d].fill(0.0);
            return f64::NEG_INFINITY;
        }
        let r0 = (t0 - lse).exp();
        let r1 = (t1 - lse).exp();
        for i in 0..d {
            grad[i] = r0 * g0[i] + r1 * g1[i];
        }
        lse
    }
}

/// Output of exact TCE debiasing of an amortized SBI proposal `q_phi(. | y_obs)`.
#[derive(Debug)]
pub struct SbiDebiasResult {
    /// Full TCE output (exact pi-invariant posterior draws, unbiased `log_z`, PSIS `k_hat`).
    pub tce: TceOutput,
    /// Defensive mixture weight `lambda` used in `q_def`.
    pub lambda: f64,
    /// Certified PSIS Pareto `k_hat` of the pilot IS weights.
    pub psis_k_hat: Option<f64>,
    /// Mean proper log score `E_pi[ln q_phi(theta | y_obs)]` of the raw amortized posterior.
    pub raw_log_score: f64,
    /// Mean proper log score `E_pi[ln q_def(theta | y_obs)]` of the defensive mixture.
    pub debiased_log_score: f64,
    /// Estimated `KL(pi || q_phi) - ln Z = E_pi[ln p_tilde(theta) - ln q_phi(theta | y_obs)]`.
    pub raw_kl_minus_log_z: f64,
    /// Estimated `KL(pi || q_def) - ln Z = E_pi[ln p_tilde(theta) - ln q_def(theta | y_obs)]`.
    pub debiased_kl_minus_log_z: f64,
    /// Finite-sample split-conformal threshold on `-ln q_def(theta)` at level `contract.alpha`.
    pub conformal_threshold: Option<f64>,
}

/// Debias an amortized neural posterior `adapter` against an evaluable `target` by wrapping it
/// in `q_def = (1 - lambda) q_phi + lambda t_nu` (with `lambda = cfg.contract.alpha`) and
/// running [`run_tce`] with `TceConfig::q0 = Some(q_def)`.
///
/// # Errors
/// Propagates proposal validation and TCE execution errors.
pub fn debias_sbi_with_tce<A: ExternalProposalAdapter + Send + Sync + 'static>(
    target: &dyn Target,
    adapter: Arc<A>,
    y_obs: Vec<f64>,
    cfg: &TceConfig,
    tail: StudentTProposal,
) -> Result<SbiDebiasResult, VNextError> {
    let lambda = cfg.contract.alpha;
    let q_def = DefensiveSbiProposal::new(adapter, y_obs, tail, lambda)?;
    let mut tce_cfg = cfg.clone();
    tce_cfg.q0 = Some(Arc::new(q_def.clone()));
    let tce = run_tce(target, &tce_cfg)?;

    let n = tce.draws.len();
    let mut raw_score_sum = 0.0;
    let mut def_score_sum = 0.0;
    let mut lp_sum = 0.0;
    let mut scores_for_conformal = Vec::with_capacity(n);

    for theta in &tce.draws {
        let lq_raw = q_def.raw_log_prob(theta);
        let lq_def = q_def.log_prob(theta);
        let lp = target.log_density(theta);
        raw_score_sum += lq_raw;
        def_score_sum += lq_def;
        lp_sum += lp;
        if lq_def.is_finite() {
            scores_for_conformal.push(-lq_def);
        }
    }

    let inv_n = if n > 0 { 1.0 / n as f64 } else { 0.0 };
    let raw_log_score = raw_score_sum * inv_n;
    let debiased_log_score = def_score_sum * inv_n;
    let mean_lp = lp_sum * inv_n;
    let raw_kl_minus_log_z = mean_lp - raw_log_score;
    let debiased_kl_minus_log_z = mean_lp - debiased_log_score;

    let conformal_threshold = if scores_for_conformal.len() >= 2 {
        SplitConformalCalibrator::from_scores(&scores_for_conformal, cfg.contract.alpha)
            .ok()
            .map(|c| c.summary().threshold)
    } else {
        None
    };

    Ok(SbiDebiasResult {
        psis_k_hat: tce.pilot_k_hat,
        tce,
        lambda,
        raw_log_score,
        debiased_log_score,
        raw_kl_minus_log_z,
        debiased_kl_minus_log_z,
        conformal_threshold,
    })
}

/// Likelihood-free / weight-only diagnostics for an amortized SBI proposal when exact
/// importance log-ratios `ln(pi_tilde / q)` are available.
#[derive(Clone, Debug, PartialEq)]
pub struct SbiWeightDiagnostics {
    /// PSIS Pareto `k_hat` (`< 0.5` finite variance, `< 0.7` reliable).
    pub k_hat: Option<f64>,
    /// Effective sample size `1 / sum_i w_i^2` of normalized weights.
    pub ess: f64,
    /// Split-conformal threshold on `-ln q` / log-ratio nonconformity scores.
    pub conformal_threshold: Option<f64>,
}

/// Compute PSIS `k_hat`, ESS, and split-conformal threshold from importance log-ratios.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if `log_ratios` is empty or `alpha` is not in `(0, 1)`.
pub fn diagnose_sbi_weights(
    log_ratios: &[f64],
    alpha: f64,
) -> Result<SbiWeightDiagnostics, VNextError> {
    if log_ratios.is_empty() {
        return Err(VNextError::InvalidInput("empty log_ratios".into()));
    }
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(VNextError::InvalidInput(format!(
            "alpha must be in (0, 1), got {alpha}"
        )));
    }
    let psis = compute_hz_psis(log_ratios, TiedWeightsPolicy::Undefined);
    let max_lr = log_ratios
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum_w = 0.0;
    let mut sum_w2 = 0.0;
    for &lr in log_ratios {
        if lr.is_finite() {
            let w = (lr - max_lr).exp();
            sum_w += w;
            sum_w2 += w * w;
        }
    }
    let ess = if sum_w > 0.0 && sum_w2 > 0.0 {
        (sum_w * sum_w) / sum_w2
    } else {
        0.0
    };
    let finite_neg: Vec<f64> = log_ratios
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .map(|x| -x)
        .collect();
    let conformal_threshold = if finite_neg.len() >= 2 {
        SplitConformalCalibrator::from_scores(&finite_neg, alpha)
            .ok()
            .map(|c| c.summary().threshold)
    } else {
        None
    };
    Ok(SbiWeightDiagnostics {
        k_hat: psis.k_hat,
        ess,
        conformal_threshold,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::laws::{HardwareProfile, RequestedTier, UserContract};
    use crate::num::HALF_LN_2PI;
    use crate::target::FnTarget;
    use numenomics_sbi::SbiError;

    /// A misspecified, overconfident amortized neural posterior `N(mu_hat, sigma_hat^2 I)`
    /// whose mean is shifted and scale is too narrow (light tails relative to the target).
    struct OverconfidentMockSbi {
        mean: Vec<f64>,
        sigma: f64,
    }

    impl ExternalProposalAdapter for OverconfidentMockSbi {
        fn dim(&self) -> usize {
            self.mean.len()
        }

        fn sample(
            &self,
            n: usize,
            _context: ProposalContext<'_>,
            rng: &mut Substream,
        ) -> Result<Vec<Vec<f64>>, SbiError> {
            let d = self.mean.len();
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let z = sampling::std_normal_vec(rng, d);
                out.push(
                    self.mean
                        .iter()
                        .zip(z)
                        .map(|(m, zi)| m + self.sigma * zi)
                        .collect(),
                );
            }
            Ok(out)
        }

        fn log_prob(&self, theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
            let d = self.mean.len() as f64;
            let q: f64 = theta
                .iter()
                .zip(&self.mean)
                .map(|(x, m)| {
                    let z = (x - m) / self.sigma;
                    z * z
                })
                .sum();
            Some(-0.5 * q - d * (self.sigma.ln() + HALF_LN_2PI))
        }

        fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
            None
        }
    }

    #[test]
    fn uniform_density_ratio_bound_holds_everywhere() {
        let adapter = Arc::new(OverconfidentMockSbi {
            mean: vec![0.0, 0.0],
            sigma: 0.25,
        });
        let core = GaussianProposal::isotropic(vec![0.0, 0.0], 1.5);
        let tail = StudentTProposal::new(core, 3.0);
        let lambda = 0.1;
        let q_def = DefensiveSbiProposal::new(adapter, vec![], tail, lambda).unwrap();

        // Far in the tail, q_phi is ~0 while q_def >= lambda * t_3, so log q_def >= ln(lambda) + ln(t_3).
        for r in [0.5_f64, 3.0, 8.0, 20.0] {
            let x = vec![r, -0.5 * r];
            let lq_def = q_def.log_prob(&x);
            let lq_tail = q_def.tail_log_prob(&x);
            assert!(
                lq_def >= lambda.ln() + lq_tail - 1e-12,
                "failed bound at r={r}: lq_def={lq_def}, bound={}",
                lambda.ln() + lq_tail
            );
        }
    }

    #[test]
    fn exact_debiasing_of_overconfident_sbi_recovers_target_and_improves_kl() {
        // True target: 2D standard normal N(0, I), exact ln Z = 0.0.
        // Misspecified amortized posterior: N([1.5, -1.0], 0.3^2 I) (shifted & overconfident).
        let d = 2;
        let target = FnTarget::new(
            d,
            move |x| {
                let mut lp = -0.5 * d as f64 * (2.0 * core::f64::consts::PI).ln();
                for &xi in x {
                    lp -= 0.5 * xi * xi;
                }
                lp
            },
            move |x, g| {
                let mut lp = -0.5 * d as f64 * (2.0 * core::f64::consts::PI).ln();
                for i in 0..d {
                    lp -= 0.5 * x[i] * x[i];
                    g[i] = -x[i];
                }
                lp
            },
        );

        let adapter = Arc::new(OverconfidentMockSbi {
            mean: vec![1.5, -1.0],
            sigma: 0.3,
        });
        let core = GaussianProposal::isotropic(vec![0.0, 0.0], 2.0);
        let tail = StudentTProposal::new(core, 3.0);

        let contract = UserContract {
            epsilon: 0.1,
            alpha: 0.1,
            budget_evals: 200_000,
            target_tier: RequestedTier::T0,
            seed: 0x5B10_0001,
            ..UserContract::default()
        };
        let cfg = TceConfig::new(contract, HardwareProfile::multicore(1.0, 1, 64, 1024));
        let res = debias_sbi_with_tce(&target, adapter, vec![0.0], &cfg, tail).unwrap();

        // 1. Unbiased evidence ln Z ~ 0.0 within error bars.
        assert!(res.tce.evidence_complete);
        assert!(
            res.tce.log_z.abs() < 0.15,
            "expected log_z ~ 0.0, got {} +/- {}",
            res.tce.log_z,
            res.tce.log_z_se
        );

        // 2. Exact posterior mean ~ [0, 0] (raw SBI was [1.5, -1.0]).
        assert!(
            res.tce.mean[0].abs() < 0.25 && res.tce.mean[1].abs() < 0.25,
            "debiased mean should be near [0, 0], got {:?}",
            res.tce.mean
        );

        // 3. Strictly better proper log score / lower KL than raw overconfident q_phi.
        assert!(
            res.debiased_log_score > res.raw_log_score,
            "expected debiased_log_score ({}) > raw_log_score ({})",
            res.debiased_log_score,
            res.raw_log_score
        );
        assert!(
            res.debiased_kl_minus_log_z < res.raw_kl_minus_log_z,
            "expected debiased KL ({}) < raw KL ({})",
            res.debiased_kl_minus_log_z,
            res.raw_kl_minus_log_z
        );
    }
}

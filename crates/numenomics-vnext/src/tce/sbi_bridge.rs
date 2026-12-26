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

use std::sync::{Arc, Mutex};

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_sbi::{ExternalProposalAdapter, ProposalContext, SplitConformalCalibrator};

use crate::error::VNextError;
use crate::sampling;
use crate::target::Target;
use crate::tce::proposal::{GaussianProposal, Proposal, StudentTProposal};
use crate::tce::{TceConfig, TceOutput, run_tce};
use numenomics_core::special::log_sum_exp;

/// Defensive mixture proposal `q_def(theta) = (1 - lambda) q_phi(theta | y) + lambda t_nu(theta)`
/// bridging any [`ExternalProposalAdapter`] (BayesFlow, TailFlow-SBI, etc.) to [`Proposal`].
pub struct DefensiveSbiProposal<A> {
    adapter: Arc<A>,
    y_obs: Vec<f64>,
    tail: StudentTProposal,
    lambda: f64,
    log_one_minus_lambda: f64,
    log_lambda: f64,
    fault: Arc<Mutex<Option<String>>>,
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
            fault: Arc::clone(&self.fault),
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
        // Verify that the adapter provides an evaluable normalized density.
        // Without a normalized `log_prob`, the defensive mixture density does not match
        // the sampling distribution and breaks F-11 unbiasedness.
        let probe = &tail.core.mean;
        match adapter.log_prob(probe, ProposalContext::global(&y_obs)) {
            None => {
                return Err(VNextError::InvalidInput(
                    "SBI adapter does not provide an evaluable normalized log_prob; cannot form an unbiased defensive mixture".into(),
                ));
            }
            Some(lp) if lp.is_nan() || lp == f64::INFINITY => {
                return Err(VNextError::InvalidInput(format!(
                    "SBI adapter returned invalid log_prob ({lp}) at probe point"
                )));
            }
            Some(_) => {}
        }
        Ok(Self {
            adapter,
            y_obs,
            tail,
            lambda,
            log_one_minus_lambda: (1.0 - lambda).ln(),
            log_lambda: lambda.ln(),
            fault: Arc::new(Mutex::new(None)),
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

    fn record_fault(&self, msg: String) {
        if let Ok(mut guard) = self.fault.lock()
            && guard.is_none()
        {
            *guard = Some(msg);
        }
    }

    /// Return an error if any adapter sampling or density-evaluation failure occurred
    /// during proposal use (which would invalidate mixture weights or F-11 unbiasedness).
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] containing the first recorded adapter fault.
    pub fn check_fault(&self) -> Result<(), VNextError> {
        if let Ok(guard) = self.fault.lock()
            && let Some(msg) = guard.as_ref()
        {
            return Err(VNextError::InvalidInput(msg.clone()));
        }
        Ok(())
    }

    /// Fallible draw from the defensive mixture `(1 - lambda) q_phi + lambda t_nu`.
    /// Never silently substitutes a tail draw when `adapter.sample` fails.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if the adapter fails to sample or returns a
    /// wrong-dimension draw.
    pub fn try_sample(&self, rng: &mut Substream) -> Result<Vec<f64>, VNextError> {
        if sampling::categorical(rng, &[1.0 - self.lambda, self.lambda]) == 1 {
            Ok(self.tail.sample(rng))
        } else {
            let draw = self
                .adapter
                .sample(1, ProposalContext::global(&self.y_obs), rng)
                .map_err(|e| VNextError::InvalidInput(format!("SBI adapter sampling failed: {e}")))?
                .pop()
                .ok_or_else(|| {
                    VNextError::InvalidInput("SBI adapter returned zero draws".into())
                })?;
            if draw.len() != self.tail.dim() {
                return Err(VNextError::InvalidInput(format!(
                    "SBI adapter returned draw of dim {}, expected {}",
                    draw.len(),
                    self.tail.dim()
                )));
            }
            Ok(draw)
        }
    }

    /// Fallible raw amortized neural posterior log-density `ln q_phi(x | y_obs)`.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] if the adapter returns `None` (density
    /// unavailable), `NaN`, or `+infinity`.
    pub fn try_raw_log_prob(&self, x: &[f64]) -> Result<f64, VNextError> {
        match self
            .adapter
            .log_prob(x, ProposalContext::global(&self.y_obs))
        {
            Some(lp) if !lp.is_nan() && lp != f64::INFINITY => Ok(lp),
            Some(lp) => Err(VNextError::InvalidInput(format!(
                "SBI adapter returned invalid log_prob ({lp})"
            ))),
            None => Err(VNextError::InvalidInput(
                "SBI adapter log_prob returned None (density unavailable)".into(),
            )),
        }
    }

    /// Raw amortized neural posterior log-density `ln q_phi(x | y_obs)`.
    /// Records a fault and returns `NaN` if the adapter density is unavailable or invalid.
    pub fn raw_log_prob(&self, x: &[f64]) -> f64 {
        match self.try_raw_log_prob(x) {
            Ok(lp) => lp,
            Err(e) => {
                self.record_fault(e.to_string());
                f64::NAN
            }
        }
    }

    /// Heavy-tailed defensive component log-density `ln t_nu(x)`.
    pub fn tail_log_prob(&self, x: &[f64]) -> f64 {
        self.tail.log_prob(x)
    }

    fn raw_log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let f0 = self.raw_log_prob(x);
        if f0.is_nan() {
            grad.fill(f64::NAN);
            return f64::NAN;
        }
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
            if fp.is_nan() || fm.is_nan() {
                grad.fill(f64::NAN);
                return f64::NAN;
            }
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
        match self.try_sample(rng) {
            Ok(draw) => draw,
            Err(e) => {
                self.record_fault(e.to_string());
                vec![f64::NAN; self.tail.dim()]
            }
        }
    }

    fn log_prob(&self, x: &[f64]) -> f64 {
        let raw = self.raw_log_prob(x);
        if raw.is_nan() {
            return f64::NAN;
        }
        let t0 = self.log_one_minus_lambda + raw;
        let t1 = self.log_lambda + self.tail.log_prob(x);
        log_sum_exp(&[t0, t1])
    }

    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = x.len();
        let mut g0 = vec![0.0; d];
        let mut g1 = vec![0.0; d];
        let raw = self.raw_log_prob_grad(x, &mut g0);
        if raw.is_nan() {
            grad[..d].fill(f64::NAN);
            return f64::NAN;
        }
        let t0 = self.log_one_minus_lambda + raw;
        let t1 = self.log_lambda + self.tail.log_prob_grad(x, &mut g1);
        let lse = log_sum_exp(&[t0, t1]);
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
    let tce_res = run_tce(target, &tce_cfg);
    // Always surface any SBI adapter sampling/density fault before returning a downstream
    // TCE error or (worse) a silently corrupted result.
    q_def.check_fault()?;
    let tce = tce_res?;

    let n = tce.draws.len();
    let mut raw_score_sum = 0.0;
    let mut def_score_sum = 0.0;
    let mut lp_sum = 0.0;
    let mut scores_for_conformal = Vec::with_capacity(n);

    for theta in &tce.draws {
        let lq_raw = q_def.try_raw_log_prob(theta)?;
        let lq_def = q_def.log_prob(theta);
        q_def.check_fault()?;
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
    if log_ratios.iter().any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err(VNextError::InvalidInput(
            "log_ratios must not contain NaN or +infinity".into(),
        ));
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
    use crate::target::FnTarget;
    use numenomics_core::special::HALF_LN_2PI;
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

    struct NoDensityMockSbi {
        dim: usize,
    }

    impl ExternalProposalAdapter for NoDensityMockSbi {
        fn dim(&self) -> usize {
            self.dim
        }

        fn sample(
            &self,
            n: usize,
            _context: ProposalContext<'_>,
            rng: &mut Substream,
        ) -> Result<Vec<Vec<f64>>, SbiError> {
            Ok((0..n)
                .map(|_| sampling::std_normal_vec(rng, self.dim))
                .collect())
        }

        fn log_prob(&self, _theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
            None
        }

        fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
            None
        }
    }

    struct FailingSampleMockSbi {
        dim: usize,
    }

    impl ExternalProposalAdapter for FailingSampleMockSbi {
        fn dim(&self) -> usize {
            self.dim
        }

        fn sample(
            &self,
            _n: usize,
            _context: ProposalContext<'_>,
            _rng: &mut Substream,
        ) -> Result<Vec<Vec<f64>>, SbiError> {
            Err(SbiError::InvalidConfig {
                detail: "mock adapter sample failure".into(),
            })
        }

        fn log_prob(&self, theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
            let q: f64 = theta.iter().map(|x| x * x).sum();
            Some(-0.5 * q - self.dim as f64 * HALF_LN_2PI)
        }

        fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
            None
        }
    }

    #[test]
    fn unavailable_log_prob_is_rejected_not_treated_as_zero_density() {
        let adapter = Arc::new(NoDensityMockSbi { dim: 2 });
        let core = GaussianProposal::isotropic(vec![0.0, 0.0], 1.5);
        let tail = StudentTProposal::new(core, 3.0);
        let err = DefensiveSbiProposal::new(adapter, vec![], tail, 0.1)
            .expect_err("adapter with log_prob == None must be rejected");
        assert!(matches!(err, VNextError::InvalidInput(_)), "got {err:?}");
    }

    #[test]
    fn adapter_sampling_failure_is_propagated_never_substituted_with_tail() {
        let adapter = Arc::new(FailingSampleMockSbi { dim: 2 });
        let core = GaussianProposal::isotropic(vec![0.0, 0.0], 1.5);
        let tail = StudentTProposal::new(core, 3.0);
        let q_def = DefensiveSbiProposal::new(Arc::clone(&adapter), vec![], tail.clone(), 0.05)
            .expect("valid density adapter constructs");

        // Direct try_sample fails once the (1 - lambda) = 0.95 branch is drawn.
        let mut rng = sampling::stream(
            0xFA11_0001,
            PhaseDomain::Pilot,
            0,
            sampling::StreamTag::Proposal,
            0,
        );
        let mut saw_err = false;
        for _ in 0..32 {
            if q_def.try_sample(&mut rng).is_err() {
                saw_err = true;
                break;
            }
        }
        assert!(saw_err, "expected try_sample to propagate adapter failure");

        // End-to-end debias_sbi_with_tce must also return Err rather than silently using tail draws.
        let target = FnTarget::new(
            2,
            |x| -0.5 * (x[0] * x[0] + x[1] * x[1]) - 2.0 * HALF_LN_2PI,
            |x, g| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1]) - 2.0 * HALF_LN_2PI
            },
        );
        let contract = UserContract {
            epsilon: 0.1,
            alpha: 0.05,
            budget_evals: 20_000,
            target_tier: RequestedTier::T0,
            seed: 0xFA11_0002,
            ..UserContract::default()
        };
        let cfg = TceConfig::new(contract, HardwareProfile::multicore(1.0, 1, 64, 1024));
        let err = debias_sbi_with_tce(&target, adapter, vec![], &cfg, tail)
            .expect_err("failing adapter must error out of debias_sbi_with_tce");
        assert!(
            err.to_string().contains("sampling failed"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn diagnose_sbi_weights_rejects_nan_and_pos_inf_but_allows_neg_inf() {
        assert!(diagnose_sbi_weights(&[0.0, 0.0, f64::INFINITY], 0.1).is_err());
        assert!(diagnose_sbi_weights(&[0.0, f64::NAN, 0.0], 0.1).is_err());

        // -inf represents zero weight and is valid.
        let diag = diagnose_sbi_weights(&[0.0, 0.0, f64::NEG_INFINITY], 0.1)
            .expect("-inf zero-weight entry should be allowed");
        assert!((diag.ess - 2.0).abs() < 1e-12, "got ess={}", diag.ess);
    }
}

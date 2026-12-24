//! Tier-`T0` evidence: `L`-lag coupled HMC (Jacob, O'Leary & Atchadé 2020; Heng & Jacob
//! 2019; Biswas, Jacob & Vanetti 2019).
//!
//! The coupled kernel is the mixture, with one common coin, of
//! * a **reflection-maximal coupled random-walk Metropolis** move (probability `gamma`,
//!   scale `2.38 / sqrt(d)` in metric-whitened units), which makes exact meetings
//!   possible,
//! * a **maximally-coupled independence** move (MCI, a frozen share of the `gamma`
//!   meeting share): one common proposal `Y ~ q0 = pi0` and one common uniform
//!   `U ~ Unif(0, 1)` drive both independence-MH marginals, so the pair meets exactly
//!   whenever `U < min(alpha_x, alpha_y)` with `alpha_* = min(1, w(Y)/w(.))`,
//!   `w = pi_tilde / q0`. The common `Y` is evaluated once and shared by both chains
//!   (one evaluation versus the reflection branch's two), each marginal is exactly the
//!   IMH kernel, and under a domination certificate `w <= Mbar` the meeting probability
//!   per attempt is at least `1 / Mbar` (Lean `CascadeVNext.Phase3MciBarker`), and
//! * **common-random-number HMC** (same momentum, same uniform), which contracts the pair.
//!
//! The MCI-versus-reflection share is an efficiency-only choice frozen before any
//! production pair runs: it is selected by hazard-per-evaluation lower confidence bounds
//! ([`select_imh_share`], Jeffreys Beta quantiles at the caller's `alpha`) or, when `q0`
//! carries a [`DominationCertificate`](crate::tce::proposal::DominationCertificate), by
//! the population floor `1 / Mbar` with no pilot coupling run at all. Every frozen share
//! keeps both marginals exactly `pi`-invariant, so the estimator below stays unbiased
//! (F-11) for every share; the share only moves the meeting time `tau`.
//!
//! Each marginal chain is a `pi`-invariant mixture kernel, so the time average
//! `H_{k:m} = (m-k+1)^{-1} sum_{l=k}^{m} H_l` of the lag-`L` estimators
//! `H_l = h(X_l) + sum_{j>=1} (h(X_{l+jL}) - h(Y_{l+(j-1)L}))` is an **unbiased** estimator of
//! `E_pi[h]` for every pair. The difference at time `t` enters `H_l` iff `t - l` is a
//! positive multiple of `L`, so
//! `H_{k:m} = MCMC_{k:m} + sum_{t=k+L}^{tau-1} c(t) / (m-k+1) (h(X_t) - h(Y_{t-L}))` with
//! `c(t) = #{l in [k, m] : l <= t - L, L | t - l}` ([`bias_correction_weight`]); and
//! under the lagged coupling theorem's hypotheses,
//! `TV(pi_t, pi) <= E[max(0, ceil((tau - L - t) / L))]`. Only the population expectation
//! bounds TV. The sample mean can vanish even when both chains miss a distant mode.
//!
//! Pairs that hit the iteration cap are kept as [`CoupledPairState`]s (censored) and can be
//! resumed with [`resume_coupled`] — the estimator is only reported unbiased once every
//! pair has met.

use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

use crate::num::{mean, variance};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::hmc::{Metric, Point, TargetPotential, hmc_transition};
use crate::tce::proposal::{DominationCertificate, Proposal};

/// Coupled-HMC configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledConfig {
    /// Lag `L >= 1`.
    pub lag: usize,
    /// Burn-in `k` of the estimator.
    pub k: usize,
    /// Last time `m >= k` of the estimator.
    pub m: usize,
    /// HMC step size (tuned upstream by the TCE).
    pub eps: f64,
    /// HMC leapfrog steps.
    pub n_steps: usize,
    /// HMC metric (`M^{-1}`).
    pub metric: Metric,
    /// Probability `gamma` of the coupled-RWM component.
    pub rwm_prob: f64,
    /// Frozen share of the meeting component (`gamma`) allocated to the maximally-coupled
    /// independence kernel instead of reflection-RWM, in `[0, 1]`. `0` requests the
    /// reflection branch unless `pi0` carries a domination certificate, in which case
    /// [`resolve_imh_share`] substitutes the hazard-selected endpoint (`1` when the
    /// certified floor `1 / Mbar` beats the reflection lower bound). Efficiency only:
    /// every frozen share is exactly `pi`-invariant in both marginals.
    pub imh_share: f64,
    /// Number of independent pairs.
    pub n_pairs: usize,
    /// Per-pair iteration cap (censoring time).
    pub max_iters: usize,
    /// Seed.
    pub seed: u64,
}

impl CoupledConfig {
    pub(crate) fn default_rwm_prob(lag: usize) -> f64 {
        1.0 / (1.0 + lag.max(1) as f64)
    }

    /// Defaults from the TCE's tuned kernel: `gamma = 1 / (1 + L)` (one RWM attempt per lag
    /// window on average), `m = 10 k` (Jacob et al.'s efficiency recommendation).
    pub fn from_kernel(
        eps: f64,
        n_steps: usize,
        metric: Metric,
        lag: usize,
        k: usize,
        n_pairs: usize,
        seed: u64,
    ) -> Self {
        let lag = lag.max(1);
        Self {
            lag,
            k,
            m: 10 * k.max(1),
            eps,
            n_steps,
            metric,
            rwm_prob: Self::default_rwm_prob(lag),
            imh_share: 0.0,
            n_pairs,
            max_iters: 1000_usize.saturating_mul(k.max(1).saturating_add(lag)),
            seed,
        }
    }

    /// Freeze the MCI share of the meeting component at `share` (clamped to `[0, 1]`;
    /// non-finite requests cleanly to `0`, the reflection branch). The share must be
    /// fixed from pilot quantities before production pairs start (F-11).
    #[must_use]
    pub fn with_imh_share(mut self, share: f64) -> Self {
        self.imh_share = if share.is_finite() {
            share.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }
}

/// Regularized incomplete beta `I_x(a, b)` (Lentz continued fraction, as in
/// `tce/hier.rs`), used for Jeffreys Beta quantiles of meeting rates.
fn reg_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_bt = crate::num::lgamma(a + b) - crate::num::lgamma(a) - crate::num::lgamma(b)
        + a * x.ln()
        + b * (1.0 - x).ln();
    let bt = log_bt.exp();
    let cf = |x: f64, a: f64, b: f64| -> f64 {
        let tiny = 1e-30;
        let qab = a + b;
        let qap = a + 1.0;
        let qam = a - 1.0;
        let mut c = 1.0;
        let mut d = 1.0 - qab * x / qap;
        d = d.recip();
        if d.abs() < tiny {
            d = tiny;
        }
        let mut h = d;
        for m in 1..=200 {
            let mf = f64::from(m);
            let m2 = 2.0 * mf;
            let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = d.recip();
            h *= d * c;
            let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = d.recip();
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-13 {
                break;
            }
        }
        h
    };
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * cf(x, a, b) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * cf(1.0 - x, b, a) / b).clamp(0.0, 1.0)
    }
}

/// Jeffreys-posterior `alpha`-quantile of a binomial meeting rate:
/// `Beta(m + 1/2, n - m + 1/2)^{-1}(alpha)` by bisection on [`reg_incomplete_beta`].
/// With no pilot attempts (`n = 0`) the lower bound is `0`.
#[must_use]
pub fn jeffreys_lcb(meets: usize, attempts: usize, alpha: f64) -> f64 {
    if attempts == 0 || !(alpha > 0.0 && alpha < 1.0) {
        return 0.0;
    }
    let (a, b) = (meets as f64 + 0.5, (attempts - meets) as f64 + 0.5);
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..80 {
        let mid = f64::midpoint(lo, hi);
        if reg_incomplete_beta(mid, a, b) < alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

/// Endpoint-optimal meeting-component share by hazard per evaluation. Expected
/// evaluations-to-meeting `c(h) / hazard(h)` is fractional-linear in the share, hence
/// monotone: the optimum is an endpoint, decided by comparing the per-evaluation lower
/// bounds. Costs are structural, not tuned: the MCI attempt evaluates the common `Y`
/// once (`c_I = 1`), the reflection attempt evaluates both proposals (`c_R = 2`).
/// Returns `1` (all MCI) iff `h_I / c_I > h_R / c_R`, else `0` (all reflection).
#[must_use]
pub fn meeting_imh_share(h_imh_lcb: f64, c_imh: f64, h_ref_lcb: f64, c_ref: f64) -> f64 {
    let rate = |h: f64, c: f64| {
        if h.is_finite() && c.is_finite() && c > 0.0 {
            (h.max(0.0) / c).max(0.0)
        } else {
            0.0
        }
    };
    if rate(h_imh_lcb, c_imh) > rate(h_ref_lcb, c_ref) {
        1.0
    } else {
        0.0
    }
}

/// Hazard-per-evaluation selection from pilot coupling counts: `meets_*` are exact
/// meetings observed in `attempts_*` pilot attempts of each component on disjoint pilot
/// substreams; the comparison uses Jeffreys lower confidence bounds at level `1 - alpha`
/// (the contract's `alpha`, Bonferroni caller-side if several looks are taken). The
/// returned endpoint is frozen before production (F-11); a wrong endpoint costs only
/// efficiency, never unbiasedness.
#[must_use]
pub fn select_imh_share(
    imh_meets: usize,
    imh_attempts: usize,
    ref_meets: usize,
    ref_attempts: usize,
    alpha: f64,
) -> f64 {
    meeting_imh_share(
        jeffreys_lcb(imh_meets, imh_attempts, alpha),
        1.0,
        jeffreys_lcb(ref_meets, ref_attempts, alpha),
        2.0,
    )
}

/// Population meeting-hazard floor for the MCI kernel from `pi0`'s domination
/// certificate: `w <= Mbar = C / (1 - lambda)` pointwise gives
/// `Pr(meet | x, y) >= E_q0[w(Y)] / Mbar = 1 / Mbar = ess_floor` (Lean L1). `None`
/// without a certificate.
#[must_use]
pub fn imh_hazard_floor(pi0: &dyn Proposal) -> Option<f64> {
    checked_hazard_floor(pi0.domination_certificate()?)
}

fn checked_hazard_floor(proof: DominationCertificate) -> Option<f64> {
    // Third-party proposals can use public fields to bypass the constructor.
    let proof = DominationCertificate::new(proof.c, proof.defensive_weight).ok()?;
    let core_weight = (1.0 - proof.defensive_weight).next_down();
    Some((core_weight / proof.c).next_down().max(0.0))
}

/// Frozen MCI share actually used by a run: an explicit positive
/// [`CoupledConfig::imh_share`] wins; otherwise a certified `pi0` selects by hazard per
/// evaluation against a zero reflection lower bound (no pilot coupling run needed);
/// otherwise the reflection branch is retained.
#[must_use]
pub fn resolve_imh_share(cfg: &CoupledConfig, pi0: &dyn Proposal) -> f64 {
    share_from_floor(cfg, imh_hazard_floor(pi0))
}

fn share_from_floor(cfg: &CoupledConfig, floor: Option<f64>) -> f64 {
    if cfg.imh_share.is_finite() && cfg.imh_share > 0.0 {
        return cfg.imh_share.clamp(0.0, 1.0);
    }
    match floor {
        Some(h_floor) => meeting_imh_share(h_floor, 1.0, 0.0, 2.0),
        None => 0.0,
    }
}

/// Resumable (possibly censored) state of one coupled pair.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledPairState {
    /// Pair index (keys the random streams).
    pub pair: u64,
    /// Leading chain `X_t`.
    pub x: Point,
    /// Lagged chain `Y_{t-L}` (equal to `X_0`'s twin before `t = L`).
    pub y: Point,
    /// Current time `t` of the leading chain.
    pub t: usize,
    /// Meeting time `tau` once met.
    pub tau: Option<usize>,
    /// `sum_{t=k}^{m} h(X_t)`.
    pub mcmc_sum: Vec<f64>,
    /// Bias-correction sum.
    pub bc_sum: Vec<f64>,
    /// Frozen resolved MCI share this pair was produced under (checkpoint): the
    /// exact effective `imh_share` after [`resolve_imh_share`], persisted so
    /// resumption reproduces the production kernel rather than re-resolving it.
    pub imh_share: f64,
}

impl CoupledPairState {
    /// Pair finished: met and reached `m`.
    pub fn done(&self, cfg: &CoupledConfig) -> bool {
        self.tau.is_some() && self.t >= cfg.m
    }

    /// `H_{k:m}` of this pair (valid once [`Self::done`]).
    pub fn estimate(&self, cfg: &CoupledConfig) -> Vec<f64> {
        let n = (cfg.m - cfg.k + 1) as f64;
        self.mcmc_sum
            .iter()
            .zip(&self.bc_sum)
            .map(|(a, b)| a / n + b)
            .collect()
    }
}

/// Output of the coupled run.
#[derive(Clone, Debug)]
pub struct CoupledResult {
    /// Unbiased estimate of `E[x]` (mean of `H_{k:m}` across all pairs when
    /// `unbiased_complete` is `true`, or `NaN` when `n_censored > 0` / zero pairs so
    /// conditioned `done`-only `tau <= M` averages are never silently reported as `T0`).
    pub mean: Vec<f64>,
    /// Unbiased estimate of `E[x^2]` (`NaN` when `!unbiased_complete`).
    pub second_moment: Vec<f64>,
    /// Monte Carlo standard error of `mean` (`NaN` when `!unbiased_complete`).
    pub mean_se: Vec<f64>,
    /// Meeting times `tau` of finished pairs.
    pub meeting_times: Vec<usize>,
    /// All pair states (finished and censored), for resumption.
    pub states: Vec<CoupledPairState>,
    /// Number of censored pairs.
    pub n_censored: usize,
    /// `true` iff at least one pair ran and `n_censored == 0` (`F-11`: no pair was
    /// post-hoc filtered by `tau <= M`, so `mean` / `second_moment` are unconditioned
    /// unbiased `T0` estimators).
    pub unbiased_complete: bool,
    /// Lag `L`.
    pub lag: usize,
    /// Frozen resolved MCI share the production pairs ran under (see
    /// [`CoupledPairState::imh_share`]); resumption reuses it verbatim.
    pub imh_share: f64,
}

impl CoupledResult {
    /// `true` iff at least one pair ran and every pair met & reached `m` (`unbiased_complete`).
    #[must_use]
    pub const fn complete(&self) -> bool {
        self.unbiased_complete
    }

    /// Borrow the unbiased `T0` mean estimate iff `unbiased_complete` holds (`None` when censored).
    #[must_use]
    pub fn unbiased_mean(&self) -> Option<&[f64]> {
        self.unbiased_complete.then_some(self.mean.as_slice())
    }

    /// Fraction of pairs censored before completing `H_{k:m}` (`1.0` if no pairs ran).
    #[must_use]
    pub fn censored_fraction(&self) -> f64 {
        if self.states.is_empty() {
            1.0
        } else {
            self.n_censored as f64 / self.states.len() as f64
        }
    }

    /// Sample mean of the lagged meeting counts. Withheld on empty or censored batches.
    pub fn mean_lagged_meeting_count(&self, t: usize) -> Option<f64> {
        (self.complete() && self.n_censored == 0 && !self.meeting_times.is_empty())
            .then(|| mean_lagged_meeting_count(&self.meeting_times, self.lag, t))
    }

    /// Legacy empirical statistic. Returns `1` for incomplete batches and gives no TV guarantee.
    #[deprecated(
        since = "0.5.2",
        note = "use mean_lagged_meeting_count; the sample mean does not bound TV"
    )]
    pub fn tv_bound(&self, t: usize) -> f64 {
        self.mean_lagged_meeting_count(t).unwrap_or(1.0)
    }
}

/// Sample mean of `max(0, ceil((tau - L - t) / L))` over a complete batch (`NaN` if empty).
/// Biswas, Jacob & Vanetti (2019, Thm 2.5) bound TV using the **expectation** of this count.
/// A finite sample gives no upper confidence bound, even if every pair has met.
pub fn mean_lagged_meeting_count(taus: &[usize], lag: usize, t: usize) -> f64 {
    let l = lag.max(1);
    taus.iter()
        .map(|&tau| tau.saturating_sub(l).saturating_sub(t).div_ceil(l) as f64)
        .sum::<f64>()
        / taus.len() as f64
}

/// Legacy name for the sample mean, with a fallback of `1` for an empty batch.
/// This statistic gives no TV guarantee.
#[deprecated(
    since = "0.5.2",
    note = "use mean_lagged_meeting_count; the sample mean does not bound TV"
)]
pub fn tv_upper_bound(taus: &[usize], lag: usize, t: usize) -> f64 {
    if taus.is_empty() {
        1.0
    } else {
        mean_lagged_meeting_count(taus, lag, t)
    }
}

fn h(x: &[f64]) -> Vec<f64> {
    x.iter().copied().chain(x.iter().map(|v| v * v)).collect()
}

/// Common-uniform accept decisions of the maximally-coupled independence step:
/// chain `*` moves to the common `Y` iff `U < alpha_*`. Meeting is exactly
/// `U < min(alpha_x, alpha_y)`.
fn mci_decide(log_alpha_x: f64, log_alpha_y: f64, u: f64) -> (bool, bool) {
    (u < log_alpha_x.exp(), u < log_alpha_y.exp())
}

/// Per-chain IMH log-acceptance `min(0, log w(z) - log w(cur))` for one chain.
///
/// Evaluated chain-by-chain so a non-finite current log-weight in one chain never
/// poisons the other chain's marginal:
/// * `log_q0(cur) = -inf` with finite `log_pi(cur)` gives `log w(cur) = +inf`, hence
///   log-ratio `-inf` and `alpha = 0` — exactly the IMH kernel, which cannot move
///   from outside `q0`'s support; the companion chain is unaffected.
/// * `log_q0(cur)` `NaN`, non-finite `log_pi(cur)`, or a `NaN` log-weight rejects
///   *this chain only* (`-inf`), leaving the companion at its exact IMH rate.
/// * `log_q0(cur) = +inf` gives `log w(cur) = -inf` and `alpha = 1`.
fn mci_log_alpha(log_w_prop: f64, cur: &Point, log_q_cur: f64) -> f64 {
    if !log_w_prop.is_finite() || log_q_cur.is_nan() || !cur.lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    let log_w_cur = cur.lp - log_q_cur;
    if log_w_cur.is_nan() {
        return f64::NEG_INFINITY;
    }
    (log_w_prop - log_w_cur).min(0.0)
}

/// One maximally-coupled independence (MCI) attempt: draw one common `Y ~ pi0`,
/// evaluate it once, and accept it into each chain independently against the same
/// common uniform `U` with that chain's IMH probability
/// `alpha_*(Y) = min(1, w(Y) / w(.))`, `w = pi_tilde / pi0` (only log-ratios enter, so
/// the unnormalized target suffices). Each marginal transition is exactly the IMH
/// kernel; the pair meets exactly when both accept, i.e. `U < min(alpha_x, alpha_y)`.
/// Only a proposal that is itself invalid (no finite target or `q0` log-density)
/// rejects both chains; a chain whose current point lies outside `q0`'s support
/// (or otherwise has a non-finite log-weight) is handled by [`mci_log_alpha`]
/// without affecting its companion.
fn mci_step(
    pot: &TargetPotential<'_>,
    x: &Point,
    y: &Point,
    pi0: &dyn Proposal,
    rng: &mut Substream,
) -> (Point, Point) {
    let y_prop = pi0.sample(rng);
    let Some(py) = Point::new(pot, y_prop.clone()) else {
        return (x.clone(), y.clone());
    };
    let lq_y = pi0.log_prob(&y_prop);
    if !lq_y.is_finite() {
        return (x.clone(), y.clone());
    }
    let log_w_prop = py.lp - lq_y;
    let log_alpha_x = mci_log_alpha(log_w_prop, x, pi0.log_prob(&x.x));
    let log_alpha_y = mci_log_alpha(log_w_prop, y, pi0.log_prob(&y.x));
    let u = rng.uniform_f64();
    let (accept_x, accept_y) = mci_decide(log_alpha_x, log_alpha_y, u);
    (
        if accept_x { py.clone() } else { x.clone() },
        if accept_y { py } else { y.clone() },
    )
}

/// One marginal (uncoupled) mixture step — used for the first `L` steps of `X`.
fn single_step(
    pot: &TargetPotential<'_>,
    x: &Point,
    cfg: &CoupledConfig,
    pi0: Option<&dyn Proposal>,
    rng: &mut Substream,
) -> Point {
    let coin = rng.uniform_f64();
    if coin < cfg.rwm_prob {
        if cfg.imh_share > 0.0
            && let Some(pi0) = pi0
            && rng.uniform_f64() < cfg.imh_share
        {
            // Marginal IMH step: the `y`-slot twin is `x` itself (common
            // `Y`/`U` collapse to the plain IMH marginal).
            return mci_step(pot, x, x, pi0, rng).0;
        }
        let d = x.x.len();
        let s = 2.38 / (d.max(1) as f64).sqrt();
        let xi = sampling::std_normal_vec(rng, d);
        let step = whiten_inv(&cfg.metric, &xi);
        let prop: Vec<f64> = x.x.iter().zip(&step).map(|(a, b)| a + s * b).collect();
        let lu = rng.uniform_f64().ln();
        match Point::new(pot, prop) {
            Some(p) if lu < p.lp - x.lp => p,
            _ => x.clone(),
        }
    } else {
        hmc_transition(pot, x, cfg.eps, cfg.n_steps, &cfg.metric, rng).next
    }
}

/// `L z` with `M^{-1} = L L^T` (maps whitened increments to coordinates).
fn whiten_inv(metric: &Metric, z: &[f64]) -> Vec<f64> {
    match metric {
        Metric::Diag(v) => z.iter().zip(v).map(|(a, b)| a * b.sqrt()).collect(),
        Metric::Dense(l) => crate::linalg::mul_lower(l, z.len(), z),
        Metric::LowRankDiag(m) => m.mul_sqrt_inv_mass(z),
    }
}

/// `L^{-1} x`.
fn whiten(metric: &Metric, x: &[f64]) -> Vec<f64> {
    match metric {
        Metric::Diag(v) => x.iter().zip(v).map(|(a, b)| a / b.sqrt()).collect(),
        Metric::Dense(l) => {
            let mut z = x.to_vec();
            crate::linalg::solve_lower(l, x.len(), &mut z);
            z
        }
        Metric::LowRankDiag(m) => m.solve_sqrt_inv_mass(x),
    }
}

/// One coupled step `(X, Y) -> (X', Y')` with common randomness.
fn coupled_step(
    pot: &TargetPotential<'_>,
    x: &Point,
    y: &Point,
    cfg: &CoupledConfig,
    pi0: Option<&dyn Proposal>,
    rng: &mut Substream,
) -> (Point, Point) {
    if x.x == y.x {
        let n = single_step(pot, x, cfg, pi0, rng);
        return (n.clone(), n);
    }
    let coin = rng.uniform_f64();
    if coin < cfg.rwm_prob {
        if cfg.imh_share > 0.0
            && let Some(pi0) = pi0
            && rng.uniform_f64() < cfg.imh_share
        {
            return mci_step(pot, x, y, pi0, rng);
        }
        let d = x.x.len();
        let s = 2.38 / (d.max(1) as f64).sqrt();
        // Reflection-maximal coupling of N(x, s^2 M^{-1}) and N(y, s^2 M^{-1}).
        let diff: Vec<f64> = x.x.iter().zip(&y.x).map(|(a, b)| a - b).collect();
        let z: Vec<f64> = whiten(&cfg.metric, &diff).iter().map(|v| v / s).collect();
        let zn = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        let xi = sampling::std_normal_vec(rng, d);
        let xp: Vec<f64> =
            x.x.iter()
                .zip(whiten_inv(&cfg.metric, &xi))
                .map(|(a, b)| a + s * b)
                .collect();
        // Accept meeting w.p. min(1, phi(xi + z) / phi(xi)).
        let lphi = |v: &[f64]| -0.5 * v.iter().map(|a| a * a).sum::<f64>();
        let xiz: Vec<f64> = xi.iter().zip(&z).map(|(a, b)| a + b).collect();
        let lu_meet = rng.uniform_f64().ln();
        let yp: Vec<f64> = if lu_meet <= lphi(&xiz) - lphi(&xi) {
            xp.clone()
        } else {
            let e: Vec<f64> = z.iter().map(|v| v / zn).collect();
            let dot: f64 = e.iter().zip(&xi).map(|(a, b)| a * b).sum();
            let eta: Vec<f64> = xi.iter().zip(&e).map(|(a, b)| a - 2.0 * dot * b).collect();
            y.x.iter()
                .zip(whiten_inv(&cfg.metric, &eta))
                .map(|(a, b)| a + s * b)
                .collect()
        };
        let lu = rng.uniform_f64().ln();
        let met = xp == yp;
        let px = Point::new(pot, xp);
        let py = if met { px.clone() } else { Point::new(pot, yp) };
        let nx = match px {
            Some(p) if lu < p.lp - x.lp => p,
            _ => x.clone(),
        };
        let ny = match py {
            Some(p) if lu < p.lp - y.lp => p,
            _ => y.clone(),
        };
        (nx, ny)
    } else {
        // Common random numbers: clone the stream so both chains see identical draws.
        let mut ry = rng.clone();
        let nx = hmc_transition(pot, x, cfg.eps, cfg.n_steps, &cfg.metric, rng).next;
        let ny = hmc_transition(pot, y, cfg.eps, cfg.n_steps, &cfg.metric, &mut ry).next;
        (nx, ny)
    }
}

/// Weight `c(t) / (m - k + 1)` of the difference `h(X_t) - h(Y_{t-L})` in `H_{k:m}`, where
/// `c(t) = #{l in [k, m] : l <= t - L, L | t - l}` counts the lag-`L` estimators `H_l` that
/// contain it (Jacob, O'Leary & Atchadé 2020 time average; Biswas, Jacob & Vanetti 2019 lag).
/// Writing `l = t - jL`: `j` runs over `[max(1, ceil((t - m) / L)), floor((t - k) / L)]`.
/// For `L = 1` this is `min(t - k, m - k + 1)`; for `L > 1` only the residue class of `t`
/// mod `L` contributes, so the weight saturates near `1 / L`, not at `1`.
pub fn bias_correction_weight(t: usize, k: usize, m: usize, lag: usize) -> f64 {
    let lag = lag.max(1);
    if t < k + lag || m < k {
        return 0.0;
    }
    let j_max = (t - k) / lag;
    let j_min = if t > m { (t - m).div_ceil(lag) } else { 0 }.max(1);
    let count = (j_max + 1).saturating_sub(j_min);
    count as f64 / (m - k + 1) as f64
}

fn accumulate<F: Fn(&[f64]) -> Vec<f64>>(st: &mut CoupledPairState, cfg: &CoupledConfig, map: &F) {
    let t = st.t;
    if (cfg.k..=cfg.m).contains(&t) {
        let tx = map(&st.x.x);
        for (s, v) in st.mcmc_sum.iter_mut().zip(h(&tx)) {
            *s += v;
        }
    }
    if st.tau.is_none() && t >= cfg.k + cfg.lag {
        let w = bias_correction_weight(t, cfg.k, cfg.m, cfg.lag);
        let hx = h(&map(&st.x.x));
        let hy = h(&map(&st.y.x));
        for j in 0..hx.len() {
            st.bc_sum[j] += w * (hx[j] - hy[j]);
        }
    }
}

fn advance<F: Fn(&[f64]) -> Vec<f64>>(
    pot: &TargetPotential<'_>,
    mut st: CoupledPairState,
    cfg: &CoupledConfig,
    cap: usize,
    map: &F,
    pi0: Option<&dyn Proposal>,
) -> CoupledPairState {
    st.imh_share = cfg.imh_share;
    while !st.done(cfg) && st.t < cap {
        let next_t = st.t + 1;
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::CoupledPair,
            st.pair,
            StreamTag::Coupled,
            next_t as u64,
        );
        if next_t <= cfg.lag {
            st.x = single_step(pot, &st.x, cfg, pi0, &mut rng);
        } else {
            let (nx, ny) = coupled_step(pot, &st.x, &st.y, cfg, pi0, &mut rng);
            st.x = nx;
            st.y = ny;
        }
        st.t = next_t;
        if st.tau.is_none() && st.t > cfg.lag && st.x.x == st.y.x {
            st.tau = Some(st.t);
        }
        accumulate(&mut st, cfg, map);
    }
    st
}

fn summarize(states: Vec<CoupledPairState>, cfg: &CoupledConfig) -> CoupledResult {
    let done: Vec<&CoupledPairState> = states.iter().filter(|s| s.done(cfg)).collect();
    let d2 = states.first().map_or(0, |s| s.mcmc_sum.len());
    let d = d2 / 2;
    let n_censored = states.len() - done.len();
    let unbiased_complete = !states.is_empty() && n_censored == 0;
    let (mean_v, second, se) = if unbiased_complete {
        let est: Vec<Vec<f64>> = done.iter().map(|s| s.estimate(cfg)).collect();
        let col = |j: usize| est.iter().map(|e| e[j]).collect::<Vec<f64>>();
        let m_v: Vec<f64> = (0..d).map(|j| mean(&col(j))).collect();
        let s_v: Vec<f64> = (d..d2).map(|j| mean(&col(j))).collect();
        let se_v: Vec<f64> = (0..d)
            .map(|j| (variance(&col(j)) / est.len().max(1) as f64).sqrt())
            .collect();
        (m_v, s_v, se_v)
    } else {
        // F-11 Item 3: never report conditioned `done`-only (`tau <= M`) averages as
        // unbiased `T0` estimates when any pair is censored (or no pairs ran).
        (vec![f64::NAN; d], vec![f64::NAN; d], vec![f64::NAN; d])
    };
    let meeting_times = done.iter().filter_map(|s| s.tau).collect();
    // The persisted frozen share: every state carries the share it ran under; a
    // run with no pairs falls back to the config's (already resolved) share.
    let imh_share = states.first().map_or(cfg.imh_share, |s| s.imh_share);
    CoupledResult {
        mean: mean_v,
        second_moment: second,
        mean_se: se,
        meeting_times,
        states,
        n_censored,
        unbiased_complete,
        lag: cfg.lag,
        imh_share,
    }
}

/// Run `n_pairs` independent `L`-lag coupled pairs initialized i.i.d. from `pi0`.
pub fn run_coupled(target: &dyn Target, pi0: &dyn Proposal, cfg: &CoupledConfig) -> CoupledResult {
    run_coupled_with_map(target, pi0, cfg, <[f64]>::to_vec)
}

/// Run `n_pairs` independent `L`-lag coupled pairs initialized i.i.d. from `pi0`,
/// accumulating the unbiased estimator for `map(x)` and `map(x)^2` (used when the chains
/// evolve in transformed `z`-coordinates while reporting target-space `theta = T(z)` moments).
pub fn run_coupled_with_map<F>(
    target: &dyn Target,
    pi0: &dyn Proposal,
    cfg: &CoupledConfig,
    map: F,
) -> CoupledResult
where
    F: Fn(&[f64]) -> Vec<f64> + Sync,
{
    let pot = TargetPotential(target);
    // Freeze the hazard-selected MCI share for this run before any pair starts (F-11).
    let mut cfg_owned = cfg.clone();
    cfg_owned.imh_share = resolve_imh_share(cfg, pi0);
    let cfg = &cfg_owned;
    let states = par_map(cfg.n_pairs, |i| {
        run_pair(&pot, pi0, cfg, i, &map, true).expect("retrying initialization")
    });
    summarize(states, cfg)
}

/// Observed meeting times and an optional minorization coefficient for the frozen
/// marginal. A missing time counts as censored, including an invalid starting draw.
/// Redrawing would change the initial law and may never succeed.
pub(crate) fn coupled_meeting_times(
    target: &dyn Target,
    pi0: &dyn Proposal,
    mut cfg: CoupledConfig,
) -> (Vec<usize>, Option<f64>) {
    let floor = imh_hazard_floor(pi0);
    cfg.imh_share = share_from_floor(&cfg, floor);
    cfg.m = cfg.k; // Stop at the meeting. No moment estimation is needed.
    let imh_prob = (cfg.rwm_prob.clamp(0.0, 1.0) * cfg.imh_share).next_down();
    let minorization = floor.map(|h| (imh_prob * h).next_down());
    let pot = TargetPotential(target);
    let times = par_map(cfg.n_pairs, |i| {
        run_pair(&pot, pi0, &cfg, i, &|_| Vec::new(), false)?.tau
    });
    (times.into_iter().flatten().collect(), minorization)
}

fn run_pair<F: Fn(&[f64]) -> Vec<f64>>(
    pot: &TargetPotential<'_>,
    pi0: &dyn Proposal,
    cfg: &CoupledConfig,
    i: usize,
    map: &F,
    retry_invalid: bool,
) -> Option<CoupledPairState> {
    let mut rng = sampling::stream(
        cfg.seed,
        PhaseDomain::CoupledPair,
        i as u64,
        StreamTag::Proposal,
        0,
    );
    let mut draw = || loop {
        let p = Point::new(pot, pi0.sample(&mut rng));
        if p.is_some() || !retry_invalid {
            break p;
        }
    };
    let x = draw()?;
    let y = draw()?;
    let obs_d = map(&x.x).len();
    let mut st = CoupledPairState {
        pair: i as u64,
        x,
        y,
        t: 0,
        tau: None,
        mcmc_sum: vec![0.0; 2 * obs_d],
        bc_sum: vec![0.0; 2 * obs_d],
        imh_share: cfg.imh_share,
    };
    accumulate(&mut st, cfg, map);
    Some(advance(pot, st, cfg, cfg.max_iters, map, Some(pi0)))
}

/// The frozen share persisted in a previous result: the per-pair checkpoint share
/// when pairs exist (all pairs of one run share it), else the result-level share.
fn persisted_imh_share(prev: &CoupledResult) -> f64 {
    prev.states.first().map_or(prev.imh_share, |s| s.imh_share)
}

/// Resume censored pairs for up to `extra_iters` more iterations each.
///
/// The share persisted in `prev` ([`CoupledResult::imh_share`] /
/// [`CoupledPairState::imh_share`]) is the frozen production kernel and is reused
/// verbatim. Without `pi0` a positive persisted share cannot be honoured — the
/// MCI component needs `pi0` — and silently switching the unfinished pairs to the
/// reflection branch would change the kernel mid-pair and break the lagged
/// telescoping identity, so this legacy entry point refuses (panics) in that case
/// instead of returning a silently-switched, biased result. Use
/// [`resume_coupled_with_pi0`] whenever the frozen share is positive. Already-done
/// pairs need no kernel step and never trigger the refusal.
pub fn resume_coupled(
    target: &dyn Target,
    prev: CoupledResult,
    cfg: &CoupledConfig,
    extra_iters: usize,
) -> CoupledResult {
    resume_coupled_with_map(target, prev, cfg, extra_iters, <[f64]>::to_vec)
}

/// [`resume_coupled`] with the reference `pi0`, so a positive frozen MCI share keeps
/// applying on resumption: the persisted resolved share wins over both the
/// caller's `cfg.imh_share` and a re-resolution against `pi0`'s certificate.
pub fn resume_coupled_with_pi0(
    target: &dyn Target,
    pi0: &dyn Proposal,
    prev: CoupledResult,
    cfg: &CoupledConfig,
    extra_iters: usize,
) -> CoupledResult {
    resume_coupled_with_map_and_pi0(target, Some(pi0), prev, cfg, extra_iters, <[f64]>::to_vec)
}

/// Resume censored pairs produced by [`run_coupled_with_map`] for up to `extra_iters`
/// more iterations each, continuing to accumulate `map(x)` and `map(x)^2`.
pub fn resume_coupled_with_map<F>(
    target: &dyn Target,
    prev: CoupledResult,
    cfg: &CoupledConfig,
    extra_iters: usize,
    map: F,
) -> CoupledResult
where
    F: Fn(&[f64]) -> Vec<f64> + Sync,
{
    resume_coupled_with_map_and_pi0(target, None, prev, cfg, extra_iters, map)
}

/// [`resume_coupled_with_map`] with an optional reference proposal for the MCI meeting
/// component.
///
/// # Panics
/// Panics when `pi0` is `None`, the persisted frozen share is positive, and at
/// least one pair still needs kernel steps: switching such a pair to reflection
/// mid-run would silently change the frozen production kernel. Pass the original
/// `pi0` (see [`resume_coupled_with_pi0`]) to resume an MCI run.
pub fn resume_coupled_with_map_and_pi0<F>(
    target: &dyn Target,
    pi0: Option<&dyn Proposal>,
    prev: CoupledResult,
    cfg: &CoupledConfig,
    extra_iters: usize,
    map: F,
) -> CoupledResult
where
    F: Fn(&[f64]) -> Vec<f64> + Sync,
{
    let pot = TargetPotential(target);
    let persisted = persisted_imh_share(&prev);
    // Freeze the persisted share for the resumption (F-11): never re-resolve a
    // certificate-selected share, and never let a mutated caller config switch
    // the kernel of pairs already produced. With no pairs there is nothing to
    // resume, so fall through to the caller's share (resolved against `pi0`).
    let mut cfg_owned = cfg.clone();
    cfg_owned.imh_share = if prev.states.is_empty() {
        match pi0 {
            Some(p) => resolve_imh_share(cfg, p),
            None => persisted,
        }
    } else if persisted.is_finite() && persisted > 0.0 {
        persisted.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cfg = &cfg_owned;
    assert!(
        pi0.is_some() || cfg_owned.imh_share <= 0.0 || prev.states.iter().all(|s| s.done(cfg)),
        "resume_coupled: pairs were produced under a frozen MCI kernel \
         (imh_share = {}), which needs pi0; resuming without pi0 would \
         silently switch the unfinished pairs to the reflection branch. \
         Use resume_coupled_with_pi0 with the original pi0.",
        cfg_owned.imh_share
    );
    let states = prev.states;
    let out: Vec<CoupledPairState> = par_map(states.len(), |i| {
        let s = states[i].clone();
        let cap = s.t + extra_iters;
        advance(&pot, s, cfg, cap, &map, pi0)
    });
    summarize(out, cfg)
}

/// Serializable meeting-time summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeetingSummary {
    /// Lag.
    pub lag: usize,
    /// Meeting times.
    pub meeting_times: Vec<usize>,
    /// Censored pairs.
    pub n_censored: usize,
    /// Whether all pairs met without censoring (`n_censored == 0 && !meeting_times.is_empty()`).
    #[serde(default)]
    pub unbiased_complete: bool,
}

impl From<&CoupledResult> for MeetingSummary {
    fn from(r: &CoupledResult) -> Self {
        Self {
            lag: r.lag,
            meeting_times: r.meeting_times.clone(),
            n_censored: r.n_censored,
            unbiased_complete: r.unbiased_complete,
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp
)]
mod tests {
    use super::bias_correction_weight;
    use crate::tce::proposal::{MixtureProposal, Proposal};

    /// `c(t)` by enumerating the `H_l` that contain the time-`t` difference.
    fn brute_count(t: usize, k: usize, m: usize, lag: usize) -> usize {
        (k..=m)
            .filter(|&l| l + lag <= t && (t - l).is_multiple_of(lag))
            .count()
    }

    #[test]
    fn weight_matches_enumeration_of_lag_estimators() {
        for lag in 1..=4 {
            for k in 0..6 {
                for m in k..k + 12 {
                    for t in 0..m + 6 * lag + 4 {
                        let want = brute_count(t, k, m, lag) as f64 / (m - k + 1) as f64;
                        assert_eq!(
                            bias_correction_weight(t, k, m, lag),
                            want,
                            "t {t} k {k} m {m} L {lag}"
                        );
                    }
                }
            }
        }
        // k = 4, m = 40, L = 2: t = 8 is in H_4 and H_6 (2 terms); t = 9 is in H_5 and
        // H_7 (2 terms, the former `ceil((t - k) / L)` counted 3); far past m the weight
        // saturates at 19 / 37 or 18 / 37 (~1 / L), the former formula at 1.
        assert_eq!(bias_correction_weight(8, 4, 40, 2), 2.0 / 37.0);
        assert_eq!(bias_correction_weight(9, 4, 40, 2), 2.0 / 37.0);
        assert_eq!(bias_correction_weight(200, 4, 40, 2), 19.0 / 37.0);
        assert_eq!(bias_correction_weight(201, 4, 40, 2), 18.0 / 37.0);
        assert_eq!(bias_correction_weight(9, 4, 40, 3), 1.0 / 37.0);
    }

    /// Single-sum estimator == `(m-k+1)^{-1} sum_l H_l` pathwise, for arbitrary paths.
    #[test]
    fn single_sum_equals_time_averaged_lag_estimators() {
        let (k, m, tau) = (4usize, 40usize, 97usize);
        for lag in 1..=3 {
            // Arbitrary deterministic paths up to the meeting time.
            let x: Vec<f64> = (0..tau + 5 * lag)
                .map(|t| ((t * 7919 + 13) % 101) as f64 / 17.0 - 2.0)
                .collect();
            // (Only `Y_s` with `s + L < tau` enters either side.)
            let y: Vec<f64> = (0..tau)
                .map(|s| ((s * 104_729 + 7) % 89) as f64 / 13.0 - 3.0)
                .collect();
            let n = (m - k + 1) as f64;
            let mut single = (k..=m).map(|l| x[l]).sum::<f64>() / n;
            for t in k + lag..tau {
                single += bias_correction_weight(t, k, m, lag) * (x[t] - y[t - lag]);
            }
            let mut averaged = 0.0;
            for l in k..=m {
                let mut h_l = x[l];
                let mut j = 1;
                while l + j * lag < tau {
                    h_l += x[l + j * lag] - y[l + (j - 1) * lag];
                    j += 1;
                }
                averaged += h_l / n;
            }
            assert!(
                (single - averaged).abs() < 1e-12,
                "L = {lag}: {single} vs {averaged}"
            );
        }
    }

    /// Unbiasedness identity in expectation: with marginal means `a_t -> a_inf` and no
    /// meeting, `MCMC + sum_t w(t) (a_t - a_{t-L})` telescopes to `a_inf` exactly.
    #[test]
    fn weights_telescope_to_the_stationary_mean() {
        let a = |t: usize| 3.0 - 2.0 * 0.8f64.powi(t as i32) + 0.5 * (-0.6f64).powi(t as i32);
        let (k, m) = (4usize, 40usize);
        for lag in 1..=3 {
            let n = (m - k + 1) as f64;
            let mut est = (k..=m).map(a).sum::<f64>() / n;
            for t in k + lag..4000 {
                est += bias_correction_weight(t, k, m, lag) * (a(t) - a(t - lag));
            }
            assert!((est - 3.0).abs() < 1e-12, "L = {lag}: {est}");
            // The former weight `min(1, ceil((t - k) / L) / (m - k + 1))` is biased for L > 1.
            let mut old = (k..=m).map(a).sum::<f64>() / n;
            for t in k + lag..4000 {
                let w = (((t - k) as f64 / lag as f64).ceil() / n).min(1.0);
                old += w * (a(t) - a(t - lag));
            }
            if lag > 1 {
                assert!((old - 3.0).abs() > 1e-3, "L = {lag}: old {old}");
            }
        }
    }

    #[test]
    fn mci_meeting_is_exactly_u_below_min_alpha() {
        use super::mci_decide;
        // Meeting iff both accept iff U < min(alpha_x, alpha_y); each marginal
        // accepts on U < alpha_* alone (the common U is marginally uniform).
        let (lax, lay) = ((0.7_f64).ln(), (0.3_f64).ln());
        for k in 0..1000 {
            let u = f64::from(k) / 1000.0 + 0.0005;
            let (ax, ay) = mci_decide(lax, lay, u);
            assert_eq!(ax, u < 0.7);
            assert_eq!(ay, u < 0.3);
            assert_eq!(ax && ay, u < 0.3);
        }
        // Grid frequencies converge to the exact marginal/meeting probabilities.
        let freq = |pred: &dyn Fn(f64) -> bool| {
            (0..100_000)
                .filter(|&k| pred(f64::from(k) / 100_000.0 + 5e-6))
                .count() as f64
                / 100_000.0
        };
        assert!((freq(&|u| mci_decide(lax, lay, u).0) - 0.7).abs() < 2e-5);
        assert!((freq(&|u| mci_decide(lax, lay, u).1) - 0.3).abs() < 2e-5);
        assert!(
            (freq(&|u| {
                let (a, b) = mci_decide(lax, lay, u);
                a && b
            }) - 0.3)
                .abs()
                < 2e-5
        );
    }

    #[test]
    fn mci_imh_detailed_balance_identity() {
        // pi(x) q0(Y) alpha(x, Y) = min(pi(x) q0(Y), pi(Y) q0(x)): symmetric in
        // (x, Y), hence each MCI marginal is the exactly pi-invariant IMH kernel.
        let (pix, pi_y, qx, qy) = (0.3_f64, 1.7_f64, 0.9_f64, 0.2_f64);
        let alpha = |num: f64, den: f64| (num / den).min(1.0);
        let lhs = pix * qy * alpha(pi_y / qy, pix / qx);
        let rhs = pi_y * qx * alpha(pix / qx, pi_y / qy);
        assert!((lhs - rhs).abs() < 1e-15, "{lhs} vs {rhs}");
        assert!((lhs - (pix * qy).min(pi_y * qx)).abs() < 1e-15);
    }

    #[test]
    fn jeffreys_lcb_and_endpoint_selection() {
        use super::{jeffreys_lcb, meeting_imh_share, select_imh_share};
        assert_eq!(jeffreys_lcb(0, 0, 0.05), 0.0);
        let lo = jeffreys_lcb(90, 100, 0.05);
        assert!(lo > 0.8 && lo < 0.9, "LCB {lo}");
        assert!(jeffreys_lcb(50, 100, 0.05) < jeffreys_lcb(90, 100, 0.05));
        assert!(jeffreys_lcb(90, 100, 0.01) < jeffreys_lcb(90, 100, 0.05));
        assert!(jeffreys_lcb(100, 100, 0.05) > 0.9);
        // Hazard per evaluation: MCI costs 1 eval, reflection 2.
        assert_eq!(meeting_imh_share(0.4, 1.0, 0.5, 2.0), 1.0);
        assert_eq!(meeting_imh_share(0.1, 1.0, 0.5, 2.0), 0.0);
        assert_eq!(meeting_imh_share(0.0, 1.0, 0.0, 2.0), 0.0);
        assert_eq!(select_imh_share(95, 100, 0, 100, 0.05), 1.0);
        assert_eq!(select_imh_share(0, 100, 95, 100, 0.05), 0.0);
        assert_eq!(select_imh_share(0, 0, 0, 0, 0.05), 0.0);
    }

    #[test]
    fn invalid_domination_cannot_supply_a_hazard_floor() {
        use super::{DominationCertificate, checked_hazard_floor};

        for (c, defensive_weight) in [
            (0.5, 0.0),
            (1.0, -0.1),
            (1.0, 1.0),
            (f64::INFINITY, 0.0),
            (1.0, f64::NAN),
        ] {
            assert!(
                checked_hazard_floor(DominationCertificate {
                    c,
                    defensive_weight
                })
                .is_none()
            );
        }
    }

    #[test]
    fn resolve_share_uses_certificate_only_without_explicit_share() {
        use super::{CoupledConfig, resolve_imh_share};
        use crate::tce::hmc::Metric;
        use crate::tce::proposal::{GaussianProposal, MixtureProposal};
        let cfg = CoupledConfig::from_kernel(0.4, 4, Metric::identity(1), 1, 2, 4, 7);
        let plain = GaussianProposal::isotropic(vec![0.0], 1.0);
        assert_eq!(resolve_imh_share(&cfg, &plain), 0.0);
        let certified = MixtureProposal::defensive(plain.clone(), 0.25)
            .unwrap()
            .with_domination(2.0)
            .unwrap();
        // ess_floor = (1 - 0.25) / 2 = 0.375 > 0 beats the zero reflection bound.
        assert_eq!(resolve_imh_share(&cfg, &certified), 1.0);
        let explicit = cfg.clone().with_imh_share(0.25);
        assert_eq!(resolve_imh_share(&explicit, &certified), 0.25);
        assert_eq!(explicit.clone().with_imh_share(f64::NAN).imh_share, 0.0);
        assert_eq!(explicit.with_imh_share(7.0).imh_share, 1.0);
    }

    /// `Uniform(0, 1)` reference for the S1 companion-independence regression:
    /// points outside `[0, 1]` have `log_q0 = -inf`.
    struct Uniform01;

    impl Proposal for Uniform01 {
        fn dim(&self) -> usize {
            1
        }
        fn sample(&self, rng: &mut numenomics_core::rng::Substream) -> Vec<f64> {
            vec![rng.uniform_f64()]
        }
        fn log_prob(&self, x: &[f64]) -> f64 {
            if (0.0..=1.0).contains(&x[0]) {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        }
        fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            grad[0] = 0.0;
            self.log_prob(x)
        }
    }

    /// S1: a companion outside `q0`'s support must not poison the other chain.
    /// With `q0 = Uniform(0, 1)`, an inside chain at `0.5` against a Gaussian
    /// target accepts a proposal `z` with IMH probability
    /// `min(1, exp(-z^2/2 + 0.125)) >= exp(-0.375) ~= 0.687`; the outside chain
    /// at `2.0` has `log w = +inf`, hence IMH `alpha = 0`, handled per-chain.
    #[test]
    fn mci_companion_outside_q0_support_does_not_block_inside_chain() {
        use super::{mci_log_alpha, mci_step};
        use crate::sampling::{self, StreamTag};
        use crate::target::FnTarget;
        use crate::tce::hmc::{Point, TargetPotential};
        use numenomics_core::rng::PhaseDomain;

        let tgt = FnTarget::new(
            1,
            |x: &[f64]| -0.5 * x[0] * x[0],
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                -0.5 * x[0] * x[0]
            },
        );
        let pot = TargetPotential(&tgt);
        let x = Point::new(&pot, vec![0.5]).unwrap();
        let y_out = Point::new(&pot, vec![2.0]).unwrap();

        // Direct per-chain log-alpha cases (finite proposal log-weight `0`).
        assert_eq!(mci_log_alpha(0.0, &x, 0.0), 0.0);
        assert_eq!(
            mci_log_alpha(0.0, &y_out, f64::NEG_INFINITY),
            f64::NEG_INFINITY
        );
        assert_eq!(mci_log_alpha(0.0, &x, f64::NAN), f64::NEG_INFINITY);
        let mut dead = x.clone();
        dead.lp = f64::NEG_INFINITY;
        assert_eq!(mci_log_alpha(0.0, &dead, 0.0), f64::NEG_INFINITY);
        assert_eq!(mci_log_alpha(0.0, &x, f64::INFINITY), 0.0);

        let trials = 10_000usize;
        let mut accepts_out = 0usize;
        let mut accepts_in = 0usize;
        let y_in = Point::new(&pot, vec![0.75]).unwrap();
        for i in 0..trials {
            let mut rng =
                sampling::stream(1, PhaseDomain::CoupledPair, i as u64, StreamTag::Coupled, 1);
            let (nx, ny) = mci_step(&pot, &x, &y_out, &Uniform01, &mut rng);
            accepts_out += usize::from(nx.x != x.x);
            // The outside-support chain itself follows its exact IMH marginal: alpha = 0.
            assert_eq!(ny.x, y_out.x);
            let mut rng =
                sampling::stream(1, PhaseDomain::CoupledPair, i as u64, StreamTag::Coupled, 1);
            let (nx2, _) = mci_step(&pot, &x, &y_in, &Uniform01, &mut rng);
            accepts_in += usize::from(nx2.x != x.x);
            // Same proposal/uniform streams: X's decision is identical either way.
            assert_eq!(nx.x, nx2.x);
        }
        assert_eq!(accepts_out, accepts_in);
        let rate = accepts_out as f64 / trials as f64;
        assert!(
            rate >= (-0.375_f64).exp(),
            "X IMH acceptance rate {rate} below exact floor {}",
            (-0.375_f64).exp()
        );
    }

    /// Bimodal 1D target/mixture helpers shared by the MCI integration tests.
    fn bimodal() -> (
        crate::target::FnTarget<impl Fn(&[f64]) -> f64, impl Fn(&[f64], &mut [f64]) -> f64>,
        MixtureProposal,
    ) {
        use crate::target::FnTarget;
        use crate::tce::proposal::{GaussianProposal, MixtureProposal};
        let (m0, m1, s) = (-3.0_f64, 3.0_f64, 1.0_f64);
        let logq = move |x: &[f64]| {
            let t0 = (0.5_f64).ln() + GaussianProposal::isotropic(vec![m0], s).log_prob(x);
            let t1 = (0.5_f64).ln() + GaussianProposal::isotropic(vec![m1], s).log_prob(x);
            crate::num::logsumexp(&[t0, t1])
        };
        let tgt = FnTarget::new(
            1,
            move |x: &[f64]| logq(x),
            move |x: &[f64], g: &mut [f64]| {
                let l = logq(x);
                let t0 = (0.5_f64).ln() + GaussianProposal::isotropic(vec![m0], s).log_prob(x);
                let t1 = (0.5_f64).ln() + GaussianProposal::isotropic(vec![m1], s).log_prob(x);
                let r0 = (t0 - l).exp();
                let r1 = (t1 - l).exp();
                g[0] = -r0 * (x[0] - m0) / (s * s) - r1 * (x[0] - m1) / (s * s);
                l
            },
        );
        let q0 = MixtureProposal::new(
            vec![
                Box::new(GaussianProposal::isotropic(vec![m0], s)),
                Box::new(GaussianProposal::isotropic(vec![m1], s)),
            ],
            &[0.5, 0.5],
        )
        .unwrap();
        (tgt, q0)
    }

    #[test]
    fn mci_meets_at_first_coupled_step_when_q0_is_the_target() {
        use super::CoupledConfig;
        use crate::tce::hmc::Metric;
        use crate::tce::proposal::GaussianProposal;
        // q0 = pi exactly: w is constant, every IMH acceptance is 1, so the first
        // coupled MCI attempt (t = L + 1) meets with probability 1 (Lean L1, Mbar = 1).
        let q0 = GaussianProposal::isotropic(vec![0.0], 1.0);
        let gauss_tgt = {
            use crate::target::FnTarget;
            FnTarget::new(
                1,
                |x: &[f64]| GaussianProposal::isotropic(vec![0.0], 1.0).log_prob(x),
                |x: &[f64], g: &mut [f64]| {
                    g[0] = -x[0];
                    GaussianProposal::isotropic(vec![0.0], 1.0).log_prob(x)
                },
            )
        };
        let lag = 2;
        let mut cfg = CoupledConfig::from_kernel(0.4, 4, Metric::identity(1), lag, 2, 24, 11)
            .with_imh_share(1.0);
        cfg.rwm_prob = 1.0;
        let res = super::run_coupled(&gauss_tgt, &q0, &cfg);
        assert!(res.complete(), "censored {}", res.n_censored);
        assert!(
            res.meeting_times.iter().all(|&t| t == lag + 1),
            "taus {:?}",
            res.meeting_times
        );
        assert!(res.mean[0].abs() < 5.0 * res.mean_se[0].max(1e-12) + 0.05);
    }

    #[test]
    fn mci_meets_strictly_faster_than_reflection_on_bimodal_target() {
        use super::{CoupledConfig, run_coupled};
        use crate::tce::hmc::Metric;
        let (tgt, q0) = bimodal();
        let base = || {
            let mut c = CoupledConfig::from_kernel(0.4, 4, Metric::identity(1), 1, 2, 24, 13)
                .with_imh_share(1.0);
            c.rwm_prob = 1.0; // every step is a meeting-component attempt
            c.max_iters = 400;
            c
        };
        let mci = run_coupled(&tgt, &q0, &base());
        let mut refl_cfg = base();
        refl_cfg.imh_share = 0.0;
        let refl = run_coupled(&tgt, &q0, &refl_cfg);
        let censored_mean_tau = |r: &super::CoupledResult| {
            r.states
                .iter()
                .map(|s| s.tau.unwrap_or(s.t + 1) as f64)
                .sum::<f64>()
                / r.states.len().max(1) as f64
        };
        assert!(mci.complete(), "MCI censored {}", mci.n_censored);
        assert!(
            censored_mean_tau(&mci) < censored_mean_tau(&refl),
            "MCI tau {} vs reflection tau {}",
            censored_mean_tau(&mci),
            censored_mean_tau(&refl)
        );
        // Telescoping unbiasedness on the bimodal target (true mean 0) survives the
        // MCI share: every pair met, so H_{k:m} is exactly unbiased.
        assert!(
            mci.mean[0].abs() < 5.0 * mci.mean_se[0] + 0.1,
            "mean {} se {}",
            mci.mean[0],
            mci.mean_se[0]
        );
        assert!(
            (mci.second_moment[0] - 10.0).abs() < 5.0 * mci.mean_se[0] * 10.0 + 1.0,
            "E[x^2] {} (true 10)",
            mci.second_moment[0]
        );
    }

    /// Certificate-selected MCI (`imh_share = 0` in the caller config, resolved to
    /// the hazard endpoint `1` by the domination certificate) must persist that
    /// exact frozen share: resumption with `pi0` reproduces the uninterrupted
    /// run state-for-state and stays unbiased, instead of silently resuming
    /// under reflection.
    #[test]
    fn resume_preserves_certificate_selected_frozen_mci_share() {
        use super::{CoupledConfig, resume_coupled_with_pi0, run_coupled};
        use crate::target::FnTarget;
        use crate::tce::hmc::Metric;
        use crate::tce::proposal::{GaussianProposal, MixtureProposal};

        let tgt = FnTarget::new(
            1,
            |x: &[f64]| -0.5 * x[0] * x[0],
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                -0.5 * x[0] * x[0]
            },
        );
        let q0 = MixtureProposal::defensive(GaussianProposal::isotropic(vec![2.0], 2.0), 0.2)
            .unwrap()
            .with_domination(4.0)
            .unwrap();
        let mut cfg = CoupledConfig::from_kernel(0.4, 4, Metric::identity(1), 1, 0, 2000, 42);
        cfg.rwm_prob = 1.0;
        cfg.m = 0;
        cfg.max_iters = 1;
        assert_eq!(cfg.imh_share, 0.0);
        let partial = run_coupled(&tgt, &q0, &cfg);
        assert_eq!(partial.imh_share, 1.0);
        assert!(partial.states.iter().all(|s| s.imh_share == 1.0));

        let resumed = resume_coupled_with_pi0(&tgt, &q0, partial, &cfg, 1000);
        assert_eq!(resumed.imh_share, 1.0);
        let mut full_cfg = cfg.clone();
        full_cfg.max_iters = 1001;
        let uninterrupted = run_coupled(&tgt, &q0, &full_cfg);
        assert_eq!(
            resumed.states, uninterrupted.states,
            "resumption must reproduce the frozen production kernel exactly"
        );
        assert!(resumed.complete(), "censored {}", resumed.n_censored);
        assert!(
            resumed.mean[0].abs() < 5.0 * resumed.mean_se[0].max(1e-12),
            "mean {} se {} (true 0)",
            resumed.mean[0],
            resumed.mean_se[0]
        );
    }

    /// Legacy resumption without `pi0` refuses to silently switch unfinished
    /// MCI pairs to the reflection branch.
    #[test]
    #[should_panic(expected = "frozen MCI kernel")]
    fn legacy_resume_without_pi0_refuses_to_switch_frozen_mci_kernel() {
        use super::{CoupledConfig, resume_coupled, run_coupled};
        use crate::target::FnTarget;
        use crate::tce::hmc::Metric;
        use crate::tce::proposal::{GaussianProposal, MixtureProposal};

        let tgt = FnTarget::new(
            1,
            |x: &[f64]| -0.5 * x[0] * x[0],
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                -0.5 * x[0] * x[0]
            },
        );
        let q0 = MixtureProposal::defensive(GaussianProposal::isotropic(vec![2.0], 2.0), 0.2)
            .unwrap()
            .with_domination(4.0)
            .unwrap();
        let mut cfg = CoupledConfig::from_kernel(0.4, 4, Metric::identity(1), 1, 0, 8, 42);
        cfg.rwm_prob = 1.0;
        cfg.m = 0;
        cfg.max_iters = 1;
        let partial = run_coupled(&tgt, &q0, &cfg);
        assert_eq!(partial.imh_share, 1.0);
        let _ = resume_coupled(&tgt, partial, &cfg, 1000);
    }

    /// vNext F-11 Item 3 regression: when `n_censored > 0` (even if some pairs finished!),
    /// `summarize` must flag `unbiased_complete == false` and withhold conditioned
    /// `done`-only (`tau <= M`) averages (`NaN` / `unbiased_mean() == None`) until
    /// resumption completes every pair.
    #[test]
    fn censored_run_withholds_conditioned_done_only_averages_until_resumed() {
        use super::{CoupledConfig, resume_coupled_with_pi0, run_coupled};
        use crate::tce::hmc::Metric;

        let (tgt, q0) = bimodal();
        // Reflection-only with tiny `max_iters` so same-basin pairs meet (`done > 0`)
        // while cross-basin pairs are censored (`n_censored > 0`).
        let mut cfg = CoupledConfig::from_kernel(0.4, 4, Metric::identity(1), 1, 1, 32, 99);
        cfg.imh_share = 0.0;
        cfg.rwm_prob = 0.5;
        cfg.m = 2;
        cfg.max_iters = 4;
        let partial = run_coupled(&tgt, &q0, &cfg);
        assert!(
            !partial.meeting_times.is_empty() && partial.n_censored > 0,
            "fixture requires mixed finished ({}) and censored ({}) pairs",
            partial.meeting_times.len(),
            partial.n_censored
        );
        assert!(!partial.unbiased_complete);
        assert!(!partial.complete());
        assert!(partial.unbiased_mean().is_none());
        assert!(partial.mean[0].is_nan());
        assert!(partial.second_moment[0].is_nan());
        assert!(partial.mean_se[0].is_nan());
        assert_eq!(partial.mean_lagged_meeting_count(1000), None);
        #[allow(deprecated)]
        let legacy = partial.tv_bound(1000);
        assert_eq!(legacy.to_bits(), 1.0_f64.to_bits());
        assert!(partial.censored_fraction() > 0.0 && partial.censored_fraction() < 1.0);

        // Zero-pair edge case must also not claim unbiased completion.
        let mut empty_cfg = cfg.clone();
        empty_cfg.n_pairs = 0;
        let empty_res = run_coupled(&tgt, &q0, &empty_cfg);
        assert_eq!(empty_res.n_censored, 0);
        assert!(!empty_res.unbiased_complete);
        assert!(!empty_res.complete());

        // Resuming the censored pairs to completion restores unbiased T0 moments.
        let resumed = resume_coupled_with_pi0(&tgt, &q0, partial, &cfg, 5_000);
        assert_eq!(resumed.n_censored, 0);
        assert!(resumed.unbiased_complete);
        assert!(resumed.complete());
        assert!(resumed.unbiased_mean().is_some());
        assert!(resumed.mean[0].is_finite() && resumed.second_moment[0].is_finite());
    }
}

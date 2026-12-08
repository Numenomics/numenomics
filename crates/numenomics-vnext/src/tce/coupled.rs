//! Tier-`T0` evidence: `L`-lag coupled HMC (Jacob, O'Leary & Atchadé 2020; Heng & Jacob
//! 2019; Biswas, Jacob & Vanetti 2019).
//!
//! The coupled kernel is the mixture, with one common coin, of
//! * a **reflection-maximal coupled random-walk Metropolis** move (probability `gamma`,
//!   scale `2.38 / sqrt(d)` in metric-whitened units), which makes exact meetings
//!   possible, and
//! * **common-random-number HMC** (same momentum, same uniform), which contracts the pair.
//!
//! Each marginal chain is a `pi`-invariant mixture kernel, so
//! `H_{k:m} = MCMC_{k:m} + sum_{t=k+L}^{tau-1} min(1, ceil((t-k)/L)/(m-k+1)) (h(X_t) - h(Y_{t-L}))`
//! is an **unbiased** estimator of `E_pi[h]` for every pair, and
//! `TV(pi_t, pi) <= E[max(0, ceil((tau - L - t) / L))]`.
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
use crate::tce::proposal::Proposal;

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
    /// Number of independent pairs.
    pub n_pairs: usize,
    /// Per-pair iteration cap (censoring time).
    pub max_iters: usize,
    /// Seed.
    pub seed: u64,
}

impl CoupledConfig {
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
            rwm_prob: 1.0 / (1.0 + lag as f64),
            n_pairs,
            max_iters: 1000 * (k.max(1) + lag),
            seed,
        }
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
    /// Unbiased estimate of `E[x]` (mean of `H_{k:m}` over finished pairs).
    pub mean: Vec<f64>,
    /// Unbiased estimate of `E[x^2]`.
    pub second_moment: Vec<f64>,
    /// Monte Carlo standard error of `mean` (i.i.d. pairs).
    pub mean_se: Vec<f64>,
    /// Meeting times `tau` of finished pairs.
    pub meeting_times: Vec<usize>,
    /// All pair states (finished and censored), for resumption.
    pub states: Vec<CoupledPairState>,
    /// Number of censored pairs.
    pub n_censored: usize,
    /// Lag `L`.
    pub lag: usize,
}

impl CoupledResult {
    /// `true` iff every pair met (unbiasedness claim available).
    pub fn complete(&self) -> bool {
        self.n_censored == 0
    }

    /// Empirical TV upper bound at iteration `t`: `mean(max(0, ceil((tau - L - t) / L)))`.
    /// Censored pairs enter with their censoring time (a lower value of the bound).
    pub fn tv_bound(&self, t: usize) -> f64 {
        tv_upper_bound(&self.meeting_times_with_censoring(), self.lag, t)
    }

    fn meeting_times_with_censoring(&self) -> Vec<usize> {
        self.states
            .iter()
            .map(|s| s.tau.unwrap_or(s.t + 1))
            .collect()
    }
}

/// `mean_i max(0, ceil((tau_i - L - t) / L))` (Biswas, Jacob & Vanetti 2019, Thm 2.5).
pub fn tv_upper_bound(taus: &[usize], lag: usize, t: usize) -> f64 {
    if taus.is_empty() {
        return 1.0;
    }
    let l = lag.max(1) as f64;
    taus.iter()
        .map(|&tau| ((tau as f64 - l - t as f64) / l).ceil().max(0.0))
        .sum::<f64>()
        / taus.len() as f64
}

fn h(x: &[f64]) -> Vec<f64> {
    x.iter().copied().chain(x.iter().map(|v| v * v)).collect()
}

/// One marginal (uncoupled) mixture step — used for the first `L` steps of `X`.
fn single_step(
    pot: &TargetPotential<'_>,
    x: &Point,
    cfg: &CoupledConfig,
    rng: &mut Substream,
) -> Point {
    let coin = rng.uniform_f64();
    if coin < cfg.rwm_prob {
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
    }
}

/// One coupled step `(X, Y) -> (X', Y')` with common randomness.
fn coupled_step(
    pot: &TargetPotential<'_>,
    x: &Point,
    y: &Point,
    cfg: &CoupledConfig,
    rng: &mut Substream,
) -> (Point, Point) {
    if x.x == y.x {
        let n = single_step(pot, x, cfg, rng);
        return (n.clone(), n);
    }
    let coin = rng.uniform_f64();
    if coin < cfg.rwm_prob {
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

fn accumulate(st: &mut CoupledPairState, cfg: &CoupledConfig) {
    let t = st.t;
    if (cfg.k..=cfg.m).contains(&t) {
        for (s, v) in st.mcmc_sum.iter_mut().zip(h(&st.x.x)) {
            *s += v;
        }
    }
    if st.tau.is_none() && t >= cfg.k + cfg.lag && t >= cfg.lag {
        let w = ((t - cfg.k) as f64 / cfg.lag as f64).ceil() / (cfg.m - cfg.k + 1) as f64;
        let w = w.min(1.0);
        let hx = h(&st.x.x);
        let hy = h(&st.y.x);
        for j in 0..hx.len() {
            st.bc_sum[j] += w * (hx[j] - hy[j]);
        }
    }
}

fn advance(
    pot: &TargetPotential<'_>,
    mut st: CoupledPairState,
    cfg: &CoupledConfig,
    cap: usize,
) -> CoupledPairState {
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
            st.x = single_step(pot, &st.x, cfg, &mut rng);
        } else {
            let (nx, ny) = coupled_step(pot, &st.x, &st.y, cfg, &mut rng);
            st.x = nx;
            st.y = ny;
        }
        st.t = next_t;
        if st.tau.is_none() && st.t > cfg.lag && st.x.x == st.y.x {
            st.tau = Some(st.t);
        }
        accumulate(&mut st, cfg);
    }
    st
}

fn summarize(states: Vec<CoupledPairState>, cfg: &CoupledConfig) -> CoupledResult {
    let done: Vec<&CoupledPairState> = states.iter().filter(|s| s.done(cfg)).collect();
    let est: Vec<Vec<f64>> = done.iter().map(|s| s.estimate(cfg)).collect();
    let d2 = states.first().map_or(0, |s| s.mcmc_sum.len());
    let d = d2 / 2;
    let col = |j: usize| est.iter().map(|e| e[j]).collect::<Vec<f64>>();
    let mean_v: Vec<f64> = (0..d).map(|j| mean(&col(j))).collect();
    let second: Vec<f64> = (d..d2).map(|j| mean(&col(j))).collect();
    let se: Vec<f64> = (0..d)
        .map(|j| (variance(&col(j)) / est.len().max(1) as f64).sqrt())
        .collect();
    let meeting_times = done.iter().filter_map(|s| s.tau).collect();
    let n_censored = states.len() - done.len();
    CoupledResult {
        mean: mean_v,
        second_moment: second,
        mean_se: se,
        meeting_times,
        states,
        n_censored,
        lag: cfg.lag,
    }
}

/// Run `n_pairs` independent `L`-lag coupled pairs initialized i.i.d. from `pi0`.
pub fn run_coupled(target: &dyn Target, pi0: &dyn Proposal, cfg: &CoupledConfig) -> CoupledResult {
    let pot = TargetPotential(target);
    let d = target.dim();
    let states: Vec<CoupledPairState> = par_map(cfg.n_pairs, |i| {
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::CoupledPair,
            i as u64,
            StreamTag::Proposal,
            0,
        );
        let draw = |rng: &mut Substream| loop {
            if let Some(p) = Point::new(&pot, pi0.sample(rng)) {
                break p;
            }
        };
        let x = draw(&mut rng);
        let y = draw(&mut rng);
        let mut st = CoupledPairState {
            pair: i as u64,
            x,
            y,
            t: 0,
            tau: None,
            mcmc_sum: vec![0.0; 2 * d],
            bc_sum: vec![0.0; 2 * d],
        };
        accumulate(&mut st, cfg);
        advance(&pot, st, cfg, cfg.max_iters)
    });
    summarize(states, cfg)
}

/// Resume censored pairs for up to `extra_iters` more iterations each.
pub fn resume_coupled(
    target: &dyn Target,
    prev: CoupledResult,
    cfg: &CoupledConfig,
    extra_iters: usize,
) -> CoupledResult {
    let pot = TargetPotential(target);
    let states = prev.states;
    let out: Vec<CoupledPairState> = par_map(states.len(), |i| {
        let s = states[i].clone();
        let cap = s.t + extra_iters;
        advance(&pot, s, cfg, cap)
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
}

impl From<&CoupledResult> for MeetingSummary {
    fn from(r: &CoupledResult) -> Self {
        Self {
            lag: r.lag,
            meeting_times: r.meeting_times.clone(),
            n_censored: r.n_censored,
        }
    }
}

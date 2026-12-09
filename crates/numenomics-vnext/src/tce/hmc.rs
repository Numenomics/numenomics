//! Fixed-length (branchless) HMC transitions with diagonal or dense metrics, Rao–Blackwell
//! proposal recycling, and the tempered potential used by SMC.
//!
//! A [`Potential`] returns the log-density *and* an auxiliary scalar carried with each
//! state (for tempered SMC: the log-likelihood ratio `ln pi - ln q0`), so the incremental
//! weights of the next stage need no extra evaluations.

use numenomics_core::rng::Substream;

use crate::linalg;
use crate::target::Target;
use crate::tce::proposal::Proposal;

/// Log-density with an auxiliary carried scalar.
pub trait Potential: Sync {
    /// Dimension.
    fn dim(&self) -> usize;
    /// `(ln p(x), aux(x))`, gradient of `ln p` written to `grad`.
    fn eval(&self, x: &[f64], grad: &mut [f64]) -> (f64, f64);
}

/// [`Target`] as a [`Potential`] (`aux = 0`).
pub struct TargetPotential<'a>(pub &'a dyn Target);

impl core::fmt::Debug for TargetPotential<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TargetPotential")
            .field("dim", &self.0.dim())
            .finish()
    }
}

impl Potential for TargetPotential<'_> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn eval(&self, x: &[f64], grad: &mut [f64]) -> (f64, f64) {
        (self.0.log_density_grad(x, grad), 0.0)
    }
}

/// Geometric tempering path `ln pi_beta = (1 - beta) ln q0 + beta ln pi`, with
/// `aux = ln pi - ln q0`.
pub struct Tempered<'a> {
    /// Target.
    pub target: &'a dyn Target,
    /// Normalized reference.
    pub q0: &'a dyn Proposal,
    /// Inverse temperature.
    pub beta: f64,
}

impl core::fmt::Debug for Tempered<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Tempered")
            .field("beta", &self.beta)
            .finish()
    }
}

impl Potential for Tempered<'_> {
    fn dim(&self) -> usize {
        self.target.dim()
    }
    fn eval(&self, x: &[f64], grad: &mut [f64]) -> (f64, f64) {
        let d = x.len();
        let mut gq = vec![0.0; d];
        let lq = self.q0.log_prob_grad(x, &mut gq);
        if self.beta <= 0.0 {
            grad.copy_from_slice(&gq);
            let lp = self.target.log_density(x);
            return (lq, lp - lq);
        }
        let lp = self.target.log_density_grad(x, grad);
        if !lp.is_finite() || !lq.is_finite() {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        for i in 0..d {
            grad[i] = (1.0 - self.beta) * gq[i] + self.beta * grad[i];
        }
        ((1.0 - self.beta) * lq + self.beta * lp, lp - lq)
    }
}

/// HMC metric (inverse mass `M^{-1}` = target covariance estimate).
#[derive(Clone, Debug, PartialEq)]
pub enum Metric {
    /// Diagonal `M^{-1} = diag(v)`.
    Diag(Vec<f64>),
    /// Dense `M^{-1} = L L^T` (lower Cholesky `L`, row-major).
    Dense(Vec<f64>),
}

impl Metric {
    /// Identity metric.
    pub fn identity(d: usize) -> Self {
        Self::Diag(vec![1.0; d])
    }

    /// Metric from a covariance estimate: dense when `n_samples > d` and the Cholesky
    /// succeeds (positive-definite sample covariance), diagonal otherwise. This is the
    /// fill-in/memory law of §4 restricted to the dense/diagonal families.
    pub fn from_samples(samples: &[&[f64]], weights: Option<&[f64]>) -> Self {
        let n = samples.len();
        let d = samples.first().map_or(0, |s| s.len());
        if n == 0 || d == 0 {
            return Self::identity(d);
        }
        let uniform = vec![1.0 / n as f64; n];
        let w = weights.unwrap_or(&uniform);
        let mut mean = vec![0.0; d];
        for (s, &wi) in samples.iter().zip(w) {
            for j in 0..d {
                mean[j] += wi * s[j];
            }
        }
        let mut cov = vec![0.0; d * d];
        for (s, &wi) in samples.iter().zip(w) {
            for i in 0..d {
                let di = s[i] - mean[i];
                for j in 0..=i {
                    cov[i * d + j] += wi * di * (s[j] - mean[j]);
                }
            }
        }
        for i in 0..d {
            for j in 0..i {
                cov[j * d + i] = cov[i * d + j];
            }
        }
        let ess = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
        if ess > (d + 1) as f64 {
            let mut l = cov.clone();
            if linalg::cholesky(&mut l, d).is_ok() {
                return Self::Dense(l);
            }
        }
        Self::Diag(
            (0..d)
                .map(|i| {
                    let v = cov[i * d + i];
                    if v > 0.0 && v.is_finite() { v } else { 1.0 }
                })
                .collect(),
        )
    }

    /// Diagonal of `M^{-1}` (marginal variances), for diagonal-metric fallbacks.
    pub fn diag_variances(&self) -> Vec<f64> {
        match self {
            Self::Diag(v) => v.clone(),
            Self::Dense(l) => {
                let d = (l.len() as f64).sqrt().round() as usize;
                (0..d)
                    .map(|r| (0..=r).map(|c| l[r * d + c] * l[r * d + c]).sum())
                    .collect()
            }
        }
    }

    /// Sample momentum `p ~ N(0, M)`.
    pub fn sample_momentum(&self, rng: &mut Substream, d: usize) -> Vec<f64> {
        let mut z = vec![0.0; d];
        rng.fill_normal_f64(&mut z);
        match self {
            Self::Diag(v) => z.iter().zip(v).map(|(zi, vi)| zi / vi.sqrt()).collect(),
            Self::Dense(l) => {
                // p = L^{-T} z  =>  Cov(p) = (L L^T)^{-1} = M.
                linalg::solve_upper_t(l, d, &mut z);
                z
            }
        }
    }

    /// Velocity `M^{-1} p`.
    pub fn velocity(&self, p: &[f64]) -> Vec<f64> {
        match self {
            Self::Diag(v) => p.iter().zip(v).map(|(a, b)| a * b).collect(),
            Self::Dense(l) => {
                let d = p.len();
                let lt = linalg::mul_lower_t(l, d, p);
                linalg::mul_lower(l, d, &lt)
            }
        }
    }

    /// Kinetic energy `p^T M^{-1} p / 2`.
    pub fn kinetic(&self, p: &[f64]) -> f64 {
        match self {
            Self::Diag(v) => 0.5 * p.iter().zip(v).map(|(a, b)| a * a * b).sum::<f64>(),
            Self::Dense(l) => {
                let lt = linalg::mul_lower_t(l, p.len(), p);
                0.5 * lt.iter().map(|x| x * x).sum::<f64>()
            }
        }
    }

    /// Squared norm `x^T M x` in metric units (`M = (M^{-1})^{-1}`).
    pub fn mass_norm2(&self, x: &[f64]) -> f64 {
        match self {
            Self::Diag(v) => x.iter().zip(v).map(|(a, b)| a * a / b).sum(),
            Self::Dense(l) => {
                let mut z = x.to_vec();
                linalg::solve_lower(l, x.len(), &mut z);
                z.iter().map(|a| a * a).sum()
            }
        }
    }
}

/// A state with cached log-density, auxiliary scalar and gradient.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    /// Position.
    pub x: Vec<f64>,
    /// Log-density.
    pub lp: f64,
    /// Auxiliary carried scalar.
    pub aux: f64,
    /// Gradient.
    pub grad: Vec<f64>,
}

impl Point {
    /// Evaluate a point (`None` outside the support).
    pub fn new(pot: &dyn Potential, x: Vec<f64>) -> Option<Self> {
        let mut grad = vec![0.0; x.len()];
        let (lp, aux) = pot.eval(&x, &mut grad);
        (lp.is_finite() && grad.iter().all(|g| g.is_finite())).then_some(Self { x, lp, aux, grad })
    }
}

/// Outcome of one HMC transition.
#[derive(Clone, Debug, PartialEq)]
pub struct HmcOutcome {
    /// Next state.
    pub next: Point,
    /// Metropolis acceptance probability `a = min(1, e^{-dH})`.
    pub accept_prob: f64,
    /// Whether the proposal was accepted.
    pub accepted: bool,
    /// Proposal (end of trajectory), for Rao–Blackwell recycling and ChEES.
    pub proposal: Option<Point>,
    /// Final momentum of the trajectory.
    pub p_end: Vec<f64>,
    /// Hamiltonian error (`+inf` on divergence).
    pub energy_error: f64,
    /// Trajectory left the support or produced non-finite energy.
    pub divergent: bool,
    /// Gradient evaluations used.
    pub n_grads: usize,
}

/// Energy error beyond which a leapfrog trajectory is declared divergent and stopped
/// (Betancourt 2017; Stan's `max_deltaH`): acceptance is then below `e^{-1000}`.
pub const MAX_ENERGY_ERROR: f64 = 1000.0;

/// One HMC transition with `n_steps` leapfrog steps of size `eps`.
pub fn hmc_transition(
    pot: &dyn Potential,
    cur: &Point,
    eps: f64,
    n_steps: usize,
    metric: &Metric,
    rng: &mut Substream,
) -> HmcOutcome {
    let d = cur.x.len();
    let p0 = metric.sample_momentum(rng, d);
    let h0 = -cur.lp + metric.kinetic(&p0);
    let mut x = cur.x.clone();
    let mut p = p0;
    let mut grad = cur.grad.clone();
    let mut lp = cur.lp;
    let mut aux = cur.aux;
    let mut n_grads = 0;
    let mut divergent = false;
    for _ in 0..n_steps.max(1) {
        for i in 0..d {
            p[i] += 0.5 * eps * grad[i];
        }
        let v = metric.velocity(&p);
        for i in 0..d {
            x[i] += eps * v[i];
        }
        let (l, a) = pot.eval(&x, &mut grad);
        n_grads += 1;
        if !l.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            divergent = true;
            break;
        }
        lp = l;
        aux = a;
        for i in 0..d {
            p[i] += 0.5 * eps * grad[i];
        }
        // Runaway trajectory: the energy error already exceeds MAX_ENERGY_ERROR, the
        // proposal's acceptance is below e^{-1000}; stop integrating (Stan's rule).
        if -lp + metric.kinetic(&p) - h0 > MAX_ENERGY_ERROR {
            divergent = true;
            break;
        }
    }
    let u = rng.uniform_f64();
    if divergent {
        return HmcOutcome {
            next: cur.clone(),
            accept_prob: 0.0,
            accepted: false,
            proposal: None,
            p_end: p,
            energy_error: f64::INFINITY,
            divergent: true,
            n_grads,
        };
    }
    let h1 = -lp + metric.kinetic(&p);
    let dh = h1 - h0;
    if !dh.is_finite() {
        return HmcOutcome {
            next: cur.clone(),
            accept_prob: 0.0,
            accepted: false,
            proposal: None,
            p_end: p,
            energy_error: f64::INFINITY,
            divergent: true,
            n_grads,
        };
    }
    let a = (-dh).exp().min(1.0);
    let prop = Point { x, lp, aux, grad };
    let accepted = u < a;
    HmcOutcome {
        next: if accepted { prop.clone() } else { cur.clone() },
        accept_prob: a,
        accepted,
        proposal: Some(prop),
        p_end: p,
        energy_error: dh,
        divergent: false,
        n_grads,
    }
}

/// Rao–Blackwellized (#96 proposal recycling) running moments: each transition contributes
/// `a h(x') + (1 - a) h(x)`, the conditional expectation of the next state given the
/// proposal — an unbiased replacement of `h(next)` with no extra evaluations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RbMoments {
    /// Sum of RB first moments.
    pub sum: Vec<f64>,
    /// Sum of RB second moments.
    pub sum_sq: Vec<f64>,
    /// Number of transitions.
    pub n: usize,
}

impl RbMoments {
    /// Zeroed accumulator.
    pub fn new(d: usize) -> Self {
        Self {
            sum: vec![0.0; d],
            sum_sq: vec![0.0; d],
            n: 0,
        }
    }

    /// Record one transition from `cur` with outcome `out`.
    pub fn record(&mut self, cur: &[f64], out: &HmcOutcome) {
        let a = out.accept_prob;
        for i in 0..cur.len() {
            let (xp, xc) = match &out.proposal {
                Some(p) => (p.x[i], cur[i]),
                None => (cur[i], cur[i]),
            };
            self.sum[i] += a * xp + (1.0 - a) * xc;
            self.sum_sq[i] += a * xp * xp + (1.0 - a) * xc * xc;
        }
        self.n += 1;
    }

    /// Merge another accumulator.
    pub fn merge(&mut self, o: &Self) {
        for i in 0..self.sum.len() {
            self.sum[i] += o.sum[i];
            self.sum_sq[i] += o.sum_sq[i];
        }
        self.n += o.n;
    }

    /// RB means.
    pub fn mean(&self) -> Vec<f64> {
        self.sum.iter().map(|s| s / self.n.max(1) as f64).collect()
    }

    /// RB variances.
    pub fn var(&self) -> Vec<f64> {
        let m = self.mean();
        self.sum_sq
            .iter()
            .zip(&m)
            .map(|(s, mi)| s / self.n.max(1) as f64 - mi * mi)
            .collect()
    }
}

/// Nesterov dual averaging of `ln eps` (Hoffman & Gelman 2014, their standard adaptive
/// start `gamma = 0.05`, `t0 = 10`, `kappa = 0.75`, class `A`).
#[derive(Clone, Debug, PartialEq)]
pub struct DualAveraging {
    mu: f64,
    h_bar: f64,
    log_eps: f64,
    log_eps_bar: f64,
    t: f64,
    target: f64,
}

impl DualAveraging {
    /// Start at `eps0` targeting acceptance `target`.
    pub fn new(eps0: f64, target: f64) -> Self {
        Self {
            mu: (10.0 * eps0).ln(),
            h_bar: 0.0,
            log_eps: eps0.ln(),
            log_eps_bar: eps0.ln(),
            t: 0.0,
            target,
        }
    }

    /// Update with an observed acceptance statistic; returns the new `eps`.
    pub fn update(&mut self, accept: f64) -> f64 {
        self.t += 1.0;
        let eta = 1.0 / (self.t + 10.0);
        self.h_bar = (1.0 - eta) * self.h_bar + eta * (self.target - accept);
        self.log_eps = self.mu - self.t.sqrt() / 0.05 * self.h_bar;
        let w = self.t.powf(-0.75);
        self.log_eps_bar = w * self.log_eps + (1.0 - w) * self.log_eps_bar;
        self.log_eps.exp()
    }

    /// Current iterate.
    pub fn eps(&self) -> f64 {
        self.log_eps.exp()
    }

    /// Averaged (final) step size.
    pub fn final_eps(&self) -> f64 {
        self.log_eps_bar.exp()
    }
}

/// Asymptotically optimal HMC acceptance rate (Beskos, Pillai, Roberts, Sanz-Serna & Stuart
/// 2013): `0.651` (theorem boundary, class `T`).
pub const HMC_OPTIMAL_ACCEPT: f64 = 0.651;

/// Quarter period of the unit harmonic oscillator `pi / 2`: the integration time that
/// first decorrelates a standardized Gaussian coordinate (class `T`); jittered trajectory
/// lengths are drawn uniformly on `(0, pi)` around it.
pub const QUARTER_PERIOD: f64 = core::f64::consts::FRAC_PI_2;

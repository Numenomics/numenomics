//! Fixed-length (branchless) HMC transitions with diagonal or dense metrics, Rao–Blackwell
//! proposal recycling, and the tempered potential used by SMC.
//!
//! A [`Potential`] returns the log-density *and* an auxiliary scalar carried with each
//! state (for tempered SMC: the log-likelihood ratio `ln pi - ln q0`), so the incremental
//! weights of the next stage need no extra evaluations.

use core::cell::RefCell;

use numenomics_cert_pdmp::cert_core::VarianceSplit;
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

std::thread_local! {
    /// Scratch for the reference gradient of [`Tempered::eval`].
    static TEMPERED_GQ: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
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
        if self.beta <= 0.0 {
            let lq = self.q0.log_prob_grad(x, grad);
            let lp = self.target.log_density(x);
            return (lq, lp - lq);
        }
        // Per-thread reference-gradient scratch: no allocation per leapfrog step.
        TEMPERED_GQ.with_borrow_mut(|gq| {
            gq.resize(d, 0.0);
            let lq = self.q0.log_prob_grad(x, gq);
            let lp = self.target.log_density_grad(x, grad);
            if !lp.is_finite() || !lq.is_finite() {
                return (f64::NEG_INFINITY, f64::NEG_INFINITY);
            }
            for i in 0..d {
                grad[i] = (1.0 - self.beta) * gq[i] + self.beta * grad[i];
            }
            ((1.0 - self.beta) * lq + self.beta * lp, lp - lq)
        })
    }
}

/// HMC metric (inverse mass `M^{-1}` = target covariance estimate).
#[derive(Clone, Debug, PartialEq)]
pub enum Metric {
    /// Diagonal `M^{-1} = diag(v)`.
    Diag(Vec<f64>),
    /// Dense `M^{-1} = L L^T` (lower Cholesky `L`, row-major).
    Dense(Vec<f64>),
    /// Low-rank + diagonal Fisher-draw geometric-mean metric (`O(r d)`).
    LowRankDiag(crate::tce::metric_adapt::LowRankDiagMetric),
}

/// Number of free parameters `d * (d + 1) / 2` in a symmetric `d x d` covariance matrix,
/// dividing the even factor before multiplying to avoid spurious overflow.
pub fn dense_cov_dof(d: usize) -> Option<usize> {
    if d.is_multiple_of(2) {
        (d / 2).checked_mul(d.checked_add(1)?)
    } else {
        d.checked_mul(d.checked_add(1)? / 2)
    }
}

impl Metric {
    /// Identity metric.
    pub fn identity(d: usize) -> Self {
        Self::Diag(vec![1.0; d])
    }

    /// Metric from a covariance estimate: dense when the weighted effective sample size
    /// exceeds `d + 1` and the Cholesky succeeds (positive-definite sample covariance),
    /// diagonal otherwise. This is the fill-in/memory law of §4 restricted to the
    /// dense/diagonal families.
    pub fn from_samples(samples: &[&[f64]], weights: Option<&[f64]>) -> Self {
        Self::from_samples_with_corr(samples, weights, 1.0)
    }

    /// [`Self::from_samples`] where consecutive samples come from chains of length `corr`
    /// (e.g. `P = steps_per_lane` in waste-free SMC), so the independent effective sample
    /// size for the Wishart nonsingularity threshold `ess_indep > d + 1` is `ess / corr`.
    pub fn from_samples_with_corr(samples: &[&[f64]], weights: Option<&[f64]>, corr: f64) -> Self {
        let n = samples.len();
        let d = samples.first().map_or(0, |s| s.len());
        if n == 0 || d == 0 {
            return Self::identity(d);
        }
        let mut mean = vec![0.0; d];
        match weights {
            None => {
                let inv_n = 1.0 / n as f64;
                for s in samples {
                    for (m, &x) in mean.iter_mut().zip(*s) {
                        *m += x;
                    }
                }
                for m in &mut mean {
                    *m *= inv_n;
                }
            }
            Some(w) => {
                for (s, &wi) in samples.iter().zip(w) {
                    for (m, &x) in mean.iter_mut().zip(*s) {
                        *m += wi * x;
                    }
                }
            }
        }
        Self::from_centered_samples(samples, weights, &[mean.as_slice()], None, d, corr)
    }

    /// Pooled **within-cluster** metric: each sample is centred on the weighted mean of its
    /// own cluster (`labels[n]`) before the covariance is formed, so a multimodal cloud
    /// yields the local (within-basin) geometry rather than the inflated between-mode
    /// covariance. Same dense / diagonal law as [`Self::from_samples`].
    pub fn from_clustered_samples(
        samples: &[&[f64]],
        weights: Option<&[f64]>,
        labels: &[usize],
    ) -> Self {
        Self::from_clustered_samples_with_corr(samples, weights, labels, 1.0)
    }

    /// [`Self::from_clustered_samples`] with chain-length correlation factor `corr >= 1`.
    pub fn from_clustered_samples_with_corr(
        samples: &[&[f64]],
        weights: Option<&[f64]>,
        labels: &[usize],
        corr: f64,
    ) -> Self {
        let n = samples.len();
        let d = samples.first().map_or(0, |s| s.len());
        if n == 0 || d == 0 || labels.len() != n {
            return Self::from_samples_with_corr(samples, weights, corr);
        }
        let k = labels.iter().copied().max().map_or(1, |m| m + 1);
        let mut means = vec![vec![0.0; d]; k];
        let mut mass = vec![0.0; k];
        match weights {
            None => {
                for (s, &c) in samples.iter().zip(labels) {
                    mass[c] += 1.0;
                    for (m, &x) in means[c].iter_mut().zip(*s) {
                        *m += x;
                    }
                }
            }
            Some(w) => {
                for ((s, &wi), &c) in samples.iter().zip(w).zip(labels) {
                    mass[c] += wi;
                    for (m, &x) in means[c].iter_mut().zip(*s) {
                        *m += wi * x;
                    }
                }
            }
        }
        for (m, &z) in means.iter_mut().zip(&mass) {
            if z > 0.0 {
                let inv_z = 1.0 / z;
                for v in m.iter_mut() {
                    *v *= inv_z;
                }
            }
        }
        let center_refs: Vec<&[f64]> = means.iter().map(Vec::as_slice).collect();
        Self::from_centered_samples(samples, weights, &center_refs, Some(labels), d, corr)
    }

    /// Covariance law from samples centred on `centers` (either shared `centers[0]` when
    /// `center_idx` is `None`, or per-cluster `centers[center_idx[t]]`), with normalized
    /// weights `weights` (`None` = uniform `1 / n`).
    ///
    /// Exact degrees-of-freedom guard: a symmetric `d x d` covariance matrix has
    /// `p_cov = d * (d + 1) / 2` free parameters; when `ess_indep < p_cov` (or
    /// `ess_indep <= d + 1`), dense estimation is rank-deficient/underdetermined, so we
    /// fall back directly to `O(N d)` diagonal variances without forming `d x d` or
    /// running `O(d^3)` Cholesky.
    fn from_centered_samples(
        samples: &[&[f64]],
        weights: Option<&[f64]>,
        centers: &[&[f64]],
        center_idx: Option<&[usize]>,
        d: usize,
        corr: f64,
    ) -> Self {
        let n = samples.len();
        let ess = match weights {
            None => n as f64,
            Some(w) => 1.0 / w.iter().map(|x| x * x).sum::<f64>(),
        };
        let ess_indep = ess / corr.max(1.0);
        if ess_indep <= (d + 1) as f64
            || dense_cov_dof(d).is_none_or(|p_cov| ess_indep < p_cov as f64)
        {
            let mut diag = vec![0.0; d];
            match weights {
                None => {
                    let inv_n = 1.0 / n as f64;
                    for (t, &s) in samples.iter().enumerate() {
                        let mu = match center_idx {
                            None => centers[0],
                            Some(idx) => centers[idx[t]],
                        };
                        for j in 0..d {
                            let y = s[j] - mu[j];
                            diag[j] += y * y;
                        }
                    }
                    for v in &mut diag {
                        *v *= inv_n;
                        if !(*v > 0.0 && v.is_finite()) {
                            *v = 1.0;
                        }
                    }
                }
                Some(w) => {
                    for (t, (&s, &wi)) in samples.iter().zip(w).enumerate() {
                        let mu = match center_idx {
                            None => centers[0],
                            Some(idx) => centers[idx[t]],
                        };
                        for j in 0..d {
                            let y = s[j] - mu[j];
                            diag[j] += wi * y * y;
                        }
                    }
                    for v in &mut diag {
                        if !(*v > 0.0 && v.is_finite()) {
                            *v = 1.0;
                        }
                    }
                }
            }
            return Self::Diag(diag);
        }

        let scale = if weights.is_none() {
            1.0 / n as f64
        } else {
            1.0
        };
        let mut cov =
            crate::num::weighted_cov_syrk(samples, weights, centers, center_idx, d, scale);
        // Save the diagonal before in-place Cholesky so failure falls back without `cov.clone()`.
        let diag_backup: Vec<f64> = (0..d).map(|i| cov[i * d + i]).collect();
        if linalg::cholesky(&mut cov, d).is_ok() {
            return Self::Dense(cov);
        }
        Self::Diag(
            diag_backup
                .into_iter()
                .map(|v| if v > 0.0 && v.is_finite() { v } else { 1.0 })
                .collect(),
        )
    }

    /// Nutpie geometric-mean + low-rank metric from both draws and log-density gradients.
    ///
    /// Uses `sqrt(Var(theta_i) / Var(d_i log_pi))` on the diagonal, and when
    /// `ess_indep > d + 1` (Wishart nonsingularity boundary) extracts low-rank Fisher-draw
    /// geometric-mean directions via [`crate::tce::metric_adapt::LowRankDiagMetric`].
    pub fn from_draws_and_grads(
        draws: &[&[f64]],
        grads: &[&[f64]],
        weights: Option<&[f64]>,
        corr: f64,
    ) -> Self {
        let n = draws.len();
        let d = draws.first().map_or(0, |s| s.len());
        if n == 0 || d == 0 {
            return Self::identity(d);
        }
        if grads.len() != n {
            return Self::from_samples_with_corr(draws, weights, corr);
        }
        let ess = match weights {
            None => n as f64,
            Some(wr) => {
                let s: f64 = wr
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .sum();
                if s > 0.0 {
                    let sq: f64 = wr
                        .iter()
                        .copied()
                        .filter(|x| x.is_finite() && *x > 0.0)
                        .map(|x| (x / s) * (x / s))
                        .sum();
                    if sq > 0.0 { 1.0 / sq } else { 0.0 }
                } else {
                    0.0
                }
            }
        };
        let ess_indep = ess / corr.max(1.0);
        if ess_indep > (d + 1) as f64 && d > 1 {
            let max_rank = d.min((ess_indep as usize).saturating_sub(1));
            let lr = crate::tce::metric_adapt::LowRankDiagMetric::from_draws_and_grads(
                draws, grads, weights, max_rank,
            );
            if lr.rank() > 0 {
                return Self::LowRankDiag(lr);
            }
        }
        Self::Diag(crate::tce::metric_adapt::geometric_mean_diag_inv_mass(
            draws, grads, weights,
        ))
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
            Self::LowRankDiag(m) => m.diag_variances(),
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
            Self::LowRankDiag(m) => m.sample_momentum(rng),
        }
    }

    /// Velocity `M^{-1} p`.
    pub fn velocity(&self, p: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0; p.len()];
        let mut lt = vec![0.0; p.len()];
        self.velocity_into(p, &mut v, &mut lt);
        v
    }

    /// Velocity `M^{-1} p` into `out` (`lt` is a length-`d` scratch for the dense case).
    pub fn velocity_into(&self, p: &[f64], out: &mut [f64], lt: &mut [f64]) {
        match self {
            Self::Diag(v) => {
                for ((o, a), b) in out.iter_mut().zip(p).zip(v) {
                    *o = a * b;
                }
            }
            Self::Dense(l) => {
                let d = p.len();
                linalg::mul_lower_t_into(l, d, p, lt);
                linalg::mul_lower_into(l, d, lt, out);
            }
            Self::LowRankDiag(m) => m.velocity_into(p, out),
        }
    }

    /// Kinetic energy `p^T M^{-1} p / 2`.
    pub fn kinetic(&self, p: &[f64]) -> f64 {
        let mut lt = vec![0.0; p.len()];
        self.kinetic_with_scratch(p, &mut lt)
    }

    /// Kinetic energy with a caller-owned length-`d` scratch (no allocation).
    pub fn kinetic_with_scratch(&self, p: &[f64], lt: &mut [f64]) -> f64 {
        match self {
            Self::Diag(v) => 0.5 * p.iter().zip(v).map(|(a, b)| a * a * b).sum::<f64>(),
            Self::Dense(l) => {
                linalg::mul_lower_t_into(l, p.len(), p, lt);
                0.5 * linalg::dot(lt, lt)
            }
            Self::LowRankDiag(m) => m.kinetic(p),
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
            Self::LowRankDiag(m) => m.mass_norm2(x),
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

/// Energy error beyond which a transition is declared divergent (Betancourt 2017; Stan's
/// `max_deltaH`): acceptance is then below `e^{-1000}`.
///
/// The check is applied **symmetrically at the endpoint**, `|H(z') - H(z)| >
/// MAX_ENERGY_ERROR` (`F-18`): the rejection indicator is the same for `z -> z'` and the
/// time-reversed `z' -> z`, so the kernel keeps exact detailed balance. Within the
/// trajectory only non-finite states stop integration (an asymmetric start-relative
/// excursion test would break reversibility).
pub const MAX_ENERGY_ERROR: f64 = 1000.0;

/// Reusable per-chain leapfrog buffers (`v = M^{-1} p`, dense-metric scratch `lt`), so a
/// transition allocates nothing per leapfrog step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HmcScratch {
    v: Vec<f64>,
    lt: Vec<f64>,
}

impl HmcScratch {
    /// Buffers for dimension `d`.
    pub fn new(d: usize) -> Self {
        Self {
            v: vec![0.0; d],
            lt: vec![0.0; d],
        }
    }

    fn fit(&mut self, d: usize) {
        if self.v.len() != d {
            self.v.resize(d, 0.0);
            self.lt.resize(d, 0.0);
        }
    }
}

/// One HMC transition with `n_steps` leapfrog steps of size `eps`.
pub fn hmc_transition(
    pot: &dyn Potential,
    cur: &Point,
    eps: f64,
    n_steps: usize,
    metric: &Metric,
    rng: &mut Substream,
) -> HmcOutcome {
    let mut scratch = HmcScratch::new(cur.x.len());
    hmc_transition_with(pot, cur, eps, n_steps, metric, rng, &mut scratch)
}

/// [`hmc_transition`] with caller-owned [`HmcScratch`] (zero allocation per leapfrog step;
/// bit-identical results).
pub fn hmc_transition_with(
    pot: &dyn Potential,
    cur: &Point,
    eps: f64,
    n_steps: usize,
    metric: &Metric,
    rng: &mut Substream,
    scratch: &mut HmcScratch,
) -> HmcOutcome {
    let p0 = metric.sample_momentum(rng, cur.x.len());
    leapfrog_and_mh(pot, cur, p0, eps, n_steps, metric, rng, scratch)
}

/// Horowitz–Neal (1991) partial momentum refreshment (PMR) HMC transition.
///
/// Refreshes momentum before leapfrog via `p' = cos_phi * p + sin_phi * xi` where
/// `xi ~ N(0, M)` and `sin_phi = sqrt(1 - cos_phi^2)`. On MH acceptance, `p_state` is
/// updated to the trajectory's final momentum `p*`; on rejection (including symmetric
/// divergence rejection), `p_state` is negated to `-p'` to preserve exact
/// `pi(x) N(p; 0, M)` invariance (generalized detailed balance).
///
/// When `cos_phi == 0.0`, this reduces to standard full-refreshment HMC.
#[allow(clippy::too_many_arguments)]
pub fn hmc_pmr_transition_with(
    pot: &dyn Potential,
    cur: &Point,
    p_state: &mut [f64],
    cos_phi: f64,
    eps: f64,
    n_steps: usize,
    metric: &Metric,
    rng: &mut Substream,
    scratch: &mut HmcScratch,
) -> HmcOutcome {
    let d = cur.x.len();
    let cos_phi = cos_phi.clamp(-1.0, 1.0);
    let xi = metric.sample_momentum(rng, d);
    let p0 = if p_state.len() != d || cos_phi == 0.0 {
        xi
    } else {
        let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
        let mut p = Vec::with_capacity(d);
        for i in 0..d {
            p.push(cos_phi * p_state[i] + sin_phi * xi[i]);
        }
        p
    };
    if p_state.len() == d {
        p_state.copy_from_slice(&p0);
    }
    let out = leapfrog_and_mh(pot, cur, p0, eps, n_steps, metric, rng, scratch);
    if p_state.len() == d {
        if out.accepted {
            p_state.copy_from_slice(&out.p_end);
        } else {
            for v in p_state.iter_mut() {
                *v = -*v;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn leapfrog_and_mh(
    pot: &dyn Potential,
    cur: &Point,
    p0: Vec<f64>,
    eps: f64,
    n_steps: usize,
    metric: &Metric,
    rng: &mut Substream,
    scratch: &mut HmcScratch,
) -> HmcOutcome {
    let d = cur.x.len();
    scratch.fit(d);
    let HmcScratch { v, lt } = scratch;
    let h0 = -cur.lp + metric.kinetic_with_scratch(&p0, lt);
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
        metric.velocity_into(&p, v, lt);
        for i in 0..d {
            x[i] += eps * v[i];
        }
        let (l, a) = pot.eval(&x, &mut grad);
        n_grads += 1;
        // Only a non-finite state stops the trajectory early (it has left the support).
        if !l.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            divergent = true;
            break;
        }
        lp = l;
        aux = a;
        for i in 0..d {
            p[i] += 0.5 * eps * grad[i];
        }
    }
    let u = rng.uniform_f64();
    let dh = if divergent {
        f64::INFINITY
    } else {
        -lp + metric.kinetic_with_scratch(&p, lt) - h0
    };
    // Symmetric endpoint rule (F-18): reject iff |dH| exceeds the bound (or is non-finite).
    if !(dh.abs() <= MAX_ENERGY_ERROR) {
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
///
/// `sum_sq` accumulates `E[h(next)^2 | proposal]`, so [`Self::var`] is the variance of the
/// raw `X = h(next)`; `sum_within` accumulates `Var(X | proposal) = a (1 - a) (h(x') -
/// h(x))^2`, which conditioning removes. [`Self::variance_split`] reports the exact
/// Pythagorean split and the achieved Rao–Blackwell gain.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RbMoments {
    /// Sum of RB first moments.
    pub sum: Vec<f64>,
    /// Sum of RB second moments.
    pub sum_sq: Vec<f64>,
    /// Sum of within-transition conditional variances `a (1 - a) (h(x') - h(x))^2`.
    pub sum_within: Vec<f64>,
    /// Number of transitions.
    pub n: usize,
}

impl RbMoments {
    /// Zeroed accumulator.
    pub fn new(d: usize) -> Self {
        Self {
            sum: vec![0.0; d],
            sum_sq: vec![0.0; d],
            sum_within: vec![0.0; d],
            n: 0,
        }
    }

    /// Record one transition from `cur` with outcome `out`.
    pub fn record(&mut self, cur: &[f64], out: &HmcOutcome) {
        self.record_mapped(cur, out, None);
    }

    /// Record one transition from `cur` with outcome `out`, optionally pushing states
    /// forward through `map` (`theta = T(z)`) before accumulating Rao-Blackwell moments.
    pub fn record_mapped(
        &mut self,
        cur: &[f64],
        out: &HmcOutcome,
        map: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)>,
    ) {
        let a = out.accept_prob;
        if let Some(f) = map {
            let xc_vec = f(cur);
            let xp_vec = out.proposal.as_ref().map(|p| f(&p.x));
            let xp_slice = xp_vec.as_deref().unwrap_or(&xc_vec);
            for i in 0..self.sum.len().min(xc_vec.len()).min(xp_slice.len()) {
                let (xp, xc) = (xp_slice[i], xc_vec[i]);
                self.sum[i] += a * xp + (1.0 - a) * xc;
                self.sum_sq[i] += a * xp * xp + (1.0 - a) * xc * xc;
                self.sum_within[i] += a * (1.0 - a) * (xp - xc) * (xp - xc);
            }
        } else {
            for i in 0..cur.len() {
                let (xp, xc) = match &out.proposal {
                    Some(p) => (p.x[i], cur[i]),
                    None => (cur[i], cur[i]),
                };
                self.sum[i] += a * xp + (1.0 - a) * xc;
                self.sum_sq[i] += a * xp * xp + (1.0 - a) * xc * xc;
                self.sum_within[i] += a * (1.0 - a) * (xp - xc) * (xp - xc);
            }
        }
        self.n += 1;
    }

    /// Merge another accumulator.
    pub fn merge(&mut self, o: &Self) {
        for i in 0..self.sum.len() {
            self.sum[i] += o.sum[i];
            self.sum_sq[i] += o.sum_sq[i];
            self.sum_within[i] += o.sum_within[i];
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

    /// Per-coordinate exact split `Var(X) = E[Var(X | proposal)] + Var(X_hat)` of the raw
    /// next-state `X` against its RB replacement `X_hat`; `rao_blackwell_reduction()` is the
    /// achieved gain `1 - Var(X_hat) / Var(X)`. Draws pushed without a proposal (no
    /// conditioning) contribute only to `between`.
    pub fn variance_split(&self) -> Vec<VarianceSplit> {
        let n = self.n.max(1) as f64;
        self.var()
            .iter()
            .zip(&self.sum_within)
            .map(|(total, w)| {
                let within = w / n;
                VarianceSplit::new(within, total - within)
            })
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

    /// Recenter dual averaging at a metric-update barrier without the jarring `10x` jump
    /// of [`Self::new`] (mirrors `numenomics_algo::nuts::DualAveraging::soft_recenter`).
    pub fn recenter(eps0: f64, target: f64) -> Self {
        let log_e = eps0.ln();
        Self {
            mu: log_e,
            h_bar: 0.0,
            log_eps: log_e,
            log_eps_bar: log_e,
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

/// Hoffman & Gelman (2014, Algorithm 4) heuristic initial step size: doubles or halves
/// `init_eps` until a 1-step leapfrog acceptance probability crosses `0.5`.
pub fn find_reasonable_eps(
    pot: &dyn Potential,
    cur: &Point,
    metric: &Metric,
    init_eps: f64,
    rng: &mut Substream,
) -> f64 {
    let d = cur.x.len();
    let mut scratch = HmcScratch::new(d);
    scratch.fit(d);
    let mut eps = if init_eps.is_finite() && init_eps > 0.0 {
        init_eps
    } else {
        1.0 / (d.max(1) as f64).powf(0.25)
    };
    let p0 = metric.sample_momentum(rng, d);
    let h0 = -cur.lp + metric.kinetic_with_scratch(&p0, &mut scratch.lt);
    let eval_log_accept = |e: f64, sc: &mut HmcScratch| -> f64 {
        let mut p = p0.clone();
        let mut x = cur.x.clone();
        let mut grad = cur.grad.clone();
        for i in 0..d {
            p[i] += 0.5 * e * grad[i];
        }
        metric.velocity_into(&p, &mut sc.v, &mut sc.lt);
        for i in 0..d {
            x[i] += e * sc.v[i];
        }
        let (lp, _) = pot.eval(&x, &mut grad);
        if !lp.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return f64::NEG_INFINITY;
        }
        for i in 0..d {
            p[i] += 0.5 * e * grad[i];
        }
        let h1 = -lp + metric.kinetic_with_scratch(&p, &mut sc.lt);
        if h1.is_finite() {
            h0 - h1
        } else {
            f64::NEG_INFINITY
        }
    };
    let log_half = 0.5_f64.ln();
    let mut log_a = eval_log_accept(eps, &mut scratch);
    if log_a > log_half {
        for _ in 0..24 {
            let next_eps = 2.0 * eps;
            if next_eps > 10.0 {
                break;
            }
            let la = eval_log_accept(next_eps, &mut scratch);
            if la <= log_half {
                break;
            }
            eps = next_eps;
        }
    } else {
        for _ in 0..24 {
            let next_eps = 0.5 * eps;
            if next_eps < 1e-7 {
                break;
            }
            eps = next_eps;
            log_a = eval_log_accept(eps, &mut scratch);
            if log_a > log_half {
                break;
            }
        }
    }
    eps
}

/// Asymptotically optimal HMC acceptance rate (Beskos, Pillai, Roberts, Sanz-Serna & Stuart
/// 2013): `0.651` (theorem boundary, class `T`).
pub const HMC_OPTIMAL_ACCEPT: f64 = 0.651;

/// Quarter period of the unit harmonic oscillator `pi / 2`: the integration time that
/// first decorrelates a standardized Gaussian coordinate (class `T`); jittered trajectory
/// lengths are drawn uniformly on `(0, pi)` around it.
pub const QUARTER_PERIOD: f64 = core::f64::consts::FRAC_PI_2;

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(xp: Option<f64>, a: f64) -> HmcOutcome {
        let pt = |x: f64| Point {
            x: vec![x],
            lp: 0.0,
            aux: 0.0,
            grad: vec![0.0],
        };
        HmcOutcome {
            next: pt(0.0),
            accept_prob: a,
            accepted: false,
            proposal: xp.map(pt),
            p_end: vec![0.0],
            energy_error: 0.0,
            divergent: xp.is_none(),
            n_grads: 0,
        }
    }

    fn pop_var(xs: &[f64]) -> f64 {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64
    }

    #[test]
    fn rb_split_is_exact_pythagorean() {
        // (current, proposal, acceptance) transitions.
        let steps = [
            (0.3, Some(1.7), 0.4),
            (1.7, Some(-0.9), 0.85),
            (-0.9, None, 0.0),
            (-0.9, Some(2.4), 0.1),
            (2.4, Some(2.6), 1.0),
            (0.5, Some(-1.5), 0.5),
        ];
        let mut rb = RbMoments::new(1);
        let mut x_hat = Vec::new();
        for &(c, p, a) in &steps {
            rb.record(&[c], &outcome(p, a));
            let xp = p.unwrap_or(c);
            x_hat.push(a * xp + (1.0 - a) * c);
        }
        let s = rb.variance_split()[0];
        let total = rb.var()[0];
        let tol = 1e-12 * total.max(1.0);
        assert!((s.total() - total).abs() <= tol, "{s:?} vs {total}");
        // Between leg is the variance of the RB replacement itself, computed independently.
        assert!((s.between - pop_var(&x_hat)).abs() <= tol, "{s:?}");
        let r = s.rao_blackwell_reduction();
        assert!((0.0..=1.0).contains(&r));
        assert!((r - (1.0 - pop_var(&x_hat) / total)).abs() <= 1e-12);
        assert!(r > 0.0, "fractional acceptances must yield a strict gain");
    }

    #[test]
    fn rb_split_survives_merge() {
        let mut a = RbMoments::new(1);
        let mut b = RbMoments::new(1);
        let mut all = RbMoments::new(1);
        for (i, &(c, p, acc)) in [(0.0, 1.0, 0.3), (1.0, -2.0, 0.6), (-2.0, 0.5, 0.9)]
            .iter()
            .enumerate()
        {
            let out = outcome(Some(p), acc);
            if i % 2 == 0 { &mut a } else { &mut b }.record(&[c], &out);
            all.record(&[c], &out);
        }
        a.merge(&b);
        let (m, s) = (a.variance_split()[0], all.variance_split()[0]);
        assert!((m.within - s.within).abs() < 1e-12 && (m.between - s.between).abs() < 1e-12);
    }

    #[test]
    fn rb_split_degenerate_cases() {
        // Empty accumulator and constant chain: zero variance, zero gain, no NaN.
        let empty = RbMoments::new(2).variance_split();
        assert!(
            empty
                .iter()
                .all(|s| s.total() == 0.0 && s.rao_blackwell_reduction() == 0.0)
        );
        let mut rb = RbMoments::new(1);
        for _ in 0..4 {
            rb.record(&[1.5], &outcome(Some(1.5), 0.5));
        }
        let s = rb.variance_split()[0];
        assert_eq!((s.within, s.rao_blackwell_reduction()), (0.0, 0.0));
        assert!(s.between.abs() < 1e-15);
        // a in {0, 1}: no conditional noise, so RB gains nothing.
        let mut rb = RbMoments::new(1);
        rb.record(&[0.0], &outcome(Some(3.0), 1.0));
        rb.record(&[1.0], &outcome(Some(-1.0), 0.0));
        let s = rb.variance_split()[0];
        assert_eq!(s.within, 0.0);
        assert_eq!(s.rao_blackwell_reduction(), 0.0);
        assert!(s.between > 0.0);
    }

    #[test]
    fn pmr_preserves_pi_and_negates_on_reject() {
        use crate::target::FnTarget;
        use numenomics_core::rng::PhaseDomain;

        // Correlated 2D Gaussian: x0 ~ N(0, 1), x1 | x0 ~ N(0.8 * x0, 0.36)
        let target = FnTarget::new(
            2,
            |x| {
                let r = (x[1] - 0.8 * x[0]) / 0.6;
                -0.5 * x[0] * x[0] - 0.5 * r * r
            },
            |x, g| {
                let r = (x[1] - 0.8 * x[0]) / 0.6;
                g[0] = -x[0] + 0.8 * r / 0.6;
                g[1] = -r / 0.6;
                -0.5 * x[0] * x[0] - 0.5 * r * r
            },
        );
        let pot = TargetPotential(&target);
        let metric = Metric::identity(2);
        let mut rng = Substream::new(2026, PhaseDomain::Production, 0, 0);
        let mut scratch = HmcScratch::new(2);
        let mut pt = Point::new(&pot, vec![0.0, 0.0]).unwrap();
        let mut p_state = metric.sample_momentum(&mut rng, 2);

        // With huge step size eps = 10.0, leapfrog diverges / rejects and must negate momentum.
        let p_before = p_state.clone();
        let mut rej_rng = Substream::new(2027, PhaseDomain::Production, 0, 0);
        let out_rej = hmc_pmr_transition_with(
            &pot,
            &pt,
            &mut p_state,
            0.0,
            10.0,
            5,
            &metric,
            &mut rej_rng,
            &mut scratch,
        );
        assert!(!out_rej.accepted, "eps=10 must reject");
        // Verify with cos_phi = 1.0 (deterministic p' = p_before) that rejection yields -p_before.
        p_state.copy_from_slice(&p_before);
        let out_rej2 = hmc_pmr_transition_with(
            &pot,
            &pt,
            &mut p_state,
            1.0,
            10.0,
            5,
            &metric,
            &mut rej_rng,
            &mut scratch,
        );
        assert!(!out_rej2.accepted);
        for (a, b) in p_state.iter().zip(&p_before) {
            assert!((a + b).abs() < 1e-12, "expected -p_before, got {a} vs {b}");
        }

        // Exact pi-invariance with cos_phi = 0.7 over 4000 transitions.
        let mut sum_x0 = 0.0;
        let mut sum_x0_sq = 0.0;
        let mut sum_x1_sq = 0.0;
        let mut sum_x01 = 0.0;
        let n = 4000;
        for _ in 0..n {
            let out = hmc_pmr_transition_with(
                &pot,
                &pt,
                &mut p_state,
                0.7,
                0.25,
                2,
                &metric,
                &mut rng,
                &mut scratch,
            );
            pt = out.next;
            sum_x0 += pt.x[0];
            sum_x0_sq += pt.x[0] * pt.x[0];
            sum_x1_sq += pt.x[1] * pt.x[1];
            sum_x01 += pt.x[0] * pt.x[1];
        }
        let nf = f64::from(n);
        assert!((sum_x0 / nf).abs() < 0.12, "mean x0 = {}", sum_x0 / nf);
        assert!(
            (sum_x0_sq / nf - 1.0).abs() < 0.18,
            "E[x0^2] = {}",
            sum_x0_sq / nf
        );
        assert!(
            (sum_x1_sq / nf - 1.0).abs() < 0.18,
            "E[x1^2] = {}",
            sum_x1_sq / nf
        );
        assert!(
            (sum_x01 / nf - 0.8).abs() < 0.18,
            "E[x0 x1] = {}",
            sum_x01 / nf
        );
    }

    #[test]
    fn find_reasonable_eps_crosses_half_accept_both_directions() {
        use crate::sampling::{self, StreamTag};
        use numenomics_core::rng::PhaseDomain;
        struct StdGauss1d;
        impl Potential for StdGauss1d {
            fn dim(&self) -> usize {
                1
            }
            fn eval(&self, x: &[f64], grad: &mut [f64]) -> (f64, f64) {
                grad[0] = -x[0];
                (-0.5 * x[0] * x[0], 0.0)
            }
        }
        let pot = StdGauss1d;
        let pt = Point::new(&pot, vec![0.0]).unwrap();
        let metric = Metric::Diag(vec![1.0]);
        let mut rng_grow = sampling::stream(1, PhaseDomain::Pilot, 0, StreamTag::Fit, 0);
        let eps_grow = find_reasonable_eps(&pot, &pt, &metric, 0.1, &mut rng_grow);
        assert!(
            eps_grow > 0.1 && eps_grow <= 10.0,
            "expected growth from 0.1, got {eps_grow}"
        );
        let mut rng_shrink = sampling::stream(1, PhaseDomain::Pilot, 0, StreamTag::Fit, 0);
        let eps_shrink = find_reasonable_eps(&pot, &pt, &metric, 10.0, &mut rng_shrink);
        assert!(
            eps_shrink < 10.0 && eps_shrink > 0.1,
            "expected shrinkage from 10.0 to O(1), got {eps_shrink}"
        );
    }

    #[test]
    fn dense_cov_dof_handles_small_and_overflow_boundaries() {
        assert_eq!(dense_cov_dof(0), Some(0));
        assert_eq!(dense_cov_dof(1), Some(1));
        assert_eq!(dense_cov_dof(2), Some(3));
        assert_eq!(dense_cov_dof(100), Some(5050));
        assert_eq!(dense_cov_dof(usize::MAX), None);
        #[cfg(target_pointer_width = "64")]
        {
            let d_pow32 = 1usize << 32;
            // (2^31) * (2^32 + 1) = 2^63 + 2^31, fits in 64-bit usize without overflow.
            assert_eq!(
                dense_cov_dof(d_pow32),
                Some((1usize << 63) + (1usize << 31))
            );
            // 2^33 overflows 64-bit usize: (2^32) * (2^33 + 1) > 2^64 - 1.
            assert_eq!(dense_cov_dof(1usize << 33), None);
        }
    }
}

//! Rank 4 — non-reversible parallel tempering (NRPT) with the deterministic
//! even–odd (DEO) swap scheduler and the Syed et al. (2022) equi-rejection
//! schedule adaptation.
//!
//! Replicas at inverse temperatures `0 = beta_0 < beta_1 < ... < beta_L = 1`
//! target the geometric bridge `pi_beta ∝ pi_ref^(1-beta) * pi^beta`, i.e.
//! `log pi_beta(x) = (1 - beta) * log pi_ref(x) + beta * log pi(x)` up to a
//! `beta`-dependent constant. Writing `ell(x) = log pi(x) - log pi_ref(x)`
//! (the log density ratio to the proper reference, standard normal by
//! default), the exact Metropolis ratio for swapping the configurations at
//! adjacent levels is
//! `alpha_{k,k+1} = min(1, exp((beta_{k+1} - beta_k) * (ell(x_k) - ell(x_{k+1}))))`,
//! so every swap kernel is detailed-balanced for `pi_{beta_k} ⊗ pi_{beta_{k+1}}`.
//!
//! DEO alternates the *disjoint* even pairs `(0,1), (2,3), ...` with the odd
//! pairs `(1,2), (3,4), ...` instead of picking one reversible pair at random.
//! Each sweep is a product of disjoint detailed-balanced kernels, hence
//! strictly `⊗_k pi_{beta_k}`-invariant, but the *composition* is
//! non-reversible: a replica index executes a persistent (ballistic) walk
//! rather than a diffusive one, which is exactly the Syed–Bouchard-Côté–
//! Deligiannidis–Doucet (JRSS-B 2022) round-trip acceleration.
//!
//! Schedule adaptation has zero magic numbers. From pilot rejection rates
//! `r_k = 1 - alpha_bar_k` form the communication barrier
//! `Lambda = sum_k r_k` and the piecewise-linear cumulative-barrier function
//! of `beta`; the production ladder inverts that function at equispaced
//! barrier heights so `r_k ≈ Lambda / L` on every rung, with the rung count
//! `L = ceil(2 * Lambda)` taken directly from the measured barrier. The
//! optimal round-trip rate is then `tau = (2 + 2 * Lambda)^{-1}` — `O(1/Lambda)`
//! against the `O(L^{-2})` diffusive reversible rate. The engine tracks the
//! exact index-process round trips (`beta_0 -> beta_L -> beta_0`) of labelled
//! particles and reports `tau_hat` against that bound. Both rates are in the
//! same units: round trips **per DEO phase** (one phase = one even or odd
//! half-sweep; a full sweep is two phases), i.e. `tau_hat = trips /
//! (2 * sweeps)` against the per-phase Syed bound `1 / (2 + 2 * Lambda)`,
//! so a no-barrier (identical target/reference) run saturates the bound
//! from below: `tau_hat -> 1/2 = syed_bound` at `Lambda = 0`.

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};

use crate::sampling::{StreamTag, std_normal_vec, stream};
use crate::target::Target;

/// Errors raised by the NRPT engine.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum NrptError {
    /// Ladder is not strictly increasing from 0 to 1.
    #[error("nrpt ladder: {0}")]
    Ladder(&'static str),
    /// A point has the wrong dimension.
    #[error("nrpt dimension: expected {expected}, got {actual}")]
    Dimension {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Non-finite step size or sweep count inputs.
    #[error("nrpt config: {0}")]
    Config(&'static str),
}

/// Standard normal reference target `N(0, I)` on `R^d` (the `beta = 0` law).
#[derive(Clone, Copy, Debug)]
pub struct StandardNormalReference {
    dim: usize,
}

impl StandardNormalReference {
    /// Reference on `R^dim`.
    pub const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl Target for StandardNormalReference {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        if x.len() != self.dim {
            return f64::NEG_INFINITY;
        }
        -0.5 * x.iter().map(|v| v * v).sum::<f64>() - (self.dim as f64) * crate::num::HALF_LN_2PI
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if x.len() != self.dim || grad.len() != x.len() {
            return f64::NEG_INFINITY;
        }
        for (g, &xi) in grad.iter_mut().zip(x) {
            *g = -xi;
        }
        self.log_density(x)
    }
    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}

/// Tempered ladder `0 = beta_0 < beta_1 < ... < beta_L = 1`
/// (`betas.len() == L + 1`).
#[derive(Clone, Debug, PartialEq)]
pub struct NrptLadder {
    betas: Vec<f64>,
}

impl NrptLadder {
    /// Validate and wrap a ladder: strictly increasing, endpoints exactly
    /// `0` and `1`, at least two rungs.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn new(betas: Vec<f64>) -> Result<Self, NrptError> {
        if betas.len() < 2 {
            return Err(NrptError::Ladder("need at least two rungs"));
        }
        // Endpoints are exact by construction (bitwise, not approximate).
        if betas[0].to_bits() != 0.0f64.to_bits()
            || betas.last().unwrap().to_bits() != 1.0f64.to_bits()
        {
            return Err(NrptError::Ladder("endpoints must be exactly 0 and 1"));
        }
        if betas.iter().any(|b| !b.is_finite()) {
            return Err(NrptError::Ladder("non-finite rung"));
        }
        if betas.windows(2).any(|w| !(w[1] > w[0])) {
            return Err(NrptError::Ladder("rungs must be strictly increasing"));
        }
        Ok(Self { betas })
    }

    /// Uniform ladder with `intervals` gaps (`L = intervals`).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn uniform(intervals: usize) -> Result<Self, NrptError> {
        if intervals == 0 {
            return Err(NrptError::Ladder("need at least one interval"));
        }
        let betas = (0..=intervals)
            .map(|k| k as f64 / intervals as f64)
            .collect();
        Self::new(betas)
    }

    /// The rungs.
    pub fn betas(&self) -> &[f64] {
        &self.betas
    }
    /// Number of intervals `L`.
    pub fn intervals(&self) -> usize {
        self.betas.len() - 1
    }
    /// Number of replicas `L + 1`.
    pub fn n_replicas(&self) -> usize {
        self.betas.len()
    }
}

/// Communication barrier `Lambda = sum_k r_k` of observed rejection rates.
pub fn communication_barrier(rejection_rates: &[f64]) -> f64 {
    rejection_rates
        .iter()
        .map(|&r| {
            if r.is_finite() {
                r.clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .sum()
}

/// Syed et al. (2022) optimal round-trip rate `tau = (2 + 2 * Lambda)^{-1}`
/// under equi-rejection `r_k = Lambda / L`, in round trips per DEO phase
/// (one even or odd half-sweep; a sweep is two phases) — the same units as
/// [`NrptOutput::round_trip_rate`].
pub fn syed_round_trip_rate_bound(lambda: f64) -> f64 {
    if lambda.is_finite() && lambda > 0.0 {
        1.0 / (2.0 + 2.0 * lambda)
    } else {
        0.5
    }
}

/// Syed rung count `L = ceil(2 * Lambda)`, guarded by the summation-error
/// bound `(n_rates + 1) * eps * max(1, 2 Lambda)` so a barrier that is
/// mathematically an exact integer multiple of `1/2` does not gain a rung
/// from rounding alone.
pub fn syed_interval_count(lambda: f64, n_rates: usize) -> usize {
    let x = 2.0 * lambda.max(0.0);
    let guard = (n_rates + 1) as f64 * f64::EPSILON * x.max(1.0);
    ((x - guard).ceil() as usize).max(1)
}

/// Zero-magic-number schedule adaptation: given pilot rungs and their
/// observed adjacent rejection rates, build the equi-rejection production
/// ladder. `Lambda = sum r_k`; the new interval count is
/// `L = ceil(2 * Lambda)` (at least one interval in the degenerate
/// `Lambda = 0` case, where every schedule is optimal); new rungs are the
/// inverse images of equispaced cumulative-barrier heights
/// `j * Lambda / L`, `j = 0..=L`, under the piecewise-linear cumulative
/// barrier of the pilot ladder.
///
/// # Errors
///
/// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
pub fn adapt_ladder(pilot: &NrptLadder, rejection_rates: &[f64]) -> Result<NrptLadder, NrptError> {
    if rejection_rates.len() != pilot.intervals() {
        return Err(NrptError::Ladder(
            "rejection rates must match pilot intervals",
        ));
    }
    let rates: Vec<f64> = rejection_rates
        .iter()
        .map(|&r| {
            if r.is_finite() {
                r.clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let lambda = communication_barrier(&rates);
    let intervals = syed_interval_count(lambda, rates.len());
    let betas = equi_rejection_betas(&pilot.betas, &rates, intervals);
    NrptLadder::new(betas)
}

/// Equispaced-barrier inversion: cumulative barrier `B(beta)` is piecewise
/// linear through `(pilot_beta_k, sum_{i<k} r_i)`; return the `intervals + 1`
/// rungs mapping to heights `j * Lambda / intervals`.
pub fn equi_rejection_betas(pilot_betas: &[f64], rates: &[f64], intervals: usize) -> Vec<f64> {
    assert_eq!(rates.len() + 1, pilot_betas.len());
    assert!(intervals >= 1);
    let lambda: f64 = rates.iter().sum();
    let mut cumulative = vec![0.0; pilot_betas.len()];
    for k in 0..rates.len() {
        cumulative[k + 1] = cumulative[k] + rates[k];
    }
    let mut out = Vec::with_capacity(intervals + 1);
    for j in 0..=intervals {
        let height = lambda * j as f64 / intervals as f64;
        out.push(invert_cumulative_barrier(pilot_betas, &cumulative, height));
    }
    // Endpoints are exact by construction; enforce them against rounding.
    out[0] = 0.0;
    *out.last_mut().unwrap() = 1.0;
    out
}

fn invert_cumulative_barrier(betas: &[f64], cumulative: &[f64], height: f64) -> f64 {
    if height <= 0.0 {
        return betas[0];
    }
    let total = *cumulative.last().unwrap();
    if height >= total {
        return *betas.last().unwrap();
    }
    // First segment whose right cumulative endpoint reaches `height`.
    let mut k = 0;
    while cumulative[k + 1] < height {
        k += 1;
    }
    let seg = cumulative[k + 1] - cumulative[k];
    if seg <= 0.0 {
        return betas[k];
    }
    let frac = (height - cumulative[k]) / seg;
    betas[k] + frac * (betas[k + 1] - betas[k])
}

/// Exact adjacent swap acceptance
/// `alpha = min(1, exp((beta' - beta) * (ell(x) - ell(y))))` where `ell` is
/// the log density ratio `log pi - log pi_ref` and `(x, y)` sit at
/// `(beta, beta')` with `beta < beta'`.
pub fn swap_acceptance(beta_lo: f64, beta_hi: f64, ell_lo: f64, ell_hi: f64) -> f64 {
    let exponent = (beta_hi - beta_lo) * (ell_lo - ell_hi);
    if exponent >= 0.0 { 1.0 } else { exponent.exp() }
}

/// Caller-supplied local-kernel parameters (step size is a property of the
/// target scale, never tuned inside the engine).
#[derive(Clone, Copy, Debug)]
pub struct NrptConfig {
    /// Leapfrog step size for the local HMC move at every rung.
    pub step_size: f64,
    /// Leapfrog steps per local move.
    pub leapfrog_steps: usize,
}

impl NrptConfig {
    /// Validate the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
    pub fn validate(&self) -> Result<(), NrptError> {
        if !(self.step_size > 0.0) || !self.step_size.is_finite() {
            return Err(NrptError::Config("step_size must be positive and finite"));
        }
        if self.leapfrog_steps == 0 {
            return Err(NrptError::Config("leapfrog_steps must be >= 1"));
        }
        Ok(())
    }
}

/// Per-particle round-trip journey state machine. A completed round trip
/// is the journey `beta_0 -> beta_L -> beta_0` *started at the bottom*:
/// `Unarmed` (never seen `beta_0` since the last reset) `-> SeenBottom`
/// (armed at `beta_0`) `-> SeenTopAfterBottom` (visited `beta_L` while
/// armed) `->` on returning to `beta_0` one round trip is counted and the
/// particle resets to `SeenBottom`. A particle that starts (or is first
/// seen) mid-ladder and travels e.g. `2 -> 3 -> 0` is **not** a round trip:
/// it merely arms (`Unarmed -> SeenBottom`) on reaching `beta_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JourneyState {
    /// Has not visited `beta_0` in the current journey.
    Unarmed,
    /// Has visited `beta_0` and not yet `beta_L` since.
    SeenBottom,
    /// Started at `beta_0` and has since visited `beta_L`.
    SeenTopAfterBottom,
}

/// Replica state: one configuration per rung, its `ell` value, and the
/// particle label occupying each rung (labels travel with configurations
/// under swaps, which is what makes round trips trackable).
#[derive(Clone, Debug)]
pub struct NrptState {
    replicas: Vec<Vec<f64>>,
    ells: Vec<f64>,
    labels: Vec<usize>,
    journeys: Vec<JourneyState>,
    round_trips: u64,
}

impl NrptState {
    /// Configurations per rung.
    pub fn replicas(&self) -> &[Vec<f64>] {
        &self.replicas
    }
    /// `ell` value per rung.
    pub fn ells(&self) -> &[f64] {
        &self.ells
    }
    /// Particle label per rung.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }
    /// Completed `beta_0 -> beta_L -> beta_0` round trips.
    pub const fn round_trips(&self) -> u64 {
        self.round_trips
    }

    fn on_arrival(&mut self, rung: usize, n_rungs: usize) {
        let particle = self.labels[rung];
        if rung == n_rungs - 1 {
            // Only an armed (started-at-bottom) particle progresses.
            if self.journeys[particle] == JourneyState::SeenBottom {
                self.journeys[particle] = JourneyState::SeenTopAfterBottom;
            }
        } else if rung == 0 {
            match self.journeys[particle] {
                JourneyState::SeenTopAfterBottom => {
                    self.round_trips += 1;
                    self.journeys[particle] = JourneyState::SeenBottom;
                }
                // First arrival at the bottom arms the particle; it does
                // not complete a journey it never started.
                JourneyState::Unarmed => {
                    self.journeys[particle] = JourneyState::SeenBottom;
                }
                JourneyState::SeenBottom => {}
            }
        }
        // Intermediate rungs do not change the journey state.
    }
}

/// Production-run output.
#[derive(Clone, Debug)]
pub struct NrptOutput {
    /// Ladder used.
    pub ladder: NrptLadder,
    /// Samples from the `beta = 1` replica, one per sweep.
    pub cold_samples: Vec<Vec<f64>>,
    /// Adjacent swap attempt counts.
    pub swap_attempts: Vec<u64>,
    /// Adjacent swap acceptance counts.
    pub swap_accepts: Vec<u64>,
    /// Completed round trips.
    pub round_trips: u64,
    /// Sweeps elapsed.
    pub sweeps: u64,
}

impl NrptOutput {
    /// Observed adjacent rejection rates `r_k = 1 - accepts/attempts`
    /// (zero-attempt edges report `0`).
    pub fn rejection_rates(&self) -> Vec<f64> {
        self.swap_accepts
            .iter()
            .zip(&self.swap_attempts)
            .map(|(&a, &t)| {
                if t == 0 {
                    0.0
                } else {
                    1.0 - a as f64 / t as f64
                }
            })
            .collect()
    }
    /// Measured communication barrier `Lambda = sum r_k`.
    pub fn lambda(&self) -> f64 {
        communication_barrier(&self.rejection_rates())
    }
    /// Round-trip rate estimate, **per DEO phase**:
    /// `tau_hat = trips / (2 * sweeps)`, since one sweep comprises exactly
    /// two DEO phases (even, then odd).
    pub fn round_trip_rate(&self) -> f64 {
        if self.sweeps == 0 {
            0.0
        } else {
            self.round_trips as f64 / (2.0 * self.sweeps as f64)
        }
    }
    /// Syed bound `1 / (2 + 2 Lambda)` at the measured barrier, in the
    /// same units as [`Self::round_trip_rate`]: round trips per DEO phase.
    /// At `Lambda = 0` the bound is `1/2` per phase, saturated from below
    /// by the no-barrier ballistic index process (identical
    /// target/reference): each of the `L + 1` particles completes a round
    /// trip every `2L + 2` phases (two endpoint-idle phases per trip), so
    /// `trips / phases -> (L + 1) / (2L + 2) = 1/2` for every `L`.
    pub fn syed_bound(&self) -> f64 {
        syed_round_trip_rate_bound(self.lambda())
    }
}

/// `ell(x) = log pi(x) - log pi_ref(x)`.
pub fn log_ratio(target: &dyn Target, reference: &dyn Target, x: &[f64]) -> f64 {
    target.log_density(x) - reference.log_density(x)
}

/// Whether `beta` is exactly the `0` endpoint (bitwise, either sign of
/// zero), matching the ladder's bitwise endpoint validation.
fn beta_is_zero(beta: f64) -> bool {
    beta.to_bits() & !(1u64 << 63) == 0
}

/// Whether `beta` is exactly the `1` endpoint (bitwise).
fn beta_is_one(beta: f64) -> bool {
    beta.to_bits() == 1.0f64.to_bits()
}

/// Tempered log density `(1-beta) log pi_ref + beta log pi` (unnormalized).
///
/// Endpoint short-circuits are load-bearing: at `beta == 0.0` only the
/// reference is evaluated and at `beta == 1.0` only the target. The naive
/// blend computes `0.0 * (-inf) = NaN` whenever the vanishing-weight law is
/// `-inf` at `x` (outside its support), which would freeze every move at
/// that rung; the short-circuit never calls the ignored law at all.
pub fn tempered_log_density(
    target: &dyn Target,
    reference: &dyn Target,
    x: &[f64],
    beta: f64,
) -> f64 {
    if beta_is_zero(beta) {
        reference.log_density(x)
    } else if beta_is_one(beta) {
        target.log_density(x)
    } else {
        (1.0 - beta) * reference.log_density(x) + beta * target.log_density(x)
    }
}

/// Tempered log-density gradient `(1-beta) grad log pi_ref + beta grad log pi`,
/// filling `grad` and returning the tempered log density. Same endpoint
/// short-circuits as [`tempered_log_density`]: `beta == 0.0` evaluates only
/// the reference gradient, `beta == 1.0` only the target gradient, so a
/// `-inf` (off-support) gradient from the vanishing-weight law can neither
/// poison the blend with `0 * inf/NaN` nor freeze the move.
pub fn tempered_log_density_grad(
    target: &dyn Target,
    reference: &dyn Target,
    x: &[f64],
    beta: f64,
    grad: &mut [f64],
) -> f64 {
    if beta_is_zero(beta) {
        reference.log_density_grad(x, grad)
    } else if beta_is_one(beta) {
        target.log_density_grad(x, grad)
    } else {
        let d = x.len();
        let mut gt = vec![0.0; d];
        let mut gr = vec![0.0; d];
        let lt = target.log_density_grad(x, &mut gt);
        let lr = reference.log_density_grad(x, &mut gr);
        if !lt.is_finite() || !lr.is_finite() {
            return f64::NEG_INFINITY;
        }
        for i in 0..d {
            grad[i] = beta * gt[i] + (1.0 - beta) * gr[i];
        }
        beta * lt + (1.0 - beta) * lr
    }
}

/// One local Metropolis-adjusted leapfrog (HMC) move against the tempered
/// law at `beta`, with fresh standard-normal momentum. Detailed-balanced
/// for `pi_beta` at every rung, including the endpoints.
pub fn local_hmc_step(
    target: &dyn Target,
    reference: &dyn Target,
    x: &[f64],
    beta: f64,
    config: &NrptConfig,
    rng: &mut Substream,
) -> Vec<f64> {
    let d = x.len();
    // Endpoint short-circuits inside `tempered_log_density_grad` ensure a
    // `beta == 0` move never evaluates the target (and vice versa), so an
    // off-support `-inf` in the vanishing-weight law cannot freeze moves.
    let grad = |q: &[f64], out: &mut [f64]| -> f64 {
        tempered_log_density_grad(target, reference, q, beta, out)
    };
    let mut g = vec![0.0; d];
    let lp0 = grad(x, &mut g);
    if !lp0.is_finite() {
        return x.to_vec();
    }
    let p0 = std_normal_vec(rng, d);
    let mut q = x.to_vec();
    let mut p = p0.clone();
    let eps = config.step_size;
    for step in 0..config.leapfrog_steps {
        let _ = step;
        for i in 0..d {
            p[i] += 0.5 * eps * g[i];
        }
        for i in 0..d {
            q[i] += eps * p[i];
        }
        let lp = grad(&q, &mut g);
        if !lp.is_finite() {
            return x.to_vec();
        }
        for i in 0..d {
            p[i] += 0.5 * eps * g[i];
        }
    }
    // Hamiltonian evaluation uses the same endpoint short-circuits.
    let lp1 = tempered_log_density(target, reference, &q, beta);
    let h0 = -lp0 + 0.5 * p0.iter().map(|v| v * v).sum::<f64>();
    let h1 = -lp1 + 0.5 * p.iter().map(|v| v * v).sum::<f64>();
    let log_alpha = h0 - h1;
    if log_alpha >= 0.0 || rng.uniform_f64_half_open() < log_alpha.exp() {
        q
    } else {
        x.to_vec()
    }
}

/// One DEO half-sweep over disjoint adjacent pairs of the given parity
/// (`even = true`: `(0,1), (2,3), ...`; `even = false`: `(1,2), (3,4), ...`),
/// mutating `state` in place and updating attempt/accept counters. Each
/// proposed swap is detailed-balanced for its pair of tempered laws, and
/// the pairs are disjoint, so the half-sweep preserves `⊗_k pi_{beta_k}`.
#[allow(clippy::too_many_arguments)]
pub fn deo_half_sweep(
    state: &mut NrptState,
    ladder: &NrptLadder,
    target: &dyn Target,
    reference: &dyn Target,
    even: bool,
    rng: &mut Substream,
    attempts: &mut [u64],
    accepts: &mut [u64],
) {
    let betas = ladder.betas();
    let n = betas.len();
    let start = usize::from(!even);
    let mut k = start;
    while k + 1 < n {
        attempts[k] += 1;
        let alpha = swap_acceptance(betas[k], betas[k + 1], state.ells[k], state.ells[k + 1]);
        if rng.uniform_f64_half_open() < alpha {
            accepts[k] += 1;
            state.replicas.swap(k, k + 1);
            state.ells.swap(k, k + 1);
            state.labels.swap(k, k + 1);
            state.on_arrival(k, n);
            state.on_arrival(k + 1, n);
        }
        k += 2;
    }
    let _ = (target, reference);
}

/// Full NRPT production run: `sweeps` rounds of one local HMC move per
/// replica followed by the even then odd DEO half-sweeps (the composition
/// is `⊗_k pi_{beta_k}`-invariant and non-reversible). The `beta = 1`
/// replica is recorded after every sweep. All randomness is keyed by
/// `(seed, lane = sweep, tag)` Philox substreams, so the run is independent
/// of any parallel scheduling.
///
/// # Errors
///
/// Returns an error on invalid dimensions, layout, or non-finite inputs (see the error type).
pub fn run_nrpt(
    target: &dyn Target,
    reference: &dyn Target,
    ladder: &NrptLadder,
    initial: &[Vec<f64>],
    config: &NrptConfig,
    seed: u64,
    sweeps: usize,
) -> Result<NrptOutput, NrptError> {
    config.validate()?;
    let n = ladder.n_replicas();
    if initial.len() != n {
        return Err(NrptError::Dimension {
            expected: n,
            actual: initial.len(),
        });
    }
    if initial.iter().any(|x| x.len() != target.dim()) {
        return Err(NrptError::Dimension {
            expected: target.dim(),
            actual: initial.iter().map(Vec::len).min().unwrap_or(0),
        });
    }
    if target.dim() != reference.dim() {
        return Err(NrptError::Dimension {
            expected: target.dim(),
            actual: reference.dim(),
        });
    }
    let mut state = NrptState {
        ells: initial
            .iter()
            .map(|x| log_ratio(target, reference, x))
            .collect(),
        replicas: initial.to_vec(),
        labels: (0..n).collect(),
        // Particle `k` starts at rung `k`: only the rung-0 particle starts
        // armed (`SeenBottom`); every other particle is `Unarmed` and must
        // visit `beta_0` before any of its travel can count.
        journeys: (0..n)
            .map(|k| {
                if k == 0 {
                    JourneyState::SeenBottom
                } else {
                    JourneyState::Unarmed
                }
            })
            .collect(),
        round_trips: 0,
    };
    let mut attempts = vec![0u64; ladder.intervals()];
    let mut accepts = vec![0u64; ladder.intervals()];
    let mut cold_samples = Vec::with_capacity(sweeps);
    for sweep in 0..sweeps {
        // Local moves: one HMC step per replica at its own temperature.
        for k in 0..n {
            let mut rng = stream(
                seed,
                PhaseDomain::Production,
                sweep as u64,
                StreamTag::Kernel,
                k as u64,
            );
            let moved = local_hmc_step(
                target,
                reference,
                &state.replicas[k].clone(),
                ladder.betas()[k],
                config,
                &mut rng,
            );
            if moved != state.replicas[k] {
                state.replicas[k] = moved;
                state.ells[k] = log_ratio(target, reference, &state.replicas[k]);
            }
        }
        // DEO swap sweeps (even, then odd).
        for even in [true, false] {
            let mut rng = stream(
                seed,
                PhaseDomain::Production,
                sweep as u64,
                if even {
                    StreamTag::Kernel
                } else {
                    StreamTag::Coupled
                },
                1_000_000 + u64::from(!even),
            );
            deo_half_sweep(
                &mut state,
                ladder,
                target,
                reference,
                even,
                &mut rng,
                &mut attempts,
                &mut accepts,
            );
        }
        cold_samples.push(state.replicas[n - 1].clone());
    }
    Ok(NrptOutput {
        ladder: ladder.clone(),
        cold_samples,
        swap_attempts: attempts,
        swap_accepts: accepts,
        round_trips: state.round_trips,
        sweeps: sweeps as u64,
    })
}

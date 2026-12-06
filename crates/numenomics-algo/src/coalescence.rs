//! Paper 10: Coalescence Unbiased HMC via `L`-lag coupled chains and streaming Glynn–Rhee
//! telescoping estimators.
//!
//! Uses the **exact same** HMC + two-scale reflection-maximal MALA mixture kernel for BOTH
//! the lead-in phase (`X_0 -> X_L`) and the coupled phase (`(X_t, Y_{t-L})`), achieves exact
//! equality coalescence (`x == y`), and preserves explicit censoring status if `max_steps` is
//! reached (never silently discarding unfinished pairs).
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PreparedParallelRun, PreparedRun};
use numenomics_core::result::{
    CompletionStatus, InferenceResult, ResumablePairState, ResultPayload, SignedReplicateArchive,
    UnbiasedDiagnostics,
};
use numenomics_core::rng::{PhaseDomain, Substream};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{dot, make_provenance};

/// Configuration for Paper 10 Coalescence Unbiased HMC.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoalescenceConfig {
    /// Human-readable identifier of the observable `h(theta)`.
    pub observable_id: String,
    /// Coupling lag `L >= 1` (default `5`).
    pub lag: usize,
    /// Averaging window start `k >= 0` (default `5`).
    pub window_start: usize,
    /// Averaging window end `m >= k` (default `25`).
    pub window_end: usize,
    /// Hard upper cap on coupled steps before reporting explicit censoring (default `500`).
    pub max_steps: usize,
    /// Mixture probability of selecting the HMC kernel vs two-scale MALA (default `0.5`).
    pub hmc_prob: f64,
    /// HMC leapfrog step size (default `0.25`).
    pub hmc_step_size: f64,
    /// Number of HMC leapfrog steps per transition (default `4`).
    pub hmc_n_leapfrog: usize,
    /// Fine MALA step size for close-range reflection-maximal coupling (default `0.2`).
    pub mala_step_fine: f64,
    /// Coarse MALA step size for mid-range contraction/coupling (default `0.6`).
    pub mala_step_coarse: f64,
    /// Initial distribution `N(0, init_scale^2 I)` standard deviation (default `1.0`).
    pub init_scale: f64,
}

impl Default for CoalescenceConfig {
    fn default() -> Self {
        Self {
            observable_id: "h(theta)".to_owned(),
            lag: 5,
            window_start: 5,
            window_end: 25,
            max_steps: 500,
            hmc_prob: 0.5,
            hmc_step_size: 0.25,
            hmc_n_leapfrog: 4,
            mala_step_fine: 0.2,
            mala_step_coarse: 0.6,
            init_scale: 1.0,
        }
    }
}

/// Outcome of a single `L`-lag coupled replicate.
#[derive(Clone, Debug, PartialEq)]
pub struct CoalescenceReplicateOutcome {
    /// Unbiased signed Glynn–Rhee replicate value (`Some` iff the pair met before `max_steps`).
    pub estimate: Option<f64>,
    /// Exact meeting time `tau`, or `None` if censored at `max_steps`.
    pub meeting_time: Option<u64>,
    /// Resumable pair state (`Some` iff the pair was censored at `max_steps`).
    pub resumable: Option<ResumablePairState>,
}

/// Resumable trace output of a single coupled replicate (used to verify streaming == stored-path).
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledReplicateTrace {
    /// Streaming Glynn–Rhee signed replicate value (partial if `meeting_time.is_none()`).
    pub streaming_estimate: f64,
    /// Exact meeting time `tau` (step index `s >= lag` where `X_s == Y_{s - lag}`), or `None` if censored.
    pub meeting_time: Option<u64>,
    /// Resumable pair state populated when `meeting_time.is_none()`.
    pub resumable: Option<ResumablePairState>,
    /// Stored trajectory `X_0, X_1, ..., X_T`.
    pub x_path: Vec<Vec<f64>>,
    /// Stored trajectory `Y_0, Y_1, ..., Y_{T - lag}`.
    pub y_path: Vec<Vec<f64>>,
}

/// Chain state caching `(theta, log_density, grad)`.
#[derive(Clone, Debug)]
struct ChainState {
    theta: Vec<f64>,
    lp: f64,
    grad: Vec<f64>,
}

/// Evaluate state `(theta, lp, grad)`.
fn eval_state<E: GradEvaluator>(
    eval: &mut E,
    theta: Vec<f64>,
) -> Result<Option<ChainState>, OracleError> {
    let mut grad = vec![0.0; theta.len()];
    match eval.log_density_grad(&theta, &mut grad) {
        Ok(EvalOutcome::Finite(lp)) if lp.is_finite() && grad.iter().all(|g| g.is_finite()) => {
            Ok(Some(ChainState { theta, lp, grad }))
        }
        Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => Ok(None),
        Err(fatal) => Err(fatal),
    }
}

/// Single-chain HMC proposal + MH accept/reject using given momentum `p` and uniform `u_mh`.
fn hmc_step_with_noise<E: GradEvaluator>(
    eval: &mut E,
    state: &mut ChainState,
    p_init: &[f64],
    u_mh: f64,
    eps: f64,
    n_leapfrog: usize,
) -> Result<(), OracleError> {
    let dim = state.theta.len();
    let mut q = state.theta.clone();
    let mut p = p_init.to_vec();
    let mut g = state.grad.clone();
    let h0 = -state.lp + 0.5 * dot(&p, &p);

    // Leapfrog integration.
    for i in 0..dim {
        p[i] += 0.5 * eps * g[i];
    }
    let mut lp_prop = state.lp;
    for step in 0..n_leapfrog {
        for i in 0..dim {
            q[i] += eps * p[i];
            if !q[i].is_finite() {
                return Ok(());
            }
        }
        match eval.log_density_grad(&q, &mut g) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() && g.iter().all(|x| x.is_finite()) => {
                lp_prop = lp;
            }
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                return Ok(());
            }
            Err(fatal) => return Err(fatal),
        }
        let mult = if step + 1 == n_leapfrog { 0.5 } else { 1.0 };
        for i in 0..dim {
            p[i] += mult * eps * g[i];
        }
    }

    let h1 = -lp_prop + 0.5 * dot(&p, &p);
    let log_alpha = (h0 - h1).min(0.0);
    if log_alpha.is_finite() && u_mh.ln() < log_alpha {
        state.theta = q;
        state.lp = lp_prop;
        state.grad = g;
    }
    Ok(())
}

/// Evaluate exact MALA MH log-acceptance ratio for `state -> prop` with step size `h`.
fn mala_log_accept(state: &ChainState, prop: &ChainState, h: f64) -> f64 {
    let half_h2 = 0.5 * h * h;
    let inv_2h2 = 1.0 / (2.0 * h * h);
    let mut fwd_sq = 0.0;
    let mut rev_sq = 0.0;
    for i in 0..state.theta.len() {
        let mu_x = state.theta[i] + half_h2 * state.grad[i];
        let mu_y = prop.theta[i] + half_h2 * prop.grad[i];
        let df = prop.theta[i] - mu_x;
        let dr = state.theta[i] - mu_y;
        fwd_sq += df * df;
        rev_sq += dr * dr;
    }
    let log_q_fwd = -fwd_sq * inv_2h2;
    let log_q_rev = -rev_sq * inv_2h2;
    (prop.lp + log_q_rev) - (state.lp + log_q_fwd)
}

/// Single-chain MALA transition with step size `h`, noise `z`, and uniform `u_mh`.
fn mala_step_single<E: GradEvaluator>(
    eval: &mut E,
    state: &mut ChainState,
    z: &[f64],
    u_mh: f64,
    h: f64,
) -> Result<(), OracleError> {
    let dim = state.theta.len();
    let half_h2 = 0.5 * h * h;
    let mut q_prop = Vec::with_capacity(dim);
    for (i, &zi) in z.iter().enumerate().take(dim) {
        q_prop.push(state.theta[i] + half_h2 * state.grad[i] + h * zi);
    }
    let Some(prop) = eval_state(eval, q_prop)? else {
        return Ok(());
    };
    let log_alpha = mala_log_accept(state, &prop, h).min(0.0);
    if log_alpha.is_finite() && u_mh.ln() < log_alpha {
        *state = prop;
    }
    Ok(())
}

/// Exact-equality check between two parameter vectors (bitwise/exact `x == y`).
#[inline]
#[allow(clippy::float_cmp)]
fn states_equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| x == y)
}

/// Marginal transition kernel `K` (used for the lead-in phase `X_0 -> X_L` AND for already-coalesced pairs).
///
/// Exact same mixture of HMC (`hmc_prob`) and two-scale MALA (`1 - hmc_prob`).
fn marginal_mixture_step<E: GradEvaluator>(
    eval: &mut E,
    state: &mut ChainState,
    config: &CoalescenceConfig,
    rng: &mut Substream,
) -> Result<(), OracleError> {
    let dim = state.theta.len();
    let u_mix = rng.uniform_f64();
    if u_mix < config.hmc_prob {
        let mut p = vec![0.0; dim];
        rng.fill_normal_f64(&mut p);
        let u_mh = rng.uniform_f64();
        hmc_step_with_noise(eval, state, &p, u_mh, config.hmc_step_size, config.hmc_n_leapfrog)
    } else {
        let u_scale = rng.uniform_f64();
        let h = if u_scale < 0.5 {
            config.mala_step_fine
        } else {
            config.mala_step_coarse
        };
        let mut z = vec![0.0; dim];
        rng.fill_normal_f64(&mut z);
        let u_mh = rng.uniform_f64();
        mala_step_single(eval, state, &z, u_mh, h)
    }
}

/// Coupled transition kernel `(X, Y) -> (X', Y')` whose marginals are **identically**
/// [`marginal_mixture_step`]:
/// - HMC branch (`hmc_prob`): synchronous momentum + shared MH uniform.
/// - Two-scale MALA branch (`1 - hmc_prob`): reflection-maximal coupling + shared MH uniform,
///   achieving exact bitwise equality `X' == Y'` with positive probability!
#[allow(clippy::many_single_char_names)]
fn coupled_mixture_step<E: GradEvaluator>(
    eval: &mut E,
    x: &mut ChainState,
    y: &mut ChainState,
    config: &CoalescenceConfig,
    rng: &mut Substream,
) -> Result<(), OracleError> {
    // Once coalesced, advance identically so exact equality persists forever.
    if states_equal(&x.theta, &y.theta) {
        marginal_mixture_step(eval, x, config, rng)?;
        *y = x.clone();
        return Ok(());
    }

    let dim = x.theta.len();
    let u_mix = rng.uniform_f64();
    if u_mix < config.hmc_prob {
        let mut p = vec![0.0; dim];
        rng.fill_normal_f64(&mut p);
        let u_mh = rng.uniform_f64();
        hmc_step_with_noise(eval, x, &p, u_mh, config.hmc_step_size, config.hmc_n_leapfrog)?;
        hmc_step_with_noise(eval, y, &p, u_mh, config.hmc_step_size, config.hmc_n_leapfrog)?;
        return Ok(());
    }

    // Two-scale reflection-maximal coupled MALA.
    let u_scale = rng.uniform_f64();
    let h = if u_scale < 0.5 {
        config.mala_step_fine
    } else {
        config.mala_step_coarse
    };
    let half_h2 = 0.5 * h * h;

    let mut mu_x = Vec::with_capacity(dim);
    let mut mu_y = Vec::with_capacity(dim);
    let mut e = Vec::with_capacity(dim);
    for i in 0..dim {
        let mx = x.theta[i] + half_h2 * x.grad[i];
        let my = y.theta[i] + half_h2 * y.grad[i];
        mu_x.push(mx);
        mu_y.push(my);
        e.push((mx - my) / h);
    }

    let mut z = vec![0.0; dim];
    rng.fill_normal_f64(&mut z);
    let mut x_prop_vec = Vec::with_capacity(dim);
    for i in 0..dim {
        x_prop_vec.push(mu_x[i] + h * z[i]);
    }

    // Maximal coupling acceptance probability:
    // log r = -0.5 * (||z + e||^2 - ||z||^2) = -0.5 * (2 z.e + ||e||^2).
    let z_dot_e = dot(&z, &e);
    let e_sq = dot(&e, &e);
    let log_r = -0.5 * (2.0 * z_dot_e + e_sq);
    let u_coup = rng.uniform_f64();
    let maximal_coupled = u_coup.ln() <= log_r;

    let y_prop_vec = if maximal_coupled {
        x_prop_vec.clone()
    } else {
        let e_norm = e_sq.sqrt();
        let mut z_ref = z;
        if e_norm > 1e-15 {
            let proj = 2.0 * z_dot_e / e_sq;
            for i in 0..dim {
                z_ref[i] -= proj * e[i];
            }
        }
        (0..dim).map(|i| mu_y[i] + h * z_ref[i]).collect()
    };

    let u_mh = rng.uniform_f64();
    let x_prop_opt = eval_state(eval, x_prop_vec)?;
    let y_prop_opt = if maximal_coupled {
        x_prop_opt.clone()
    } else {
        eval_state(eval, y_prop_vec)?
    };

    let mut x_accepted = false;
    let mut y_accepted = false;

    if let Some(ref xp) = x_prop_opt {
        let log_ax = mala_log_accept(x, xp, h).min(0.0);
        if log_ax.is_finite() && u_mh.ln() < log_ax {
            *x = xp.clone();
            x_accepted = true;
        }
    }
    if let Some(ref yp) = y_prop_opt {
        let log_ay = mala_log_accept(y, yp, h).min(0.0);
        if log_ay.is_finite() && u_mh.ln() < log_ay {
            *y = yp.clone();
            y_accepted = true;
        }
    }

    // Guarantee exact bitwise equality whenever maximal proposal was accepted by both chains.
    if maximal_coupled && x_accepted && y_accepted {
        *y = x.clone();
    }
    Ok(())
}

/// Exact Glynn–Rhee streaming weight for coupled pair `(X_s, Y_{s - lag})` at step `s >= k + lag`
/// over averaging window `[k, m]` with lag `lag >= 1`.
#[inline]
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn glynn_rhee_pair_weight(s: usize, k: usize, m: usize, lag: usize) -> f64 {
    if s < k + lag {
        return 0.0;
    }
    let j_max = (s - k) / lag;
    let j_min = if s > m {
        (s - m).div_ceil(lag).max(1)
    } else {
        1
    };
    if j_max < j_min {
        return 0.0;
    }
    let count = j_max - j_min + 1;
    (count as f64) / ((m - k + 1) as f64)
}

/// Evaluate the exact `L`-lag Glynn–Rhee estimator directly from stored trajectories `(X, Y)`.
///
/// Used to verify mathematical equivalence with the `O(1)`-memory streaming accumulator!
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn glynn_rhee_from_stored_path<F>(
    x_path: &[Vec<f64>],
    y_path: &[Vec<f64>],
    tau: usize,
    lag: usize,
    k: usize,
    m: usize,
    h: F,
) -> f64
where
    F: Fn(&[f64]) -> f64,
{
    let window_len = (m - k + 1) as f64;
    let mut total = 0.0;
    for t in k..=m {
        let mut term = h(&x_path[t]);
        let mut s = t + lag;
        while s < tau {
            term += h(&x_path[s]) - h(&y_path[s - lag]);
            s += lag;
        }
        total += term;
    }
    total / window_len
}

/// Draw an initial state from `N(0, init_scale^2 I)` that lies inside target support.
fn draw_initial_state<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    init_scale: f64,
    rng: &mut Substream,
) -> Result<ChainState, OracleError> {
    for _ in 0..32 {
        let mut theta = vec![0.0; dim];
        for x in &mut theta {
            *x = init_scale * rng.normal_f64();
        }
        if let Some(st) = eval_state(eval, theta)? {
            return Ok(st);
        }
    }
    Err(OracleError::DomainError {
        message: "failed to draw finite initial state for Coalescence HMC".to_owned(),
    })
}

/// Run one `L`-lag coupled replicate, optionally recording full paths for stored-path equivalence testing.
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
fn run_single_replicate<E, F>(
    eval: &mut E,
    dim: usize,
    replicate_id: u32,
    seed: u64,
    config: &CoalescenceConfig,
    observable: &F,
    record_paths: bool,
) -> Result<CoupledReplicateTrace, OracleError>
where
    E: GradEvaluator,
    F: Fn(&[f64]) -> f64,
{
    let lag = config.lag;
    let k = config.window_start;
    let m = config.window_end;
    let window_len = (m - k + 1) as f64;

    let mut init_rng_x = Substream::new(seed, PhaseDomain::CoupledPair, replicate_id, 0);
    let mut init_rng_y = Substream::new(seed, PhaseDomain::CoupledPair, replicate_id, 1);
    let mut x = draw_initial_state(eval, dim, config.init_scale, &mut init_rng_x)?;
    let mut y = draw_initial_state(eval, dim, config.init_scale, &mut init_rng_y)?;

    let mut x_path = if record_paths {
        vec![x.theta.clone()]
    } else {
        Vec::new()
    };
    let mut y_path = if record_paths {
        vec![y.theta.clone()]
    } else {
        Vec::new()
    };

    let mut estimate = 0.0;
    if k == 0 {
        estimate += observable(&x.theta) / window_len;
    }

    // Lead-in phase: advance X_0 -> X_L using the EXACT SAME marginal mixture kernel.
    for t in 1..=lag {
        let mut rng =
            Substream::new(seed, PhaseDomain::CoupledPair, replicate_id, (t + 2) as u64);
        marginal_mixture_step(eval, &mut x, config, &mut rng)?;
        if record_paths {
            x_path.push(x.theta.clone());
        }
        if t >= k && t <= m {
            estimate += observable(&x.theta) / window_len;
        }
    }

    // Check immediate meeting at t = lag (X_L == Y_0).
    let mut meeting_time: Option<u64> = if states_equal(&x.theta, &y.theta) {
        Some(lag as u64)
    } else {
        None
    };

    if meeting_time.is_none() {
        let w = glynn_rhee_pair_weight(lag, k, m, lag);
        if w > 0.0 {
            estimate += w * (observable(&x.theta) - observable(&y.theta));
        }
    }

    // Coupled phase: advance (X_s, Y_{s-L}) until BOTH s >= m AND met, or until s == max_steps.
    let step_limit = config.max_steps.max(m.max(lag));
    let mut s = lag;
    while s < step_limit && (meeting_time.is_none() || s < m) {
        s += 1;
        let mut rng =
            Substream::new(seed, PhaseDomain::CoupledPair, replicate_id, (s + 2) as u64);
        coupled_mixture_step(eval, &mut x, &mut y, config, &mut rng)?;

        if record_paths {
            x_path.push(x.theta.clone());
            y_path.push(y.theta.clone());
        }

        if s >= k && s <= m {
            estimate += observable(&x.theta) / window_len;
        }

        if meeting_time.is_none() {
            if states_equal(&x.theta, &y.theta) {
                meeting_time = Some(s as u64);
            } else {
                let w = glynn_rhee_pair_weight(s, k, m, lag);
                if w > 0.0 {
                    estimate += w * (observable(&x.theta) - observable(&y.theta));
                }
            }
        }
    }

    let resumable = if meeting_time.is_none() {
        Some(ResumablePairState {
            replicate_id,
            x: x.theta,
            y: y.theta,
            step: s,
            partial_estimate: estimate,
            next_substream_step: (s + 3) as u64,
        })
    } else {
        None
    };

    Ok(CoupledReplicateTrace {
        streaming_estimate: estimate,
        meeting_time,
        resumable,
        x_path,
        y_path,
    })
}

/// Run a single traced replicate to verify streaming vs stored-path equivalence in tests.
///
/// # Errors
/// Returns [`OracleError`] on invalid config or fatal evaluator error.
pub fn run_coalescence_traced_replicate<'o, O, F>(
    run: &PreparedRun<'o, O, InferencePlan>,
    config: &CoalescenceConfig,
    replicate_id: u32,
    observable: F,
) -> Result<CoupledReplicateTrace, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
    F: Fn(&[f64]) -> f64,
{
    if config.lag == 0 || config.window_end < config.window_start {
        return Err(OracleError::DomainError {
            message: "Coalescence requires lag >= 1 and window_end >= window_start".to_owned(),
        });
    }
    let dim = run.oracle().descriptor().dim;
    let mut eval = run.oracle().acquire_evaluator()?;
    run_single_replicate(
        &mut eval,
        dim,
        replicate_id,
        run.method().seed,
        config,
        &observable,
        true,
    )
}

/// Execute a single `L`-lag coupled replicate using an arbitrary [`GradEvaluator`].
///
/// Exposed so Layer 3 (`numenomics-engine`) can fan out independent replicates across
/// `rayon` worker evaluators and assemble deterministically via [`assemble_coalescence_result`].
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration or fatal evaluator failure.
pub fn run_coalescence_replicate<E, F>(
    eval: &mut E,
    dim: usize,
    replicate_id: u32,
    seed: u64,
    config: &CoalescenceConfig,
    observable: &F,
) -> Result<CoalescenceReplicateOutcome, OracleError>
where
    E: GradEvaluator,
    F: Fn(&[f64]) -> f64,
{
    if config.lag == 0 || config.window_end < config.window_start {
        return Err(OracleError::DomainError {
            message: "Coalescence requires lag >= 1 and window_end >= window_start".to_owned(),
        });
    }
    let trace = run_single_replicate(eval, dim, replicate_id, seed, config, observable, false)?;
    let estimate = if trace.meeting_time.is_some() {
        Some(trace.streaming_estimate)
    } else {
        None
    };
    Ok(CoalescenceReplicateOutcome {
        estimate,
        meeting_time: trace.meeting_time,
        resumable: trace.resumable,
    })
}

/// Assemble per-replicate [`CoalescenceReplicateOutcome`]s in deterministic replicate-index order
/// into a canonical [`InferenceResult`].
///
/// Whenever any replicate is censored (`meeting_time.is_none()`), its [`ResumablePairState`] is
/// preserved in [`SignedReplicateArchive::resumable_states`] and `estimate_mean` / `replicate_se`
/// are set to `None` so truncated pairs are NEVER folded into an unbiased summary.
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if result construction fails.
#[allow(clippy::cast_precision_loss)]
pub fn assemble_coalescence_result(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    config: &CoalescenceConfig,
    replicate_outputs: &[CoalescenceReplicateOutcome],
) -> Result<InferenceResult, OracleError> {
    let n_replicates = replicate_outputs.len();
    let mut replicates = Vec::with_capacity(n_replicates);
    let mut meeting_times = Vec::with_capacity(n_replicates);
    let mut resumable_states = Vec::new();
    let mut n_censored = 0_usize;
    let mut max_meeting_time: Option<u64> = None;

    for out in replicate_outputs {
        if let (Some(est), Some(tau)) = (out.estimate, out.meeting_time) {
            replicates.push(est);
            max_meeting_time = Some(max_meeting_time.map_or(tau, |cur| cur.max(tau)));
        } else {
            replicates.push(f64::NAN);
            n_censored += 1;
            if let Some(ref st) = out.resumable {
                resumable_states.push(st.clone());
            }
        }
        meeting_times.push(out.meeting_time);
    }

    let (estimate_mean, replicate_se) = if n_censored == 0 && n_replicates > 0 {
        let n_f = n_replicates as f64;
        let mean = replicates.iter().sum::<f64>() / n_f;
        let se = if n_replicates > 1 {
            let var = replicates
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / (n_f - 1.0);
            Some((var / n_f).sqrt())
        } else {
            None
        };
        (Some(mean), se)
    } else {
        (None, None)
    };

    let completion_status = if n_censored == 0 {
        CompletionStatus::AllMet
    } else {
        CompletionStatus::CensoredWithResumableState {
            unfinished_pairs: n_censored,
        }
    };

    let archive = SignedReplicateArchive {
        observable_id: config.observable_id.clone(),
        lag: config.lag,
        window_start: config.window_start,
        window_end: config.window_end,
        replicates,
        meeting_times,
        completion_status,
        resumable_states,
    };

    let diagnostics = UnbiasedDiagnostics {
        estimate_mean,
        replicate_se,
        max_meeting_time,
        n_censored,
        all_met: n_censored == 0,
    };

    let notes = vec![
        "algorithm=Paper10-CoalescenceUnbiasedHMC".to_owned(),
        format!(
            "lag={},window=[{},{}]",
            config.lag, config.window_start, config.window_end
        ),
        format!("max_steps={},n_censored={n_censored}", config.max_steps),
    ];
    let provenance = make_provenance("Coalescence Unbiased HMC", desc, device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::SignedUnbiasedEstimate {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Run Paper 10 Coalescence Unbiased HMC locally over `plan.n_draws` independent signed replicates.
///
/// Preserves exact censoring status (`CompletionStatus::CensoredWithResumableState`) if any pair
/// reaches `config.max_steps` without meeting — NEVER silently discards unfinished pairs.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration or fatal evaluator error.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::needless_pass_by_value
)]
pub fn run_coalescence_local<'o, O, F>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &CoalescenceConfig,
    observable: F,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
    F: Fn(&[f64]) -> f64,
{
    if config.lag == 0 || config.window_end < config.window_start {
        return Err(OracleError::DomainError {
            message: "Coalescence requires lag >= 1 and window_end >= window_start".to_owned(),
        });
    }

    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_replicates = plan.n_draws;
    let mut eval = oracle.acquire_evaluator()?;

    let mut outputs = Vec::with_capacity(n_replicates);
    for r in 0..n_replicates {
        outputs.push(run_coalescence_replicate(
            &mut eval,
            dim,
            r as u32,
            plan.seed,
            config,
            &observable,
        )?);
    }

    assemble_coalescence_result(&desc, run.device(), plan, config, &outputs)
}

/// Run Paper 10 Coalescence Unbiased HMC replicates concurrently via `rayon` (when the `parallel`
/// feature is enabled, falling back to deterministic single-threaded execution when disabled)
/// over a validated [`PreparedParallelRun`].
///
/// Produces **bit-identical** replicate estimates, meeting times, and diagnostics compared to
/// [`run_coalescence_local`] regardless of thread count.
///
/// # Errors
/// Returns [`OracleError`] on invalid configuration, worker evaluator failure, or fatal evaluation error.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::needless_pass_by_value
)]
pub fn run_coalescence_parallel<O, F>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &CoalescenceConfig,
    observable: F,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
    F: Fn(&[f64]) -> f64 + Sync,
{
    if config.lag == 0 || config.window_end < config.window_start {
        return Err(OracleError::DomainError {
            message: "Coalescence requires lag >= 1 and window_end >= window_start".to_owned(),
        });
    }

    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_replicates = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let outputs: Vec<CoalescenceReplicateOutcome> = (0..n_replicates)
        .into_par_iter()
        .map_init(
            || oracle.spawn_worker_evaluator(),
            |eval_res, r| {
                let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                run_coalescence_replicate(eval, dim, r as u32, seed, config, &observable)
            },
        )
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let outputs: Vec<CoalescenceReplicateOutcome> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_replicates);
        for r in 0..n_replicates {
            out.push(run_coalescence_replicate(
                &mut eval,
                dim,
                r as u32,
                seed,
                config,
                &observable,
            )?);
        }
        out
    };

    assemble_coalescence_result(&desc, run.device(), plan, config, &outputs)
}

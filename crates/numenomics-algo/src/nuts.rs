//! Multinomial No-U-Turn Sampler (NUTS) with dual-averaging step-size adaptation,
//! Welford diagonal mass-matrix adaptation, and `Philox-4x32-10` substreams.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{
    ExecutionDevice, InferencePlan, NutsExecutionToken, NutsPlan, PreparedParallelRun, PreparedRun,
};
use numenomics_core::result::{ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{log_add_exp, make_provenance};

/// Configuration parameters for Multinomial NUTS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NutsConfig {
    /// Target Metropolis acceptance statistic for dual averaging (default `0.8`).
    pub target_accept: f64,
    /// Maximum binary tree depth `D` (at most `2^D - 1` leapfrog steps; default `10`).
    pub max_tree_depth: usize,
    /// Energy error threshold above which a transition is flagged divergent (default `1000.0`).
    pub max_delta_h: f64,
    /// Optional fixed initial step size; if `None`, found via Hoffman–Gelman Algorithm 4.
    pub initial_step_size: Option<f64>,
    /// Whether to adapt a diagonal inverse mass matrix during warmup (default `true`).
    pub adapt_mass_matrix: bool,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            target_accept: 0.8,
            max_tree_depth: 10,
            max_delta_h: 1000.0,
            initial_step_size: None,
            adapt_mass_matrix: true,
        }
    }
}

/// Output of a single NUTS chain execution.
///
/// Designed so `numenomics-engine` (Layer 3) can invoke [`run_nuts_chain`] concurrently
/// over a `PreparedParallelRun` and then assemble the final [`InferenceResult`] via
/// [`assemble_nuts_result`].
#[derive(Clone, Debug, PartialEq)]
pub struct NutsChainOutput {
    /// Post-warmup draws in row-major `[n_draws, dim]` order.
    pub draws: Vec<f64>,
    /// Hamiltonian energies `H(q, p)` recorded at each post-warmup draw (for E-BFMI).
    pub energies: Vec<f64>,
    /// Count of divergent transitions during post-warmup sampling.
    pub n_divergent: u64,
    /// Adapted step size used during production sampling.
    pub final_step_size: f64,
    /// Adapted diagonal inverse mass matrix `M^{-1}`.
    pub inv_mass_diag: Vec<f64>,
}

/// Dual-averaging step-size adapter (Hoffman & Gelman 2014).
#[derive(Clone, Debug)]
struct DualAveraging {
    mu: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    log_eps: f64,
    log_eps_bar: f64,
    h_bar: f64,
    m: u64,
}

impl DualAveraging {
    fn new(initial_eps: f64, target_accept: f64) -> Self {
        let eps = initial_eps.clamp(1e-7, 10.0);
        Self {
            mu: (10.0 * eps).ln(),
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            log_eps: eps.ln(),
            log_eps_bar: eps.ln(),
            h_bar: 0.0,
            m: 0,
        }
    }

    fn reset(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-7, 10.0);
        self.mu = (10.0 * clamped).ln();
        self.log_eps = clamped.ln();
        self.log_eps_bar = clamped.ln();
        self.h_bar = 0.0;
        self.m = 0;
    }

    #[allow(clippy::cast_precision_loss)]
    fn update(&mut self, accept_stat: f64) -> f64 {
        self.m += 1;
        let m_f = self.m as f64;
        let stat = if accept_stat.is_finite() {
            accept_stat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w = 1.0 / (m_f + self.t0);
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target_accept - stat);
        self.log_eps = (self.mu - (m_f.sqrt() / self.gamma) * self.h_bar).clamp(-16.0, 4.0);
        let eta = m_f.powf(-self.kappa);
        self.log_eps_bar = eta * self.log_eps + (1.0 - eta) * self.log_eps_bar;
        self.log_eps.exp()
    }

    fn final_step_size(&self) -> f64 {
        if self.m == 0 {
            self.log_eps.exp()
        } else {
            self.log_eps_bar.exp()
        }
    }
}

/// Online Welford variance estimator for diagonal mass-matrix adaptation.
#[derive(Clone, Debug)]
struct WelfordDiag {
    n: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl WelfordDiag {
    fn new(dim: usize) -> Self {
        Self {
            n: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn push(&mut self, x: &[f64]) {
        self.n += 1;
        let n_f = self.n as f64;
        for (i, &xi) in x.iter().enumerate() {
            let delta = xi - self.mean[i];
            self.mean[i] += delta / n_f;
            let delta2 = xi - self.mean[i];
            self.m2[i] += delta * delta2;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn regularized_variance(&self) -> Vec<f64> {
        let dim = self.mean.len();
        if self.n < 3 {
            return vec![1.0; dim];
        }
        let n_f = self.n as f64;
        // Stan-style shrinkage toward 1e-3 with weight 5 / (n + 5).
        let w = n_f / (n_f + 5.0);
        let shrink = (5.0 / (n_f + 5.0)) * 1e-3;
        self.m2
            .iter()
            .map(|&m2i| {
                let sample_var = m2i / (n_f - 1.0);
                (w * sample_var + shrink).clamp(1e-6, 1e6)
            })
            .collect()
    }
}

/// Kinetic energy `0.5 * sum_i inv_mass[i] * p[i]^2`.
#[inline]
fn kinetic_energy(p: &[f64], inv_mass: &[f64]) -> f64 {
    0.5 * p
        .iter()
        .zip(inv_mass.iter())
        .map(|(&pi, &mi)| mi * pi * pi)
        .sum::<f64>()
}

/// Generalized U-turn criterion (Betancourt 2017):
/// `(q_plus - q_minus) . (M^{-1} p_minus) >= 0 && (q_plus - q_minus) . (M^{-1} p_plus) >= 0`.
#[inline]
fn no_u_turn(
    q_minus: &[f64],
    q_plus: &[f64],
    p_minus: &[f64],
    p_plus: &[f64],
    inv_mass: &[f64],
) -> bool {
    let mut dot_minus = 0.0;
    let mut dot_plus = 0.0;
    for i in 0..q_minus.len() {
        let dq = q_plus[i] - q_minus[i];
        let v_minus = inv_mass[i] * p_minus[i];
        let v_plus = inv_mass[i] * p_plus[i];
        dot_minus += dq * v_minus;
        dot_plus += dq * v_plus;
    }
    dot_minus >= 0.0 && dot_plus >= 0.0
}

/// Outcome of a single leapfrog step.
enum LeapfrogOutcome {
    Finite {
        theta: Vec<f64>,
        p: Vec<f64>,
        lp: f64,
        grad: Vec<f64>,
    },
    Divergent,
}

/// Execute one symplectic leapfrog step with step size `eps` (signed by direction `dir`).
fn leapfrog_step<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    inv_mass: &[f64],
    eps: f64,
) -> Result<LeapfrogOutcome, OracleError> {
    let dim = theta.len();
    let mut p_half = Vec::with_capacity(dim);
    let mut theta_new = Vec::with_capacity(dim);
    for i in 0..dim {
        let ph = p[i] + 0.5 * eps * grad[i];
        let qn = theta[i] + eps * inv_mass[i] * ph;
        if !ph.is_finite() || !qn.is_finite() {
            return Ok(LeapfrogOutcome::Divergent);
        }
        p_half.push(ph);
        theta_new.push(qn);
    }

    let mut grad_new = vec![0.0; dim];
    match eval.log_density_grad(&theta_new, &mut grad_new) {
        Ok(EvalOutcome::Finite(lp_new)) => {
            if !lp_new.is_finite() || grad_new.iter().any(|g| !g.is_finite()) {
                return Ok(LeapfrogOutcome::Divergent);
            }
            let mut p_new = Vec::with_capacity(dim);
            for i in 0..dim {
                let pn = p_half[i] + 0.5 * eps * grad_new[i];
                if !pn.is_finite() {
                    return Ok(LeapfrogOutcome::Divergent);
                }
                p_new.push(pn);
            }
            Ok(LeapfrogOutcome::Finite {
                theta: theta_new,
                p: p_new,
                lp: lp_new,
                grad: grad_new,
            })
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
            Ok(LeapfrogOutcome::Divergent)
        }
        Err(fatal) => Err(fatal),
    }
}

/// Heuristic initial step-size search (Hoffman & Gelman 2014, Algorithm 4).
fn find_reasonable_step_size<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    lp: f64,
    grad: &[f64],
    inv_mass: &[f64],
    rng: &mut Substream,
) -> Result<f64, OracleError> {
    let dim = theta.len();
    let mut p = Vec::with_capacity(dim);
    for &mi in inv_mass {
        p.push(rng.normal_f64() / mi.sqrt());
    }
    let h0 = -lp + kinetic_energy(&p, inv_mass);

    let mut eps = 1.0_f64;
    let first_log_accept = match leapfrog_step(eval, theta, &p, grad, inv_mass, eps)? {
        LeapfrogOutcome::Finite {
            p: p1, lp: lp1, ..
        } => {
            let h1 = -lp1 + kinetic_energy(&p1, inv_mass);
            h0 - h1
        }
        LeapfrogOutcome::Divergent => f64::NEG_INFINITY,
    };

    let target = -(2.0_f64.ln());
    let direction: f64 = if first_log_accept > target { 1.0 } else { -1.0 };

    for _ in 0..30 {
        let next_eps = if direction > 0.0 {
            eps * 2.0
        } else {
            eps * 0.5
        };
        if !(1e-6..=10.0).contains(&next_eps) {
            break;
        }
        eps = next_eps;
        let log_accept = match leapfrog_step(eval, theta, &p, grad, inv_mass, eps)? {
            LeapfrogOutcome::Finite {
                p: p1, lp: lp1, ..
            } => {
                let h1 = -lp1 + kinetic_energy(&p1, inv_mass);
                h0 - h1
            }
            LeapfrogOutcome::Divergent => f64::NEG_INFINITY,
        };
        if (direction > 0.0 && log_accept <= target) || (direction < 0.0 && log_accept >= target) {
            break;
        }
    }
    Ok(eps.clamp(1e-5, 2.0))
}

/// Subtree returned by recursive multinomial NUTS tree construction.
struct SubTree {
    theta_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    theta_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    theta_prop: Vec<f64>,
    lp_prop: f64,
    grad_prop: Vec<f64>,
    energy_prop: f64,
    log_sum_weight: f64,
    valid: bool,
    divergent: bool,
    sum_alpha: f64,
    n_alpha: usize,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_tree<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    inv_mass: &[f64],
    dir: f64,
    depth: usize,
    eps: f64,
    h0: f64,
    max_delta_h: f64,
    rng: &mut Substream,
) -> Result<SubTree, OracleError> {
    if depth == 0 {
        return match leapfrog_step(eval, theta, p, grad, inv_mass, dir * eps)? {
            LeapfrogOutcome::Finite {
                theta: q1,
                p: p1,
                lp: lp1,
                grad: g1,
            } => {
                let h1 = -lp1 + kinetic_energy(&p1, inv_mass);
                let delta_h = h1 - h0;
                let divergent = !delta_h.is_finite() || delta_h > max_delta_h;
                let log_w = if divergent {
                    f64::NEG_INFINITY
                } else {
                    -delta_h
                };
                let alpha = if divergent {
                    0.0
                } else {
                    (-delta_h).exp().min(1.0)
                };
                Ok(SubTree {
                    theta_minus: q1.clone(),
                    p_minus: p1.clone(),
                    grad_minus: g1.clone(),
                    theta_plus: q1.clone(),
                    p_plus: p1,
                    grad_plus: g1.clone(),
                    theta_prop: q1,
                    lp_prop: lp1,
                    grad_prop: g1,
                    energy_prop: h1,
                    log_sum_weight: log_w,
                    valid: !divergent,
                    divergent,
                    sum_alpha: alpha,
                    n_alpha: 1,
                })
            }
            LeapfrogOutcome::Divergent => Ok(SubTree {
                theta_minus: theta.to_vec(),
                p_minus: p.to_vec(),
                grad_minus: grad.to_vec(),
                theta_plus: theta.to_vec(),
                p_plus: p.to_vec(),
                grad_plus: grad.to_vec(),
                theta_prop: theta.to_vec(),
                lp_prop: f64::NEG_INFINITY,
                grad_prop: grad.to_vec(),
                energy_prop: f64::INFINITY,
                log_sum_weight: f64::NEG_INFINITY,
                valid: false,
                divergent: true,
                sum_alpha: 0.0,
                n_alpha: 1,
            }),
        };
    }

    let first = build_tree(
        eval,
        theta,
        p,
        grad,
        inv_mass,
        dir,
        depth - 1,
        eps,
        h0,
        max_delta_h,
        rng,
    )?;

    if !first.valid {
        return Ok(first);
    }

    let second = if dir < 0.0 {
        build_tree(
            eval,
            &first.theta_minus,
            &first.p_minus,
            &first.grad_minus,
            inv_mass,
            dir,
            depth - 1,
            eps,
            h0,
            max_delta_h,
            rng,
        )?
    } else {
        build_tree(
            eval,
            &first.theta_plus,
            &first.p_plus,
            &first.grad_plus,
            inv_mass,
            dir,
            depth - 1,
            eps,
            h0,
            max_delta_h,
            rng,
        )?
    };

    let combined_log_w = log_add_exp(first.log_sum_weight, second.log_sum_weight);
    let choose_second = if second.valid && combined_log_w.is_finite() {
        let p_second = (second.log_sum_weight - combined_log_w).exp();
        rng.uniform_f64() < p_second
    } else {
        false
    };

    let (theta_prop, lp_prop, grad_prop, energy_prop) = if choose_second {
        (
            second.theta_prop,
            second.lp_prop,
            second.grad_prop,
            second.energy_prop,
        )
    } else {
        (
            first.theta_prop,
            first.lp_prop,
            first.grad_prop,
            first.energy_prop,
        )
    };

    let (theta_minus, p_minus, grad_minus, theta_plus, p_plus, grad_plus) = if dir < 0.0 {
        (
            second.theta_minus,
            second.p_minus,
            second.grad_minus,
            first.theta_plus,
            first.p_plus,
            first.grad_plus,
        )
    } else {
        (
            first.theta_minus,
            first.p_minus,
            first.grad_minus,
            second.theta_plus,
            second.p_plus,
            second.grad_plus,
        )
    };

    let turning = !no_u_turn(&theta_minus, &theta_plus, &p_minus, &p_plus, inv_mass);
    let valid = second.valid && !turning;

    Ok(SubTree {
        theta_minus,
        p_minus,
        grad_minus,
        theta_plus,
        p_plus,
        grad_plus,
        theta_prop,
        lp_prop,
        grad_prop,
        energy_prop,
        log_sum_weight: combined_log_w,
        valid,
        divergent: first.divergent || second.divergent,
        sum_alpha: first.sum_alpha + second.sum_alpha,
        n_alpha: first.n_alpha + second.n_alpha,
    })
}

/// Execute a single multinomial NUTS transition from `(theta, lp, grad)`.
/// Returns `(accept_stat, divergent, new_energy)`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn nuts_transition<E: GradEvaluator>(
    eval: &mut E,
    theta: &mut Vec<f64>,
    lp: &mut f64,
    grad: &mut Vec<f64>,
    inv_mass: &[f64],
    eps: f64,
    config: &NutsConfig,
    rng: &mut Substream,
) -> Result<(f64, bool, f64), OracleError> {
    let dim = theta.len();
    let mut p0 = Vec::with_capacity(dim);
    for &mi in inv_mass {
        p0.push(rng.normal_f64() / mi.sqrt());
    }
    let h0 = -(*lp) + kinetic_energy(&p0, inv_mass);

    let mut theta_minus = theta.clone();
    let mut p_minus = p0.clone();
    let mut grad_minus = grad.clone();
    let mut theta_plus = theta.clone();
    let mut p_plus = p0;
    let mut grad_plus = grad.clone();

    let mut log_sum_w = 0.0_f64; // log(exp(H0 - H0)) = 0.0
    let mut current_energy = h0;
    let mut sum_alpha = 0.0_f64;
    let mut n_alpha = 0_usize;
    let mut any_divergent = false;

    for depth in 0..config.max_tree_depth {
        let dir = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
        let sub = if dir < 0.0 {
            build_tree(
                eval,
                &theta_minus,
                &p_minus,
                &grad_minus,
                inv_mass,
                dir,
                depth,
                eps,
                h0,
                config.max_delta_h,
                rng,
            )?
        } else {
            build_tree(
                eval,
                &theta_plus,
                &p_plus,
                &grad_plus,
                inv_mass,
                dir,
                depth,
                eps,
                h0,
                config.max_delta_h,
                rng,
            )?
        };

        sum_alpha += sub.sum_alpha;
        n_alpha += sub.n_alpha;
        if sub.divergent {
            any_divergent = true;
        }

        if sub.valid {
            // Biased progressive multinomial selection (Betancourt 2017):
            // accept proposal from new subtree with probability min(1, w_sub / w_main).
            let accept_prob = (sub.log_sum_weight - log_sum_w).exp().min(1.0);
            if rng.uniform_f64() < accept_prob {
                *theta = sub.theta_prop;
                *lp = sub.lp_prop;
                *grad = sub.grad_prop;
                current_energy = sub.energy_prop;
            }
        }

        if dir < 0.0 {
            theta_minus = sub.theta_minus;
            p_minus = sub.p_minus;
            grad_minus = sub.grad_minus;
        } else {
            theta_plus = sub.theta_plus;
            p_plus = sub.p_plus;
            grad_plus = sub.grad_plus;
        }

        log_sum_w = log_add_exp(log_sum_w, sub.log_sum_weight);

        if !sub.valid || !no_u_turn(&theta_minus, &theta_plus, &p_minus, &p_plus, inv_mass) {
            break;
        }
    }

    let accept_stat = if n_alpha > 0 {
        sum_alpha / (n_alpha as f64)
    } else {
        0.0
    };
    Ok((accept_stat, any_divergent, current_energy))
}

/// Find a finite starting point for a chain using `PhaseDomain::Pilot`.
fn initialize_chain<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    rng: &mut Substream,
) -> Result<(Vec<f64>, f64, Vec<f64>), OracleError> {
    let mut theta = vec![0.0; dim];
    let mut grad = vec![0.0; dim];
    for attempt in 0..32 {
        let scale = if attempt == 0 { 0.5 } else { 0.25 };
        for x in &mut theta {
            *x = rng.normal_f64() * scale;
        }
        match eval.log_density_grad(&theta, &mut grad) {
            Ok(EvalOutcome::Finite(lp))
                if lp.is_finite() && grad.iter().all(|g| g.is_finite()) =>
            {
                return Ok((theta, lp, grad));
            }
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    Err(OracleError::DomainError {
        message: "failed to find finite initial point for NUTS chain".to_owned(),
    })
}

/// Execute a single NUTS chain using `PhaseDomain::Pilot` for warmup and
/// `PhaseDomain::Production` for post-warmup draws.
///
/// Requires a sealed [`NutsExecutionToken`] minted by `PreparedRun` / `PreparedParallelRun`
/// so callers cannot bypass `prepare` validation or forge self-declared measure/capability flags.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig` (e.g. `max_tree_depth == 0`), fatal evaluator
/// failure, or if no finite starting state is found.
#[allow(clippy::too_many_arguments)]
pub fn run_nuts_chain<E: GradEvaluator>(
    _token: NutsExecutionToken,
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
) -> Result<NutsChainOutput, OracleError> {
    if config.max_tree_depth == 0 {
        return Err(OracleError::DomainError {
            message: "NutsConfig::max_tree_depth must be >= 1".to_owned(),
        });
    }
    if !config.target_accept.is_finite() || config.target_accept <= 0.0 || config.target_accept >= 1.0
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::target_accept must lie in (0, 1), got {}",
                config.target_accept
            ),
        });
    }
    if !config.max_delta_h.is_finite() || config.max_delta_h <= 0.0 {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::max_delta_h must be finite and > 0, got {}",
                config.max_delta_h
            ),
        });
    }
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    let (mut theta, mut lp, mut grad) = initialize_chain(eval, dim, &mut init_rng)?;

    let mut inv_mass = vec![1.0; dim];
    let initial_eps = match config.initial_step_size {
        Some(eps) => eps,
        None => find_reasonable_step_size(eval, &theta, lp, &grad, &inv_mass, &mut init_rng)?,
    };

    let mut da = DualAveraging::new(initial_eps, config.target_accept);
    let mut eps = initial_eps;

    // Warmup window boundaries: fast initial (15%), slow mass-matrix (70%), fast terminal (15%).
    let mass_start = (n_warmup * 15) / 100;
    let mass_end = (n_warmup * 85) / 100;
    let use_mass_adapt = config.adapt_mass_matrix && n_warmup >= 40 && mass_end > mass_start + 5;
    let mut welford = WelfordDiag::new(dim);

    for step in 0..n_warmup {
        let mut step_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, (step + 1) as u64);
        let (accept_stat, _div, _energy) =
            nuts_transition(eval, &mut theta, &mut lp, &mut grad, &inv_mass, eps, config, &mut step_rng)?;

        if use_mass_adapt && step >= mass_start && step < mass_end {
            welford.push(&theta);
        }

        eps = da.update(accept_stat);

        if use_mass_adapt && step + 1 == mass_end {
            inv_mass = welford.regularized_variance();
            let refreshed_eps =
                find_reasonable_step_size(eval, &theta, lp, &grad, &inv_mass, &mut step_rng)?;
            da.reset(refreshed_eps);
            eps = refreshed_eps;
        }
    }

    let final_eps = if n_warmup > 0 {
        da.final_step_size()
    } else {
        initial_eps
    };

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;

    for step in 0..n_draws {
        let mut step_rng = Substream::new(seed, PhaseDomain::Production, chain_id, step as u64);
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut theta,
            &mut lp,
            &mut grad,
            &inv_mass,
            final_eps,
            config,
            &mut step_rng,
        )?;
        if divergent {
            n_divergent += 1;
        }
        draws.extend_from_slice(&theta);
        energies.push(energy);
    }

    Ok(NutsChainOutput {
        draws,
        energies,
        n_divergent,
        final_step_size: final_eps,
        inv_mass_diag: inv_mass,
    })
}

/// Compute Energy Bayesian Fraction of Missing Information (E-BFMI) for one chain's energies.
#[allow(clippy::cast_precision_loss)]
fn compute_e_bfmi(energies: &[f64]) -> f64 {
    let n = energies.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = energies.iter().sum::<f64>() / (n as f64);
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return f64::NAN;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            d * d
        })
        .sum();
    numer / denom
}

/// Assemble per-chain [`NutsChainOutput`]s into a canonical [`InferenceResult`]
/// with column-major `[n_draws, n_chains, n_params]` storage and Layer 1 diagnostics.
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if chain dimensions are inconsistent.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn assemble_nuts_result(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    chains: &[NutsChainOutput],
) -> Result<InferenceResult, OracleError> {
    let n_chains = chains.len();
    let n_draws = plan.n_draws;
    let n_params = desc.dim;

    // Pack into canonical column-major [n_draws, n_chains, n_params]:
    // idx = draw + chain * n_draws + param * n_draws * n_chains
    let total = n_draws * n_chains * n_params;
    let mut col_major = vec![0.0; total];
    for (c, ch) in chains.iter().enumerate() {
        if ch.draws.len() != n_draws * n_params {
            return Err(OracleError::BackendFailure {
                message: format!(
                    "chain {c} draw buffer mismatch: expected {}, got {}",
                    n_draws * n_params,
                    ch.draws.len()
                ),
            });
        }
        for d in 0..n_draws {
            for p in 0..n_params {
                let src = d * n_params + p;
                let dst = d + c * n_draws + p * n_draws * n_chains;
                col_major[dst] = ch.draws[src];
            }
        }
    }

    // Compute per-parameter rank-split-Rhat, bulk/tail ESS, and MCSE.
    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for p in 0..n_params {
        let param_base = p * n_draws * n_chains;
        let chain_slices: Vec<&[f64]> = (0..n_chains)
            .map(|c| {
                let start = param_base + c * n_draws;
                &col_major[start..start + n_draws]
            })
            .collect();

        let rhat = rank_split_rhat(&chain_slices);
        let ess = bulk_tail_ess(&chain_slices);

        // Compute pooled sample standard deviation for MCSE = sd / sqrt(ess_bulk).
        let param_all = &col_major[param_base..param_base + n_draws * n_chains];
        let total_n = param_all.len() as f64;
        let mean = param_all.iter().sum::<f64>() / total_n;
        let var = if param_all.len() > 1 {
            param_all
                .iter()
                .map(|&x| (x - mean) * (x - mean))
                .sum::<f64>()
                / (total_n - 1.0)
        } else {
            0.0
        };
        let param_mcse = if ess.ess_bulk > 0.0 && ess.ess_bulk.is_finite() {
            var.sqrt() / ess.ess_bulk.sqrt()
        } else {
            f64::NAN
        };

        split_rank_rhat.push(rhat.value);
        rhat_status.push(rhat.status);
        ess_bulk.push(ess.ess_bulk);
        ess_tail.push(ess.ess_tail);
        mcse.push(param_mcse);
    }

    let e_bfmi: Vec<f64> = chains.iter().map(|c| compute_e_bfmi(&c.energies)).collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();

    let archive = ChainDrawsArchive::new(
        n_draws,
        n_chains,
        n_params,
        desc.param_names.clone(),
        Arc::from(col_major),
        None,
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let diagnostics = ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi,
        n_divergent,
    };

    let notes = vec![
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!(
            "final_step_sizes={:?}",
            chains.iter().map(|c| c.final_step_size).collect::<Vec<_>>()
        ),
    ];
    let provenance = make_provenance(&plan.method_name, desc, device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Run multinomial NUTS locally on the caller thread with default [`NutsConfig`].
///
/// Uses concrete lifetime bound `O::Evaluator<'o>: GradEvaluator` (zero HRTB `E0521`),
/// so non-`'static` borrowed-slice local oracles compile cleanly.
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
pub fn run_nuts_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    run_nuts_local_with_config(run, &NutsConfig::default())
}

/// Run multinomial NUTS locally on the caller thread with explicit [`NutsConfig`].
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_local_with_config<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS locally over a typed [`PreparedRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if configuration is invalid or evaluator execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_local<'o, O>(
    run: PreparedRun<'o, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let nuts_plan = run.method();
    let plan = nuts_plan.to_inference_plan();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (when the `parallel` feature is enabled,
/// falling back to deterministic single-threaded execution when disabled) over a validated
/// [`PreparedParallelRun<'_, O, InferencePlan>`].
///
/// Produces **bit-identical** draws and diagnostics compared to [`run_nuts_local_with_config`]
/// regardless of thread count, because each chain uses its own `Philox-4x32-10` substream
/// keyed by `(seed, phase, chain_id, step)` and results are assembled in deterministic
/// chain-index order.
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config)
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token,
                &mut eval,
                dim,
                c as u32,
                n_warmup,
                n_draws,
                seed,
                config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (with deterministic single-threaded
/// fallback when `parallel` is disabled) over a typed [`PreparedParallelRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_parallel<O>(
    run: PreparedParallelRun<'_, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method().to_inference_plan();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config)
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token,
                &mut eval,
                dim,
                c as u32,
                n_warmup,
                n_draws,
                seed,
                config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}

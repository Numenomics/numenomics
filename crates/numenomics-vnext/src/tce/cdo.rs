//! CDO-Kinetic: the mixed continuous / discrete kernel of the Ensemble Engine.
//!
//! One sweep is the composition `K_x^{1/2} ∘ K_ord ∘ K_cat ∘ K_x^{1/2}`; every factor
//! leaves the joint target invariant, so the sweep is `pi`-invariant (it is *not*
//! palindromic: `K_ord ∘ K_cat` is not its own reversal, and invariance, not reversibility,
//! is what the composition needs):
//!
//! * `K_x^{1/2}` — HMC on the continuous block conditional on the discrete state (dual
//!   averaging toward `0.651` in warmup, frozen afterwards; jittered integration time).
//! * `K_ord` — **lifted** lattice moves for ordinal coordinates: a persistent direction
//!   `m in {-1, +1}` per coordinate proposes `z + m`, accepted with `min(1, pi(z+m)/pi(z))`;
//!   on rejection (or at the boundary) `m` flips. This is `pi x Unif(m)`-invariant and
//!   non-reversible, so ordinal chains sweep ballistically instead of diffusing.
//! * `K_cat` — rejection-free **Suwa–Todo** irreversible moves on each categorical
//!   coordinate's full conditional (global balance holds exactly for any state ordering:
//!   the flows' row and column sums equal the weights by construction, Lean
//!   `suwa_todo_row_sum` / `suwa_todo_col_sum`; max-first ordering makes the move
//!   rejection-free), whose exact conditional probabilities also give Rao–Blackwellized
//!   marginals.

use numenomics_core::rng::{PhaseDomain, Substream};

use crate::error::VNextError;
use crate::num::van_der_corput;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::{Conditioned, Counted, DiscreteKind, EvalCounter, MixedTarget};
use crate::tce::hmc::{
    DualAveraging, HMC_OPTIMAL_ACCEPT, Metric, Point, QUARTER_PERIOD, TargetPotential,
    hmc_transition,
};
use numenomics_core::special::log_sum_exp;

/// CDO-Kinetic configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdoConfig {
    /// Independent chains.
    pub chains: usize,
    /// Warmup sweeps.
    pub n_warmup: usize,
    /// Production sweeps.
    pub n_draws: usize,
    /// Seed.
    pub seed: u64,
}

/// CDO-Kinetic output.
#[derive(Clone, Debug, PartialEq)]
pub struct CdoOutput {
    /// Continuous draws `[chain][draw][coord]`.
    pub x: Vec<Vec<Vec<f64>>>,
    /// Discrete draws `[chain][draw][coord]`.
    pub k: Vec<Vec<Vec<i64>>>,
    /// Marginal probabilities of each discrete coordinate over its support
    /// (Rao–Blackwellized for categorical coordinates, empirical for ordinal ones).
    pub marginals: Vec<Vec<f64>>,
    /// Supports matching `marginals`.
    pub supports: Vec<Vec<i64>>,
    /// Mean continuous HMC acceptance in production.
    pub accept_x: f64,
    /// Ordinal lifted-move acceptance in production.
    pub accept_ordinal: f64,
}

impl CdoOutput {
    /// Empirical probability of the joint discrete configuration `k`.
    pub fn joint_frequency(&self, k: &[i64]) -> f64 {
        let total: usize = self.k.iter().map(Vec::len).sum();
        let hits = self
            .k
            .iter()
            .flatten()
            .filter(|z| z.as_slice() == k)
            .count();
        hits as f64 / total.max(1) as f64
    }
}

/// Suwa–Todo transition probabilities from state `cur` for weights `w` (unnormalized,
/// linear scale). Returns `None` only for a zero-weight current state (caller uses Gibbs).
///
/// Global balance `sum_j v_ij = w_i = sum_j v_ji` holds exactly for every ordering (`F-14`
/// / `F-15`, Lean `suwa_todo_row_sum` / `suwa_todo_col_sum`), so the `O(n^2)` numerical
/// balance check runs in debug builds only.
pub fn suwa_todo_row(w: &[f64], cur: usize) -> Option<Vec<f64>> {
    let n = w.len();
    if n == 1 {
        return Some(vec![1.0]);
    }
    // Order: max weight first (ties by index) — independent of the current state.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then(a.cmp(&b)));
    let ws: Vec<f64> = order.iter().map(|&i| w[i]).collect();
    let mut s = vec![0.0; n + 1];
    for i in 0..n {
        s[i + 1] = s[i] + ws[i];
    }
    let total = s[n];
    // S_0 := S_n convention; Delta_ij = S_i - S_{j-1} + w_1 (1-based).
    let flow = |i: usize, j: usize| {
        let s_i = s[i + 1];
        let s_jm1 = if j == 0 { total } else { s[j] };
        let delta = s_i - s_jm1 + ws[0];
        delta
            .min(ws[i] + ws[j] - delta)
            .min(ws[i])
            .min(ws[j])
            .max(0.0)
    };
    if cfg!(debug_assertions) {
        let tol = 1e-9 * total.max(f64::MIN_POSITIVE);
        for i in 0..n {
            let row: f64 = (0..n).map(|j| flow(i, j)).sum();
            let col: f64 = (0..n).map(|j| flow(j, i)).sum();
            debug_assert!(
                !((row - ws[i]).abs() > tol || (col - ws[i]).abs() > tol),
                "Suwa–Todo balance violated at {i}: row {row}, col {col}, w {}",
                ws[i]
            );
        }
    }
    let ci = order.iter().position(|&o| o == cur)?;
    if !(ws[ci] > 0.0) {
        return None;
    }
    let mut p = vec![0.0; n];
    for j in 0..n {
        p[order[j]] = flow(ci, j) / ws[ci];
    }
    Some(p)
}

struct Chain {
    x: Vec<f64>,
    k: Vec<i64>,
    m: Vec<i64>,
    da: DualAveraging,
    metric: Metric,
}

fn leapfrog_steps(eps: f64, jitter: f64) -> usize {
    ((2.0 * jitter * QUARTER_PERIOD) / eps)
        .ceil()
        .clamp(1.0, 1024.0) as usize
}

fn x_half_step(
    target: &dyn MixedTarget,
    ch: &mut Chain,
    rng: &mut Substream,
    jitter: f64,
    adapt: bool,
    fixed_leapfrog: Option<usize>,
) -> f64 {
    if ch.x.is_empty() {
        return 1.0;
    }
    let cond = Conditioned::new(target, ch.k.clone());
    let pot = TargetPotential(&cond);
    let Some(cur) = Point::new(&pot, ch.x.clone()) else {
        return 0.0;
    };
    let eps = if adapt {
        ch.da.eps()
    } else {
        ch.da.final_eps()
    };
    let l = fixed_leapfrog.unwrap_or_else(|| leapfrog_steps(eps, jitter));
    let o = hmc_transition(&pot, &cur, eps, l, &ch.metric, rng);
    if adapt {
        ch.da.update(o.accept_prob);
    }
    ch.x = o.next.x;
    o.accept_prob
}

fn ordinal_step(
    target: &dyn MixedTarget,
    kinds: &[DiscreteKind],
    ch: &mut Chain,
    rng: &mut Substream,
) -> (usize, usize) {
    let mut acc = 0;
    let mut tried = 0;
    for (j, kind) in kinds.iter().enumerate() {
        let DiscreteKind::Ordinal { lo, hi } = *kind else {
            continue;
        };
        tried += 1;
        let prop = ch.k[j] + ch.m[j];
        let u = rng.uniform_f64();
        if prop < lo || prop > hi {
            ch.m[j] = -ch.m[j];
            continue;
        }
        let l0 = target.log_density_mixed(&ch.x, &ch.k);
        let mut kp = ch.k.clone();
        kp[j] = prop;
        let l1 = target.log_density_mixed(&ch.x, &kp);
        if l1.is_finite() && u.ln() < l1 - l0 {
            ch.k = kp;
            acc += 1;
        } else {
            ch.m[j] = -ch.m[j];
        }
    }
    (acc, tried)
}

fn categorical_step(
    target: &dyn MixedTarget,
    kinds: &[DiscreteKind],
    ch: &mut Chain,
    rng: &mut Substream,
    rb: &mut [Vec<f64>],
) {
    for (j, kind) in kinds.iter().enumerate() {
        let DiscreteKind::Categorical { k } = *kind else {
            continue;
        };
        let lw: Vec<f64> = (0..k as i64)
            .map(|v| {
                let mut kp = ch.k.clone();
                kp[j] = v;
                target.log_density_mixed(&ch.x, &kp)
            })
            .collect();
        let lz = log_sum_exp(&lw);
        if !lz.is_finite() {
            continue;
        }
        let w: Vec<f64> = lw.iter().map(|l| (l - lz).exp()).collect();
        for (r, wi) in rb[j].iter_mut().zip(&w) {
            *r += wi;
        }
        let cur = ch.k[j] as usize;
        let p = suwa_todo_row(&w, cur).unwrap_or_else(|| w.clone());
        ch.k[j] = sampling::categorical(rng, &p) as i64;
    }
}

/// Run CDO-Kinetic from `(x0, k0)`.
///
/// # Errors
/// [`VNextError::InvalidInput`] on dimension mismatch; [`VNextError::NoFinitePoint`] if the
/// initial state has zero density.
pub fn run_cdo_kinetic(
    target: &dyn MixedTarget,
    x0: &[f64],
    k0: &[i64],
    cfg: &CdoConfig,
) -> Result<CdoOutput, VNextError> {
    let (out, _) = run_cdo_kinetic_budgeted(target, x0, k0, cfg, None)?;
    Ok(out)
}

/// Budgeted CDO-Kinetic returning `(output, evals_spent, budget_exhausted)`.
///
/// Splits the remaining evaluation budget deterministically across chains so serial and
/// Rayon-parallel execution remain bit-identical while honoring `max_evals` (`S22`).
#[allow(clippy::too_many_lines)]
pub(crate) fn run_cdo_kinetic_budgeted(
    target: &dyn MixedTarget,
    x0: &[f64],
    k0: &[i64],
    cfg: &CdoConfig,
    max_evals: Option<u64>,
) -> Result<(CdoOutput, (u64, bool)), VNextError> {
    let kinds = target.discrete();
    if x0.len() != target.n_continuous() || k0.len() != kinds.len() {
        return Err(VNextError::InvalidInput(
            "CDO initial state dimension mismatch".into(),
        ));
    }
    let init_evals = u64::from(max_evals.is_none_or(|m| m > 0));
    if max_evals == Some(0) {
        let supports: Vec<Vec<i64>> = kinds.iter().map(DiscreteKind::values).collect();
        let marginals: Vec<Vec<f64>> = supports.iter().map(|s| vec![0.0; s.len()]).collect();
        return Ok((
            CdoOutput {
                x: vec![Vec::new(); cfg.chains.max(1)],
                k: vec![Vec::new(); cfg.chains.max(1)],
                marginals,
                supports,
                accept_x: 0.0,
                accept_ordinal: 0.0,
            },
            (0, true),
        ));
    }
    if !target.log_density_mixed(x0, k0).is_finite() {
        return Err(VNextError::NoFinitePoint("CDO initial state".into()));
    }
    let d = x0.len();
    let n_chains = cfg.chains.max(1);
    let remaining_after_init = max_evals.map(|m| m.saturating_sub(init_evals));
    let supports: Vec<Vec<i64>> = kinds.iter().map(DiscreteKind::values).collect();
    type ChainOut = (
        Vec<Vec<f64>>,
        Vec<Vec<i64>>,
        Vec<Vec<f64>>,
        f64,
        (usize, usize),
        u64,
        bool,
    );
    let runs: Vec<ChainOut> = par_map(n_chains, |c| {
        let chain_cap = remaining_after_init.map(|rem| {
            let base = rem / n_chains as u64;
            let extra = u64::from((c as u64) < rem % n_chains as u64);
            base + extra
        });
        let local_counter = EvalCounter::new();
        let counted = Counted::new(target, &local_counter);
        let mut ch = Chain {
            x: x0.to_vec(),
            k: k0.to_vec(),
            m: vec![1; kinds.len()],
            da: DualAveraging::new(1.0 / (d.max(1) as f64).powf(0.25), HMC_OPTIMAL_ACCEPT),
            metric: Metric::identity(d),
        };
        let mut rb: Vec<Vec<f64>> = supports.iter().map(|s| vec![0.0; s.len()]).collect();
        let mut warm_x: Vec<Vec<f64>> = Vec::new();
        let mut xs = Vec::with_capacity(cfg.n_draws);
        let mut ks = Vec::with_capacity(cfg.n_draws);
        let mut acc_x = 0.0;
        let mut ord = (0, 0);
        let mut exhausted = false;
        let max_discrete_cost: u64 = kinds
            .iter()
            .map(|k| match *k {
                DiscreteKind::Ordinal { .. } => 2u64,
                DiscreteKind::Categorical { k } => k as u64,
            })
            .sum();
        // Warmup sweeps: check remaining budget before each step; if warmup exhausts the
        // budget we stop cleanly without entering production.
        for it in 0..cfg.n_warmup {
            let jit = van_der_corput(it as u64);
            let l1 = if d > 0 {
                leapfrog_steps(ch.da.eps(), jit)
            } else {
                0
            };
            let first_half_worst = if d > 0 { (1 + l1) as u64 } else { 0 };
            if let Some(cap) = chain_cap
                && local_counter
                    .total()
                    .saturating_add(first_half_worst)
                    .saturating_add(max_discrete_cost)
                    > cap
            {
                exhausted = true;
                break;
            }
            let mut rng = sampling::stream(
                cfg.seed,
                PhaseDomain::Pilot,
                c as u64,
                StreamTag::Discrete,
                it as u64,
            );
            let _ = x_half_step(&counted, &mut ch, &mut rng, jit, true, Some(l1));
            let _ = ordinal_step(&counted, &kinds, &mut ch, &mut rng);
            let mut scratch: Vec<Vec<f64>> = supports.iter().map(|s| vec![0.0; s.len()]).collect();
            categorical_step(&counted, &kinds, &mut ch, &mut rng, &mut scratch);
            if d > 0 {
                let l2 = leapfrog_steps(ch.da.eps(), 1.0 - jit);
                let second_half_worst = (1 + l2) as u64;
                if let Some(cap) = chain_cap
                    && local_counter.total().saturating_add(second_half_worst) > cap
                {
                    exhausted = true;
                    break;
                }
                let _ = x_half_step(&counted, &mut ch, &mut rng, 1.0 - jit, true, Some(l2));
            }
            if d > 0 {
                if it >= cfg.n_warmup / 4 {
                    warm_x.push(ch.x.clone());
                }
                if it + 1 == cfg.n_warmup * 3 / 4 && warm_x.len() > 1 {
                    let refs: Vec<&[f64]> = warm_x.iter().map(Vec::as_slice).collect();
                    ch.metric = Metric::Diag(Metric::from_samples(&refs, None).diag_variances());
                    let e = ch.da.eps();
                    ch.da = DualAveraging::new(e, HMC_OPTIMAL_ACCEPT);
                }
            }
        }
        // Production sweeps (`S30`): `final_eps` is frozen after warmup, so both half-step
        // trajectory lengths `(l1, l2)` and the worst-case sweep cost depend strictly on
        // `(final_eps, jit)` — completely independent of chain state, divergences, or
        // ordinal boundary hits. Reserve worst-case cost monotonically before each sweep.
        if !exhausted {
            let final_eps = ch.da.final_eps();
            let mut reserved = local_counter.total();
            for prod_idx in 0..cfg.n_draws {
                let it = cfg.n_warmup + prod_idx;
                let jit = van_der_corput(it as u64);
                let (l1, l2, hmc_worst) = if d > 0 {
                    let l1 = leapfrog_steps(final_eps, jit);
                    let l2 = leapfrog_steps(final_eps, 1.0 - jit);
                    (l1, l2, ((1 + l1) + (1 + l2)) as u64)
                } else {
                    (0, 0, 0)
                };
                let sweep_worst = hmc_worst.saturating_add(max_discrete_cost);
                if let Some(cap) = chain_cap {
                    if reserved.saturating_add(sweep_worst) > cap {
                        exhausted = true;
                        break;
                    }
                    reserved += sweep_worst;
                }
                let mut rng = sampling::stream(
                    cfg.seed,
                    PhaseDomain::Production,
                    c as u64,
                    StreamTag::Discrete,
                    it as u64,
                );
                let a1 = x_half_step(&counted, &mut ch, &mut rng, jit, false, Some(l1));
                let (oa, ot) = ordinal_step(&counted, &kinds, &mut ch, &mut rng);
                categorical_step(&counted, &kinds, &mut ch, &mut rng, &mut rb);
                let a2 = x_half_step(&counted, &mut ch, &mut rng, 1.0 - jit, false, Some(l2));
                acc_x += f64::midpoint(a1, a2);
                ord.0 += oa;
                ord.1 += ot;
                xs.push(ch.x.clone());
                ks.push(ch.k.clone());
            }
        }
        (xs, ks, rb, acc_x, ord, local_counter.total(), exhausted)
    });
    let mut marginals: Vec<Vec<f64>> = supports.iter().map(|s| vec![0.0; s.len()]).collect();
    let n_total: usize = runs.iter().map(|r| r.1.len()).sum();
    let mut acc_x = 0.0;
    let mut ord = (0usize, 0usize);
    let mut evals_spent = init_evals;
    let mut budget_exhausted = false;
    for (_, ks, rb, ax, o, ev, ex) in &runs {
        acc_x += ax;
        ord.0 += o.0;
        ord.1 += o.1;
        evals_spent += ev;
        budget_exhausted |= *ex;
        for (j, kind) in kinds.iter().enumerate() {
            match kind {
                DiscreteKind::Categorical { .. } => {
                    for (m, r) in marginals[j].iter_mut().zip(&rb[j]) {
                        *m += r;
                    }
                }
                DiscreteKind::Ordinal { lo, .. } => {
                    for z in ks {
                        marginals[j][(z[j] - lo) as usize] += 1.0;
                    }
                }
            }
        }
    }
    for m in &mut marginals {
        let s: f64 = m.iter().sum();
        if s > 0.0 {
            for v in m.iter_mut() {
                *v /= s;
            }
        }
    }
    if let Some(cap) = max_evals
        && evals_spent > cap
    {
        budget_exhausted = true;
    }
    Ok((
        CdoOutput {
            x: runs.iter().map(|r| r.0.clone()).collect(),
            k: runs.into_iter().map(|r| r.1).collect(),
            marginals,
            supports,
            accept_x: acc_x / n_total.max(1) as f64,
            accept_ordinal: ord.0 as f64 / ord.1.max(1) as f64,
        },
        (evals_spent, budget_exhausted),
    ))
}

#[cfg(test)]
mod tests {
    use super::{CdoConfig, run_cdo_kinetic_budgeted};
    use crate::target::{DiscreteKind, MixedTarget};

    struct MixedOrd;
    impl MixedTarget for MixedOrd {
        fn n_continuous(&self) -> usize {
            1
        }
        fn discrete(&self) -> Vec<DiscreteKind> {
            vec![DiscreteKind::Ordinal { lo: 0, hi: 2 }]
        }
        fn log_density_mixed(&self, x: &[f64], k: &[i64]) -> f64 {
            let m = k[0] as f64 - 1.0;
            -0.5 * (x[0] - m).powi(2)
        }
        fn log_density_grad_mixed(&self, x: &[f64], k: &[i64], grad: &mut [f64]) -> f64 {
            let m = k[0] as f64 - 1.0;
            grad[0] = -(x[0] - m);
            -0.5 * (x[0] - m).powi(2)
        }
    }

    /// S30 (R3): production trajectories must be completely invariant to remaining budget
    /// (bit-identical to unbudgeted production whenever every sweep fits its reserved cost)
    /// and never exceed a tight cap.
    #[test]
    fn production_sweeps_are_budget_invariant_and_capped() {
        let cfg = CdoConfig {
            chains: 2,
            n_warmup: 20,
            n_draws: 30,
            seed: 30,
        };
        let (unbounded, (full_evals, full_ex)) =
            run_cdo_kinetic_budgeted(&MixedOrd, &[0.0], &[0], &cfg, None).unwrap();
        assert!(!full_ex);
        // Tight budget that stops cleanly before finishing production:
        let tight = (full_evals / 2).max(10);
        let (_, (spent_tight, ex_tight)) =
            run_cdo_kinetic_budgeted(&MixedOrd, &[0.0], &[0], &cfg, Some(tight)).unwrap();
        assert!(ex_tight);
        assert!(spent_tight <= tight, "spent {spent_tight} > {tight}");
        // Generous budget that finishes all sweeps: must be bit-identical to unbounded.
        let (bounded, (spent_ok, ex_ok)) =
            run_cdo_kinetic_budgeted(&MixedOrd, &[0.0], &[0], &cfg, Some(full_evals * 3)).unwrap();
        assert!(!ex_ok);
        assert_eq!(spent_ok, full_evals);
        assert_eq!(bounded.x, unbounded.x);
        assert_eq!(bounded.k, unbounded.k);
    }
}

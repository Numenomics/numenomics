//! Zero-gradient white-box group-effect whitening (smooth partial centering).
//!
//! For each hierarchical funnel edge `theta_j | (mu_j, phi_j) ~ N(mu_j, exp(2 * phi_j))`,
//! Stage-1 warmup draws `(theta_j, mu_j, phi_j)` are split deterministically into training
//! and held-out halves (even vs odd chains when `n_chains > 1`, first vs second half of draws
//! when `n_chains == 1`). On the training half, a zero-gradient conditional MLE fits an
//! approximate Gaussian likelihood `N(h_j; theta_j, 1 / I_j)` using zero extra target
//! evaluations. Each child is admitted only when its held-out log-likelihood gain exceeds a
//! strict positive margin and tracks its training gain; otherwise it stays purely non-centered
//! (`ChildEvidence::default()`). If installing or re-evaluating the mapped chain states hits
//! non-finite values or budget exhaustion, the transform rolls back cleanly to the prior
//! coordinates.
//!
//! Formal proofs of the diffeomorphism, numerical stability (`sigmoid` / `softplus`), exact
//! inverse, measure preservation, and rollback safety live in
//! `pudding/lean/src/Cascade/Transforms/GroupWhitening.lean`.

use numenomics_algo::nuts::PooledChainState;
use numenomics_core::simd;
use numenomics_ir::TapeScratch;

use crate::cascade::engine::whitebox::{ChildEvidence, StructuralPulledTarget, evidence_params};
use crate::cascade::plan::{BudgetedTarget, Deadline, EvalBudget};
use crate::par::par_map;
use crate::target::Target;

/// Minimum Stage-1 warmup draws required in both the training and held-out halves.
const MIN_HALF_DRAWS: usize = 16;
/// Minimum per-child held-out log-likelihood gain (nats per draw) to admit partial centering.
/// Any child whose held-out gain is below this margin or fails the stability ratio stays
/// non-centered; keeping small positive gains (`> 0.005`) avoids leaving un-capped heavy-tailed
/// children (e.g. horseshoe local scales) or breaking symmetry across a shared-scale plate while
/// rejecting finite-sample pure-prior noise.
const MIN_CHILD_GAIN: f64 = 0.005;
/// Minimum mean training data weight `E[q]` required to reject tiny-`I` lever-arm fits where
/// `h = mu + (theta - mu) / q` shoots far outside the posterior support.
const MIN_MEAN_Q: f64 = 0.05;
/// Maximum allowed distance `|h - mean(theta)| / sd(theta)` for the fitted likelihood center `h`.
const MAX_CENTER_Z: f64 = 4.0;
/// Minimum ratio `held_out_gain / train_gain` per child to guard against cross-chain overfitting.
const MIN_HELD_OUT_RATIO: f64 = 0.25;
/// Minimum aggregate held-out gain (nats per draw across accepted children) to repay re-equilibration.
const MIN_TOTAL_GAIN: f64 = 0.5;
/// Maximum allowed held-out regression across all fitted children as a fraction of accepted gain.
const MAX_NEG_LOSS_FRAC: f64 = 0.25;

/// Fit and validate white-box group-effect whitening at the Stage-1 warmup barrier.
///
/// Returns the coordinate indices of all whitened children (non-empty) iff a validated transform
/// was installed and every chain was cleanly remapped and re-evaluated; returns an empty `Vec`
/// with `pulled` and `states` unchanged otherwise.
pub(super) fn whiten_groups<T: Target + Sync>(
    pulled: &mut StructuralPulledTarget<'_, T>,
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Vec<usize> {
    let m = pulled.n_funnel_edges();
    if m == 0 || states.is_empty() {
        return Vec::new();
    }
    let children: Vec<usize> = pulled.children().collect();
    let d = pulled.dim();
    let mut train_obs: Vec<Vec<[f64; 3]>> = vec![Vec::new(); m];
    let mut test_obs: Vec<Vec<[f64; 3]>> = vec![Vec::new(); m];
    let mut tape = TapeScratch::default();

    // Deterministic split: even vs odd chains when multi-chain; first vs second half for 1 chain.
    for (k, st) in states.iter().enumerate() {
        let (pos, _) = st.adapter_histories();
        let n = pos.len();
        for (i, v) in pos.iter().enumerate() {
            if v.len() != d || !simd::all_finite(v) {
                continue;
            }
            let u = pulled.funnel_forward_to_u(v);
            if !simd::all_finite(&u) {
                continue;
            }
            let pri = pulled.priors_at_u(&u, &mut tape);
            let is_test = if states.len() > 1 {
                k % 2 == 1
            } else {
                2 * i >= n
            };
            let dst = if is_test {
                &mut test_obs
            } else {
                &mut train_obs
            };
            for (j, (&c, &(mu, phi))) in children.iter().zip(&pri).enumerate() {
                let theta = u[c];
                if theta.is_finite() && mu.is_finite() && phi.is_finite() {
                    dst[j].push([theta, mu, phi]);
                }
            }
        }
    }

    let evidence = if parallel {
        select_child_evidence(&train_obs, &test_obs)
    } else {
        crate::par::with_serial_execution(|| select_child_evidence(&train_obs, &test_obs))
    };
    let Some(evidence) = evidence else {
        return Vec::new();
    };

    // Map every chain's current position u -> v_new before mutating `pulled`.
    let old_evidence = pulled.evidence();
    let new_thetas: Vec<Vec<f64>> = states
        .iter()
        .map(|st| {
            let u = pulled.funnel_forward_to_u(&st.theta);
            pulled.funnel_inverse_from_u(&u, &evidence)
        })
        .collect();
    if new_thetas
        .iter()
        .any(|v| v.len() != d || !simd::all_finite(v))
    {
        return Vec::new();
    }

    if !pulled.set_evidence(&evidence) {
        return Vec::new();
    }

    let eval_one = |k: usize| -> Option<(f64, Vec<f64>)> {
        let guard = BudgetedTarget::new(&*pulled, budget, stop, u64::MAX, deadline);
        let v = &new_thetas[k];
        let mut g = vec![0.0_f64; d];
        let lp = guard.log_density_grad(v, &mut g);
        if lp.is_finite() && simd::all_finite(&g) && !guard.exhausted() {
            Some((lp, g))
        } else {
            None
        }
    };
    let mapped: Option<Vec<(f64, Vec<f64>)>> = if parallel {
        par_map(states.len(), eval_one).into_iter().collect()
    } else {
        (0..states.len()).map(eval_one).collect()
    };

    let Some(mapped) = mapped else {
        let restored = pulled.set_evidence(&old_evidence);
        debug_assert!(restored, "previous evidence must always remain valid");
        return Vec::new();
    };

    for ((st, v_new), (lp, g)) in states.iter_mut().zip(new_thetas).zip(mapped) {
        st.set_state_after_reparam(v_new, lp, g);
    }
    children
        .iter()
        .zip(&evidence)
        .filter_map(|(&c, ev)| ev.is_active().then_some(c))
        .collect()
}

/// Fit per-child evidence on `train_obs` and apply per-child and aggregate held-out validation
/// gates on `test_obs`.
///
/// Evaluates each child independently via deterministic [`par_map`] and folds the results in
/// strict child-index order `0..m`, guaranteeing bit-identical floating-point output across
/// serial and parallel runs.
///
/// Returns `None` if no child passes or the aggregate held-out gain fails to clear the deployment
/// threshold.
#[must_use]
pub(crate) fn select_child_evidence(
    train_obs: &[Vec<[f64; 3]>],
    test_obs: &[Vec<[f64; 3]>],
) -> Option<Vec<ChildEvidence>> {
    enum ChildOutcome {
        Skip,
        InvalidTest,
        Evaluated {
            candidate: ChildEvidence,
            train_gain: f64,
            test_gain: f64,
        },
    }

    let m = train_obs.len();
    if m == 0 || test_obs.len() != m {
        return None;
    }

    let eval_child = |j: usize| -> ChildOutcome {
        let tr = &train_obs[j];
        let te = &test_obs[j];
        if tr.len() < MIN_HALF_DRAWS || te.len() < MIN_HALF_DRAWS {
            return ChildOutcome::Skip;
        }
        let candidate = fit_child_evidence(tr);
        if !candidate.is_active() {
            return ChildOutcome::Skip;
        }
        let Some(train_gain) = mean_log_density_gain(tr, candidate) else {
            return ChildOutcome::Skip;
        };
        let Some(test_gain) = mean_log_density_gain(te, candidate) else {
            return ChildOutcome::InvalidTest;
        };
        ChildOutcome::Evaluated {
            candidate,
            train_gain,
            test_gain,
        }
    };

    let outcomes: Vec<ChildOutcome> = if m <= 1 {
        (0..m).map(eval_child).collect()
    } else {
        par_map(m, eval_child)
    };

    let mut evidence = vec![ChildEvidence::default(); m];
    let mut accepted_count = 0_usize;
    let mut accepted_test_gain = 0.0_f64;
    let mut raw_neg_loss = 0.0_f64;

    for (j, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            ChildOutcome::Skip => {}
            ChildOutcome::InvalidTest => return None,
            ChildOutcome::Evaluated {
                candidate,
                train_gain,
                test_gain,
            } => {
                if test_gain < 0.0 {
                    raw_neg_loss += -test_gain;
                }
                if train_gain > 0.0
                    && test_gain > MIN_CHILD_GAIN
                    && test_gain >= MIN_HELD_OUT_RATIO * train_gain
                {
                    evidence[j] = candidate;
                    accepted_count += 1;
                    accepted_test_gain += test_gain;
                }
            }
        }
    }

    if accepted_count == 0
        || accepted_test_gain < MIN_TOTAL_GAIN
        || raw_neg_loss > MAX_NEG_LOSS_FRAC * accepted_test_gain
    {
        return None;
    }
    Some(evidence)
}

/// Log-density `ln N(theta; mid, exp(2 * ls))` of `[theta, mu, phi]` up to a constant.
#[inline]
pub(crate) fn child_log_density(o: &[f64; 3], data: ChildEvidence) -> f64 {
    let [theta, mu, phi] = *o;
    let (mid, ls, _, _) = evidence_params(phi, mu, data);
    let inv_scale = (-ls).exp();
    let z = (theta - mid) * inv_scale;
    -0.5 * z * z - ls
}

/// Mean per-draw log-likelihood gain of `candidate` over pure non-centering (`ChildEvidence::default()`).
#[allow(clippy::cast_precision_loss)]
fn mean_log_density_gain(obs: &[[f64; 3]], candidate: ChildEvidence) -> Option<f64> {
    if obs.is_empty() {
        return None;
    }
    let mut sum = 0.0_f64;
    for o in obs {
        let lp_new = child_log_density(o, candidate);
        let lp_old = child_log_density(o, ChildEvidence::default());
        let diff = lp_new - lp_old;
        if !diff.is_finite() {
            return None;
        }
        sum += diff;
    }
    let mean = sum / (obs.len() as f64);
    mean.is_finite().then_some(mean)
}

/// Exact closed-form MLE of `center` for fixed `information > 0`, returning `(evidence, mean_q)`.
///
/// Since `q_i * exp(-2 * ls_i) == I` identically across all draws `i`, the precision cancels
/// from the weighted normal equation, leaving
/// `h* = sum_i (theta_i - (1 - q_i) * mu_i) / sum_i q_i`,
/// which is immune to overflow/underflow even at extreme prior log-scales `phi_i`.
#[allow(clippy::cast_precision_loss)]
fn best_center(obs: &[[f64; 3]], info: f64) -> (ChildEvidence, f64) {
    let probe = ChildEvidence {
        information: info,
        center: 0.0,
    };
    let mut sum_q = 0.0_f64;
    let mut sum_num = 0.0_f64;
    for &[theta, mu, phi] in obs {
        let (_, _, q, omq) = evidence_params(phi, mu, probe);
        sum_q += q;
        sum_num += theta - omq * mu;
    }
    let mean_q = sum_q / (obs.len() as f64);
    if !(sum_q > 1e-12 && mean_q >= MIN_MEAN_Q && sum_q.is_finite() && sum_num.is_finite()) {
        return (ChildEvidence::default(), 0.0);
    }
    let center = sum_num / sum_q;
    if center.is_finite() {
        (
            ChildEvidence {
                information: info,
                center,
            },
            mean_q,
        )
    } else {
        (ChildEvidence::default(), 0.0)
    }
}

/// Zero-gradient conditional MLE over `[theta, mu, phi]` training observations.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn fit_child_evidence(obs: &[[f64; 3]]) -> ChildEvidence {
    if obs.is_empty() {
        return ChildEvidence::default();
    }
    let inv_n = 1.0 / (obs.len() as f64);
    let mean_theta = obs.iter().map(|o| o[0]).sum::<f64>() * inv_n;
    let mean_phi = obs.iter().map(|o| o[2]).sum::<f64>() * inv_n;
    if !mean_theta.is_finite() || !mean_phi.is_finite() {
        return ChildEvidence::default();
    }
    let var_theta = obs
        .iter()
        .map(|o| {
            let d = o[0] - mean_theta;
            d * d
        })
        .sum::<f64>()
        * inv_n;
    let sd_theta = if var_theta.is_finite() && var_theta > 0.0 {
        var_theta.sqrt()
    } else {
        0.0
    };
    let max_center_dev = MAX_CENTER_Z * sd_theta;
    let base_log_info = (-2.0 * mean_phi).clamp(-500.0, 500.0);

    let none_ll: f64 = obs
        .iter()
        .map(|o| child_log_density(o, ChildEvidence::default()))
        .sum();
    if !none_ll.is_finite() {
        return ChildEvidence::default();
    }

    let score = |offset: f64| -> (f64, ChildEvidence) {
        let log_info = (base_log_info + offset).clamp(-650.0, 650.0);
        let info = log_info.exp();
        if !(info > 0.0 && info.is_finite()) {
            return (f64::NEG_INFINITY, ChildEvidence::default());
        }
        let (ev, _mean_q) = best_center(obs, info);
        if !ev.is_active() {
            return (f64::NEG_INFINITY, ChildEvidence::default());
        }
        // Reject unphysical lever-arm centers far outside the observed posterior support.
        if (ev.center - mean_theta).abs() > max_center_dev {
            return (f64::NEG_INFINITY, ChildEvidence::default());
        }
        let mut total = 0.0_f64;
        for o in obs {
            let lp = child_log_density(o, ev);
            if !lp.is_finite() {
                return (f64::NEG_INFINITY, ChildEvidence::default());
            }
            total += lp;
        }
        (total, ev)
    };

    let mut best = (none_ll, ChildEvidence::default());
    let mut best_offset = 0.0_f64;
    let mut found = false;
    for k in -6..=30 {
        let offset = f64::from(k);
        let s = score(offset);
        if s.0 > best.0 {
            best = s;
            best_offset = offset;
            found = true;
        }
    }
    if !found {
        return ChildEvidence::default();
    }
    let mut step = 1.0_f64;
    while step > 0.1 {
        step *= 0.5;
        for offset in [best_offset - step, best_offset + step] {
            let s = score(offset);
            if s.0 > best.0 {
                best = s;
                best_offset = offset;
            }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicBool, Ordering};

    use numenomics_algo::nuts::{
        LowRankDiagMetric, NutsConfig, init_pooled_chain, run_pooled_warmup_window,
    };
    use numenomics_core::rng::{PhaseDomain, Substream};
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::model_graph::ModelGraph;
    use numenomics_ir::schema::VarType;

    use super::*;
    use crate::cascade::engine::adaptive_walnuts::CascadeTargetEval;
    use crate::cascade::engine::{CascadeConfig, run_cascade_with_model};
    use crate::sampling::{self, StreamTag};

    fn std_normal(rng: &mut Substream) -> f64 {
        let u1: f64 = rng.uniform_f64().max(1e-12);
        let u2: f64 = rng.uniform_f64();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }

    #[test]
    fn held_out_gate_rejects_uninformative_and_accepts_strong_children() {
        let mut rng = sampling::stream(42, PhaseDomain::Pilot, 0, StreamTag::Coupled, 1);
        let n = 64_usize;

        // 1. Pure prior draws (no data): must be rejected (`None`).
        let mut prior_tr: Vec<Vec<[f64; 3]>> = (0..4).map(|_| Vec::with_capacity(n)).collect();
        let mut prior_te: Vec<Vec<[f64; 3]>> = (0..4).map(|_| Vec::with_capacity(n)).collect();
        for half in [&mut prior_tr, &mut prior_te] {
            for _ in 0..n {
                let mu = 0.5 * std_normal(&mut rng);
                let phi = -0.3 + 0.7 * std_normal(&mut rng);
                for ch in half.iter_mut() {
                    let theta = mu + phi.exp() * std_normal(&mut rng);
                    ch.push([theta, mu, phi]);
                }
            }
        }
        assert!(select_child_evidence(&prior_tr, &prior_te).is_none());

        // 2. Non-equilibrated / cross-chain disagreement: train at +5, test at -5 -> rejected.
        let mut split_tr: Vec<Vec<[f64; 3]>> = (0..2).map(|_| Vec::with_capacity(n)).collect();
        let mut split_te: Vec<Vec<[f64; 3]>> = (0..2).map(|_| Vec::with_capacity(n)).collect();
        for _ in 0..n {
            let phi = 0.2 * std_normal(&mut rng);
            for j in 0..2 {
                split_tr[j].push([5.0 + 0.05 * std_normal(&mut rng), 0.0, phi]);
                split_te[j].push([-5.0 + 0.05 * std_normal(&mut rng), 0.0, phi]);
            }
        }
        assert!(select_child_evidence(&split_tr, &split_te).is_none());

        // 3. Mixed plate: children 0..2 have strong likelihood (I = 100 around h = [1.5, -0.8]),
        //    children 2..4 are pure prior -> only 0..2 are accepted, 2..4 stay default.
        let mut mix_tr: Vec<Vec<[f64; 3]>> = (0..4).map(|_| Vec::with_capacity(n)).collect();
        let mut mix_te: Vec<Vec<[f64; 3]>> = (0..4).map(|_| Vec::with_capacity(n)).collect();
        let true_h = [1.5_f64, -0.8];
        let true_i = 100.0_f64;
        for half in [&mut mix_tr, &mut mix_te] {
            for _ in 0..n {
                let mu = 0.2 * std_normal(&mut rng);
                let phi = -0.2 + 0.6 * std_normal(&mut rng);
                for j in 0..2 {
                    let ev = ChildEvidence {
                        information: true_i,
                        center: true_h[j],
                    };
                    let (mid, ls, _, _) = evidence_params(phi, mu, ev);
                    half[j].push([mid + ls.exp() * std_normal(&mut rng), mu, phi]);
                }
                for j in 2..4 {
                    half[j].push([mu + phi.exp() * std_normal(&mut rng), mu, phi]);
                }
            }
        }
        let selected = select_child_evidence(&mix_tr, &mix_te).expect("mixed plate accepted");
        for j in 0..2 {
            assert!(selected[j].is_active(), "child {j} should be whitened");
            assert!(
                (selected[j].center - true_h[j]).abs() < 0.15,
                "child {j}: center={} vs {}",
                selected[j].center,
                true_h[j]
            );
            assert!(
                selected[j].information > 20.0 && selected[j].information < 500.0,
                "child {j}: info={}",
                selected[j].information
            );
        }
        for j in 2..4 {
            assert_eq!(
                selected[j],
                ChildEvidence::default(),
                "uninformative child {j} must stay non-centered"
            );
        }

        // 4. Lever-arm guard: tiny shift with huge variance must not fit an absurd center far
        //    outside the posterior support.
        let lever_obs: Vec<[f64; 3]> = (0..n)
            .map(|i| {
                let z = (i as f64 - 31.5) / 18.5;
                [1.4 + 0.5 * z, 1.2, -1.2]
            })
            .collect();
        let ev = fit_child_evidence(&lever_obs);
        if ev.is_active() {
            assert!(
                (ev.center - 1.4).abs() <= MAX_CENTER_Z * 0.5 + 1e-6,
                "lever-arm center must stay bounded: {ev:?}"
            );
        }
    }

    struct ToggleFailTarget<T: Target> {
        inner: T,
        fail: AtomicBool,
    }

    impl<T: Target> Target for ToggleFailTarget<T> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn log_density(&self, u: &[f64]) -> f64 {
            if self.fail.load(Ordering::Relaxed) {
                return f64::NEG_INFINITY;
            }
            self.inner.log_density(u)
        }

        fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
            if self.fail.load(Ordering::Relaxed) {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            self.inner.log_density_grad(u, grad)
        }
    }

    #[test]
    fn whiten_groups_rolls_back_cleanly_and_is_deterministic() {
        let y = vec![-1.0, 0.5, 1.5, -0.4];
        let target = ToggleFailTarget {
            inner: StrongHierTarget { y, sigma_y: 0.1 },
            fail: AtomicBool::new(false),
        };
        let mg = strong_hier_graph(4);
        let cfg = NutsConfig {
            max_tree_depth: 5,
            ..NutsConfig::default()
        };
        let make_states =
            |pulled: &StructuralPulledTarget<'_, ToggleFailTarget<StrongHierTarget>>| {
                let d = pulled.dim();
                let metric = LowRankDiagMetric::diagonal(&vec![1.0; d]);
                (0..2_u32)
                    .map(|k| {
                        let mut eval = CascadeTargetEval::new(pulled, None, &[]);
                        let mut st =
                            init_pooled_chain(&mut eval, d, k, 99 + u64::from(k), &cfg, &[])
                                .expect("init chain");
                        let _ = run_pooled_warmup_window(
                            &mut st,
                            &mut eval,
                            &metric,
                            0,
                            48,
                            0,
                            48,
                            0,
                            123 + u64::from(k),
                            &cfg,
                            |_, _| {},
                        );
                        st
                    })
                    .collect::<Vec<_>>()
            };

        let mut pulled = StructuralPulledTarget::from_model_graph(&target, &mg, false, true);
        let mut states = make_states(&pulled);
        let orig_thetas: Vec<Vec<f64>> = states.iter().map(|s| s.theta.clone()).collect();
        let budget = EvalBudget::new(10_000);

        // 1. Force non-finite evaluation during re-eval: must roll back cleanly without panic.
        target.fail.store(true, Ordering::Relaxed);
        assert_eq!(
            whiten_groups(&mut pulled, &mut states, &budget, 10_000, None, false),
            Vec::<usize>::new()
        );
        assert!(pulled.all_evidence_zero());
        for (st, orig) in states.iter().zip(&orig_thetas) {
            assert_eq!(&st.theta, orig);
        }

        // 2. Force budget exhaustion (stop = 1 for 2 chains): must also roll back cleanly.
        target.fail.store(false, Ordering::Relaxed);
        let tiny_budget = EvalBudget::new(1);
        assert_eq!(
            whiten_groups(&mut pulled, &mut states, &tiny_budget, 1, None, false),
            Vec::<usize>::new()
        );
        assert!(pulled.all_evidence_zero());
        for (st, orig) in states.iter().zip(&orig_thetas) {
            assert_eq!(&st.theta, orig);
        }

        // 3. With healthy evals & budget, serial and parallel calls must be bit-identical.
        let mut pulled_par = StructuralPulledTarget::from_model_graph(&target, &mg, false, true);
        let mut states_par = make_states(&pulled_par);
        let budget_s = EvalBudget::new(10_000);
        let budget_p = EvalBudget::new(10_000);
        let whitened_s = whiten_groups(&mut pulled, &mut states, &budget_s, 10_000, None, false);
        let whitened_p = whiten_groups(
            &mut pulled_par,
            &mut states_par,
            &budget_p,
            10_000,
            None,
            true,
        );
        assert_ne!(whitened_s, Vec::<usize>::new());
        assert_eq!(whitened_s, whitened_p);
        assert_eq!(whitened_s.len(), pulled.n_whitened_children());
        assert_eq!(pulled.evidence(), pulled_par.evidence());
        assert!(pulled.n_whitened_children() > 0);
        for (a, b) in states.iter().zip(&states_par) {
            assert_eq!(a.theta, b.theta);
            assert_eq!(a.lp, b.lp);
            assert_eq!(a.grad, b.grad);
        }
    }

    struct StrongHierTarget {
        y: Vec<f64>,
        sigma_y: f64,
    }

    impl Target for StrongHierTarget {
        fn dim(&self) -> usize {
            2 + self.y.len()
        }

        fn log_density(&self, u: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim()];
            self.log_density_grad(u, &mut g)
        }

        fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
            grad.fill(0.0);
            let mu = u[0];
            let phi = u[1];
            let inv_tau2 = (-2.0 * phi).exp();
            let inv_s2 = 1.0 / (self.sigma_y * self.sigma_y);
            // mu ~ N(0, 2^2), phi ~ N(0, 1)
            let mut lp = -0.125 * mu * mu - 0.5 * phi * phi;
            grad[0] = -0.25 * mu;
            grad[1] = -phi;
            for (j, &yj) in self.y.iter().enumerate() {
                let th = u[2 + j];
                let d_pr = th - mu;
                let d_lk = th - yj;
                lp += -0.5 * d_pr * d_pr * inv_tau2 - phi - 0.5 * d_lk * d_lk * inv_s2;
                grad[0] += d_pr * inv_tau2;
                grad[1] += d_pr * d_pr * inv_tau2 - 1.0;
                grad[2 + j] = -d_pr * inv_tau2 - d_lk * inv_s2;
            }
            lp
        }
    }

    fn strong_hier_graph(j_len: usize) -> ModelGraph {
        let mut g = FactorGraph::new();
        let blk = g
            .add_block("u", VarType::Continuous, &[2 + j_len], false)
            .unwrap();
        let mu = g.var(blk, 0);
        let phi = g.var(blk, 1);
        g.add_factor(
            "p_mu",
            FactorKind::Normal,
            &[mu.clone(), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
        g.add_factor("p_phi", FactorKind::StdNormal, core::slice::from_ref(&phi))
            .unwrap();
        for j in 0..j_len {
            let th = g.var(blk, 2 + j);
            g.add_factor(
                format!("p_th_{j}"),
                FactorKind::Normal,
                &[th, mu.clone(), phi.clone().exp()],
            )
            .unwrap();
        }
        ModelGraph::from_factor_graph("strong_hier", g)
    }

    fn split_rhat(chains: &[Vec<Vec<f64>>], coord: usize) -> f64 {
        let mut halves: Vec<Vec<f64>> = Vec::new();
        for ch in chains {
            let mid = ch.len() / 2;
            halves.push(ch[..mid].iter().map(|r| r[coord]).collect());
            halves.push(ch[mid..2 * mid].iter().map(|r| r[coord]).collect());
        }
        let m = halves.len() as f64;
        let n = halves[0].len() as f64;
        let means: Vec<f64> = halves.iter().map(|h| h.iter().sum::<f64>() / n).collect();
        let vars: Vec<f64> = halves
            .iter()
            .zip(&means)
            .map(|(h, &mean)| h.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0))
            .collect();
        let w = vars.iter().sum::<f64>() / m;
        let grand = means.iter().sum::<f64>() / m;
        let b = n * means.iter().map(|&x| (x - grand).powi(2)).sum::<f64>() / (m - 1.0);
        (((n - 1.0) / n) + b / (n * w.max(1e-30))).sqrt()
    }

    #[test]
    fn e2e_strong_hierarchical_funnel_whitening_accuracy_and_speedup() {
        let y = vec![-1.2, -0.7, -0.3, 0.1, 0.4, 0.8, 1.1, 1.6];
        let target = StrongHierTarget {
            y: y.clone(),
            sigma_y: 0.08,
        };
        let mg = strong_hier_graph(y.len());
        let base_cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 7,
            parallel_chains: false,
            enable_whitebox_schur: false,
            enable_compiled_density: false,
            enable_group_whitening: false,
            ..CascadeConfig::default()
        };
        let gw_cfg = CascadeConfig {
            enable_group_whitening: true,
            ..base_cfg.clone()
        };
        let out_base = run_cascade_with_model(&target, Some(&mg), &base_cfg);
        let out_gw = run_cascade_with_model(&target, Some(&mg), &gw_cfg);

        assert!(!out_base.abstained && !out_gw.abstained);
        assert_eq!(out_gw.diagnostics.whitebox_group_whitened, y.len());
        assert!(
            out_gw.diagnostics.sampling_evals * 2 < out_base.diagnostics.sampling_evals,
            "expected >2x sampling eval reduction: gw={} vs base={}",
            out_gw.diagnostics.sampling_evals,
            out_base.diagnostics.sampling_evals
        );
        // Verify posterior accuracy and convergence across all coordinates.
        for j in 0..target.dim() {
            let rhat = split_rhat(&out_gw.chains, j);
            assert!(rhat < 1.05, "coord {j} rhat={rhat}");
            let mean_gw: f64 =
                out_gw.chains.iter().flatten().map(|r| r[j]).sum::<f64>() / (4.0 * 250.0);
            let mean_base: f64 =
                out_base.chains.iter().flatten().map(|r| r[j]).sum::<f64>() / (4.0 * 250.0);
            assert!(
                (mean_gw - mean_base).abs() < 0.15,
                "coord {j}: mean_gw={mean_gw} vs mean_base={mean_base}"
            );
        }
    }

    struct CollinearTwoChildTarget {
        y: f64,
        sigma_y: f64,
    }

    impl Target for CollinearTwoChildTarget {
        fn dim(&self) -> usize {
            3
        }

        fn log_density(&self, u: &[f64]) -> f64 {
            let mut g = [0.0; 3];
            self.log_density_grad(u, &mut g)
        }

        fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
            let phi = u[0];
            let t1 = u[1];
            let t2 = u[2];
            let inv_tau2 = (-2.0 * phi).exp();
            let inv_s2 = 1.0 / (self.sigma_y * self.sigma_y);
            let r = t1 + t2 - self.y;
            let lp = -2.0 * phi * phi
                - 0.5 * (t1 * t1 + t2 * t2) * inv_tau2
                - 2.0 * phi
                - 0.5 * r * r * inv_s2;
            grad[0] = -4.0 * phi + (t1 * t1 + t2 * t2) * inv_tau2 - 2.0;
            grad[1] = -t1 * inv_tau2 - r * inv_s2;
            grad[2] = -t2 * inv_tau2 - r * inv_s2;
            lp
        }
    }

    #[test]
    fn e2e_collinear_two_child_regression_preserves_accuracy_and_stability() {
        let target = CollinearTwoChildTarget {
            y: 2.0,
            sigma_y: 0.10,
        };
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[3], false).unwrap();
        let phi = g.var(blk, 0);
        let t1 = g.var(blk, 1);
        let t2 = g.var(blk, 2);
        g.add_factor(
            "p_phi",
            FactorKind::Normal,
            &[phi.clone(), Expr::c(0.0), Expr::c(0.5)],
        )
        .unwrap();
        g.add_factor(
            "p_t1",
            FactorKind::Normal,
            &[t1, Expr::c(0.0), phi.clone().exp()],
        )
        .unwrap();
        g.add_factor("p_t2", FactorKind::Normal, &[t2, Expr::c(0.0), phi.exp()])
            .unwrap();
        let mg = ModelGraph::from_factor_graph("collinear_2child", g);

        let base_cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 600,
            seed: 11,
            parallel_chains: false,
            enable_whitebox_schur: false,
            enable_compiled_density: false,
            enable_group_whitening: false,
            ..CascadeConfig::default()
        };
        let gw_cfg = CascadeConfig {
            enable_group_whitening: true,
            ..base_cfg.clone()
        };
        let out_base = run_cascade_with_model(&target, Some(&mg), &base_cfg);
        let out = run_cascade_with_model(&target, Some(&mg), &gw_cfg);
        assert!(!out_base.abstained && !out.abstained);
        assert_eq!(out.diagnostics.n_divergent, 0);

        let all: Vec<&Vec<f64>> = out.chains.iter().flatten().collect();
        let sum_mean = all.iter().map(|r| r[1] + r[2]).sum::<f64>() / (all.len() as f64);
        let diff_mean = all.iter().map(|r| r[1] - r[2]).sum::<f64>() / (all.len() as f64);
        assert!((sum_mean - 2.0).abs() < 0.05, "sum_mean={sum_mean}");
        assert!(diff_mean.abs() < 0.25, "diff_mean={diff_mean}");
        for j in 0..3 {
            let rhat_gw = split_rhat(&out.chains, j);
            let rhat_base = split_rhat(&out_base.chains, j);
            assert!(
                rhat_gw < 1.05,
                "coord {j} rhat_gw={rhat_gw} (rhat_base={rhat_base}, gw={})",
                out.diagnostics.whitebox_group_whitened
            );
        }
        // Must not regress sampling evals relative to non-centered baseline.
        assert!(
            out.diagnostics.sampling_evals <= out_base.diagnostics.sampling_evals * 3 / 2,
            "collinear sampling eval regression: gw={} vs base={} (whitened={})",
            out.diagnostics.sampling_evals,
            out_base.diagnostics.sampling_evals,
            out.diagnostics.whitebox_group_whitened
        );
    }

    /// Regression test: when Stage-1 group whitening partially centers hierarchical children
    /// alongside tightly constrained global covariates (`sd ~ 0.03`, 30x narrower than whitened
    /// children), preserving non-child diagonal metric scales prevents the 120-step Stage-1
    /// re-equilibration window from hitting `max_tree_depth` and inflating warmup evals.
    #[test]
    fn group_whitening_preserves_anisotropic_global_scales_without_warmup_explosion() {
        struct AnisoHierTarget {
            n_global: usize,
            n_groups: usize,
            y: Vec<f64>,
            sigma_y: f64,
            global_sd: f64,
        }
        impl Target for AnisoHierTarget {
            fn dim(&self) -> usize {
                self.n_global + 1 + self.n_groups
            }
            fn log_density(&self, u: &[f64]) -> f64 {
                let mut g = vec![0.0; self.dim()];
                self.log_density_grad(u, &mut g)
            }
            fn log_density_grad(&self, u: &[f64], g: &mut [f64]) -> f64 {
                g.fill(0.0);
                let mut lp = 0.0;
                // Narrow global parameters: sd = global_sd (e.g. 0.03 -> var = 9e-4).
                let inv_gv = 1.0 / (self.global_sd * self.global_sd);
                for k in 0..self.n_global {
                    let target_k = 0.2 * ((k as f64) - 1.5);
                    let diff = u[k] - target_k;
                    lp -= 0.5 * diff * diff * inv_gv;
                    g[k] = -diff * inv_gv;
                }
                let phi_idx = self.n_global;
                let phi = u[phi_idx];
                lp -= 0.5 * phi * phi / (0.6 * 0.6);
                g[phi_idx] = -phi / (0.6 * 0.6);
                let inv_tau2 = (-2.0 * phi).exp();
                let inv_sy2 = 1.0 / (self.sigma_y * self.sigma_y);
                for j in 0..self.n_groups {
                    let c = self.n_global + 1 + j;
                    let th = u[c];
                    lp -= 0.5 * th * th * inv_tau2 + phi;
                    g[c] -= th * inv_tau2;
                    g[phi_idx] += th * th * inv_tau2 - 1.0;
                    let r = th - self.y[j];
                    lp -= 0.5 * r * r * inv_sy2;
                    g[c] -= r * inv_sy2;
                }
                lp
            }
        }

        let n_global = 6;
        let n_groups = 16;
        let y: Vec<f64> = (0..n_groups)
            .map(|j| 0.35 + 0.5 * ((j as f64 + 0.5) * 0.7).sin())
            .collect();
        let target = AnisoHierTarget {
            n_global,
            n_groups,
            y,
            sigma_y: 0.12,
            global_sd: 0.03,
        };
        let mut fg = FactorGraph::new();
        let d = target.dim();
        let blk = fg.add_block("u", VarType::Continuous, &[d], false).unwrap();
        let phi = fg.var(blk, n_global);
        fg.add_factor(
            "p_phi",
            FactorKind::Normal,
            &[phi.clone(), Expr::c(0.0), Expr::c(0.6)],
        )
        .unwrap();
        for j in 0..n_groups {
            let th = fg.var(blk, n_global + 1 + j);
            fg.add_factor(
                format!("p_th_{j}"),
                FactorKind::Normal,
                &[th, Expr::c(0.0), phi.clone().exp()],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("aniso_hier_gw", fg);

        let base_cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 19,
            parallel_chains: false,
            enable_whitebox_schur: false,
            enable_compiled_density: false,
            enable_group_whitening: false,
            ..CascadeConfig::default()
        };
        let gw_cfg = CascadeConfig {
            enable_group_whitening: true,
            ..base_cfg.clone()
        };
        let out_base = run_cascade_with_model(&target, Some(&mg), &base_cfg);
        let out_gw = run_cascade_with_model(&target, Some(&mg), &gw_cfg);
        assert!(!out_base.abstained && !out_gw.abstained);
        assert_eq!(out_gw.diagnostics.n_divergent, 0);
        assert!(
            out_gw.diagnostics.whitebox_group_whitened >= n_groups / 2,
            "expected group whitening to activate, got {}",
            out_gw.diagnostics.whitebox_group_whitened
        );
        // Before preserving non-child diagonal scales, resetting the 6 narrow global coordinates
        // (sd=0.03) to 1.0 caused the 120-step Stage-1 re-equilibration window to burn ~45k extra
        // warmup evals (>2.2x baseline warmup). With preserved scales, warmup must stay compact.
        assert!(
            out_gw.diagnostics.warmup_evals <= out_base.diagnostics.warmup_evals * 4 / 3 + 12_000,
            "anisotropic group whitening warmup explosion: gw={} vs base={}",
            out_gw.diagnostics.warmup_evals,
            out_base.diagnostics.warmup_evals
        );
        for k in 0..n_global {
            let rhat = split_rhat(&out_gw.chains, k);
            assert!(rhat < 1.05, "global coord {k} rhat={rhat}");
        }
    }

    #[test]
    fn select_child_evidence_parallel_is_bit_identical_to_serial() {
        let mut rng = sampling::stream(1337, PhaseDomain::Pilot, 0, StreamTag::Coupled, 7);
        let m = 32_usize;
        let n = 64_usize;
        let mut train_obs: Vec<Vec<[f64; 3]>> = (0..m).map(|_| Vec::with_capacity(n)).collect();
        let mut test_obs: Vec<Vec<[f64; 3]>> = (0..m).map(|_| Vec::with_capacity(n)).collect();

        for j in 0..m {
            let is_strong = j % 2 == 0;
            let h = -1.5 + 0.1 * (j as f64);
            let info = 80.0 + 4.0 * (j as f64);
            for _ in 0..n {
                let mu = 0.2 * std_normal(&mut rng);
                let phi = -0.2 + 0.6 * std_normal(&mut rng);
                if is_strong {
                    let ev = ChildEvidence {
                        information: info,
                        center: h,
                    };
                    let (mid, ls, _, _) = evidence_params(phi, mu, ev);
                    train_obs[j].push([mid + ls.exp() * std_normal(&mut rng), mu, phi]);
                    test_obs[j].push([mid + ls.exp() * std_normal(&mut rng), mu, phi]);
                } else {
                    train_obs[j].push([mu + phi.exp() * std_normal(&mut rng), mu, phi]);
                    test_obs[j].push([mu + phi.exp() * std_normal(&mut rng), mu, phi]);
                }
            }
        }

        let par_res = select_child_evidence(&train_obs, &test_obs).expect("par accepted");
        let ser_res =
            crate::par::with_serial_execution(|| select_child_evidence(&train_obs, &test_obs))
                .expect("ser accepted");
        assert_eq!(par_res.len(), ser_res.len());
        for (j, (p, s)) in par_res.iter().zip(&ser_res).enumerate() {
            assert_eq!(
                p.information.to_bits(),
                s.information.to_bits(),
                "child {j} information bits diverged"
            );
            assert_eq!(
                p.center.to_bits(),
                s.center.to_bits(),
                "child {j} center bits diverged"
            );
        }

        // Non-finite test observation on a child with active candidate must still return None.
        let mut bad_test = test_obs.clone();
        bad_test[0][0][0] = f64::NAN;
        assert!(select_child_evidence(&train_obs, &bad_test).is_none());
        assert!(
            crate::par::with_serial_execution(|| select_child_evidence(&train_obs, &bad_test))
                .is_none()
        );
    }
}

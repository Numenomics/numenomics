mod warmup_and_basins;

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::nuts::{
    LowRankDiagMetric, NutsConfig, PooledChainState, fit_fisher_diagonal_from_history,
    init_pooled_chain_with_metric, run_pooled_warmup_window_stats_until,
};
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator};
use numenomics_core::rng::PhaseDomain;
use numenomics_kernels::v06_schedule::{
    v06_early_warmup_exit, v06_production_max_tree_depth, v06_walnuts_smooth_disable,
    v06_warmup_stage_end,
};

use super::eval::*;
use super::metric::*;
use super::sampling::{BasinWeighPlan, basins_to_weigh};
use super::transforms::*;
use super::windows::*;
use super::*;
use crate::cascade::engine::coordinate_symmetry::CoordinateSymmetry;
use crate::cascade::engine::fisher_damping::{
    FisherDampingConfig, fit_whitened_fisher_damped_metric,
};
use crate::cascade::engine::scout::{DiscoveredBasin, ascends_into_basin, reaches_a_mode};
use crate::cascade::engine::subspace_funnel::{FunnelBlock, SubspaceFunnel};
use crate::cascade::engine::{CascadeConfig, MAX_DENSE_TRANSPORT_DIM};
use crate::cascade::plan::{BudgetedTarget, EvalBudget, Stopwatch};
use crate::sampling::{self, StreamTag};
use crate::target::Target;

#[test]
fn one_scouted_basin_is_trusted_only_if_it_has_a_mode() {
    let basin = |converged| DiscoveredBasin {
        mode: vec![0.0],
        diag_scale: vec![1.0],
        mode_lp: 0.0,
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged,
        local_chol: None,
    };
    let n = |kept: &[bool], pruned: &[bool], reaches: bool| {
        let make = |flags: &[bool]| flags.iter().map(|c| basin(*c)).collect::<Vec<_>>();
        basins_to_weigh(&make(kept), &make(pruned), |_| reaches, |_, _| false).explore_len()
    };
    assert_eq!(n(&[true], &[], false), 0);
    assert_eq!(n(&[true], &[false, false], false), 0, "stalls in the tail");
    assert_eq!(n(&[false], &[false, false], false), 1, "no mode in reach");
    assert_eq!(
        n(&[false], &[false, false], true),
        0,
        "ran out of evaluations"
    );
    assert_eq!(n(&[true], &[true], true), 2);
    assert_eq!(n(&[true, false], &[false], true), 2);
    assert_eq!(n(&[], &[], true), 0);
}

#[test]
fn a_stalled_ascent_reaches_a_mode_but_a_funnel_has_none() {
    let at = |mode: Vec<f64>, diag_scale: Vec<f64>| DiscoveredBasin {
        mode,
        diag_scale,
        mode_lp: 0.0,
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged: false,
        local_chol: None,
    };
    let steep = crate::target::FnTarget::new(
        2,
        |x: &[f64]| -0.5 * ((x[0] / 1e-3).powi(2) + x[1].powi(2)),
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0] / 1e-6;
            g[1] = -x[1];
            -0.5 * ((x[0] / 1e-3).powi(2) + x[1].powi(2))
        },
    );
    assert!(reaches_a_mode(
        &steep,
        &at(vec![2e-3, 1.5], vec![1e-3, 1.0])
    ));

    // `v ~ N(0, 3^2)`, `x_i ~ N(0, e^v)`, whose density has no bound in many dimensions.
    let funnel = |x: &[f64], g: &mut [f64]| {
        let (v, xs) = (x[0], &x[1..]);
        let ss: f64 = xs.iter().map(|x| x * x).sum();
        let (p, n) = ((-v).exp(), xs.len() as f64);
        g[0] = -v / 9.0 - 0.5 * n + 0.5 * p * ss;
        for (g, x) in g[1..].iter_mut().zip(xs) {
            *g = -p * x;
        }
        -v * v / 18.0 - 0.5 * n * v - 0.5 * p * ss
    };
    let funnel =
        crate::target::FnTarget::new(10, move |x: &[f64]| funnel(x, &mut [0.0; 10]), funnel);
    let mut mode = vec![0.5; 10];
    mode[0] = 0.0;
    assert!(!reaches_a_mode(&funnel, &at(mode, vec![1.0; 10])));
}

struct IsoGauss2;
impl Target for IsoGauss2 {
    fn dim(&self) -> usize {
        2
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        -0.5 * (x[0] * x[0] + x[1] * x[1])
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad[0] = -x[0];
        grad[1] = -x[1];
        self.log_density(x)
    }
}

#[test]
fn mapping_chains_into_a_funnel_is_all_or_nothing() {
    let target = IsoGauss2;
    let orig_thetas = [vec![1.0, -2.0], vec![-0.5, 3.0], vec![2.5, 0.25]];
    let cfg = NutsConfig::default();
    let init_budget = EvalBudget::new(u64::MAX);
    let mut states: Vec<PooledChainState> = orig_thetas
        .iter()
        .enumerate()
        .map(|(k, q)| {
            let guard = BudgetedTarget::new(&target, &init_budget, u64::MAX, u64::MAX, None);
            let mut eval = CascadeTargetEval::new(&guard, None, &[]);
            numenomics_algo::nuts::init_pooled_chain(
                &mut eval,
                2,
                k as u32,
                42 + k as u64,
                &cfg,
                &[q.as_slice()],
            )
            .expect("init ok")
        })
        .collect();
    let before: Vec<(Vec<f64>, f64, Vec<f64>)> = states
        .iter()
        .map(|s| (s.theta.clone(), s.lp, s.grad.clone()))
        .collect();

    // Budget allows only 1 of 3 chains to remap; transaction MUST roll back completely.
    let budget = EvalBudget::new(1);
    let ok = map_chains_into_funnels(
        &target,
        None,
        &two_funnels(),
        0,
        &mut states,
        &budget,
        1,
        None,
        false,
    );
    assert!(!ok);
    for (st, (orig_t, orig_lp, orig_g)) in states.iter().zip(before.iter()) {
        assert_eq!(&st.theta, orig_t);
        assert_eq!(st.lp, *orig_lp);
        assert_eq!(&st.grad, orig_g);
    }
}

/// Refused evaluations look like divergences, but say nothing about the step size.
#[test]
fn a_refresh_without_evaluations_keeps_the_step_size() {
    let target = IsoGauss2;
    let cfg = NutsConfig::default();
    let mut eval = CascadeTargetEval::new(&target, None, &[]);
    let state =
        numenomics_algo::nuts::init_pooled_chain(&mut eval, 2, 0, 42, &cfg, &[&[0.5, -0.5]])
            .expect("init ok");
    let before = state.eps;
    let mut states = [state];
    for left in 0..2 {
        refresh_steps_across_chains(
            &target,
            None,
            &[],
            &mut states,
            &LowRankDiagMetric::diagonal(&[1.0, 1.0]),
            1.0,
            true,
            7,
            1,
            &cfg,
            &EvalBudget::new(left),
            left,
            None,
            false,
        );
        assert!((states[0].eps / before - 1.0).abs() < 1e-12);
    }
}

fn two_funnels() -> [SubspaceFunnel; 2] {
    let block = FunnelBlock {
        driver: vec![0.6, 0.8],
        slope: 0.7,
        intercept: 0.2,
        children: vec![vec![-0.8, 0.6]],
    };
    [
        SubspaceFunnel::new(vec![0.5, -1.0], vec![2.0, 0.0, 0.3, 0.7], block.clone()),
        SubspaceFunnel::new(vec![-0.2, 0.1], vec![0.4, 0.0, -0.6, 1.5], block),
    ]
    .map(|f| f.expect("orthonormal"))
}

#[test]
fn composed_funnels_give_the_density_and_gradient_of_the_composition() {
    let target = IsoGauss2;
    let funnels = two_funnels();
    let w = [0.3, -0.9];
    let (mut mid, mut z) = (vec![0.0; 2], vec![0.0; 2]);
    let log_det = funnels[1].forward_into(&w, &mut mid) + funnels[0].forward_into(&mid, &mut z);

    let mut eval = CascadeTargetEval::new(&target, None, &funnels);
    let mut grad = [0.0; 2];
    let value = |out| match out {
        Ok(EvalOutcome::Finite(v)) => v,
        other => panic!("{other:?}"),
    };
    let lp = value(eval.log_density_grad(&w, &mut grad));
    assert!((lp - (target.log_density(&z) + log_det)).abs() < 1e-12);
    for j in 0..2 {
        let h = 1e-6;
        let mut at = |sign: f64| {
            let mut w = w;
            w[j] += sign * h;
            value(eval.log_density(&w))
        };
        let numeric = (at(1.0) - at(-1.0)) / (2.0 * h);
        assert!((grad[j] - numeric).abs() < 1e-7, "{} vs {numeric}", grad[j]);
    }
}

#[test]
fn one_stray_divergence_does_not_call_for_the_rough_policy() {
    let stats = [(60, 900); 4];
    assert!(!divergences_escalate(0, &stats));
    assert!(!divergences_escalate(1, &stats));
    assert!(!divergences_escalate(2, &stats));
    assert!(divergences_escalate(3, &stats));
    assert!(divergences_escalate(1, &[(25, 300); 4]));
    assert!(divergences_escalate(u64::MAX, &stats));
}

#[test]
fn stage1_or_stage2_divergences_guard_early_exit_and_smooth_disable() {
    // A late Stage-1 divergence must block smooth early-warmup exit even if the short
    // Stage-2 probe window happens to see zero divergences.
    assert_eq!(
        v06_early_warmup_exit(1, 1, 1, 1, 1, early_exit_divergence_count(0, 0)),
        1
    );
    assert_eq!(
        v06_early_warmup_exit(1, 1, 1, 1, 1, early_exit_divergence_count(1, 0)),
        0
    );
    assert_eq!(
        v06_early_warmup_exit(1, 1, 1, 1, 1, early_exit_divergence_count(0, 1)),
        0
    );
    assert_eq!(early_exit_divergence_count(u64::MAX, 5), u32::MAX);

    // 1-2 post-midpoint Stage-2 divergences stay below the heavy escalation threshold (`3`),
    // yet must still prevent `smooth_disable` so the light `cap = 3` WALNUTS safety net stays
    // active even if Stage 3 happens to see zero divergences.
    assert_eq!(
        v06_walnuts_smooth_disable(0, 0, smooth_disable_divergence_count(0, 0), 0, 1),
        1
    );
    assert_eq!(
        v06_walnuts_smooth_disable(0, 0, smooth_disable_divergence_count(2, 0), 0, 1),
        0
    );
    assert_eq!(
        v06_walnuts_smooth_disable(0, 0, smooth_disable_divergence_count(0, 1), 0, 1),
        0
    );
    assert_eq!(smooth_disable_divergence_count(u64::MAX, 3), u32::MAX);

    // Unimodal basin-screened runs retain full 640-step Stage 1/2/3 lengths (160/240/160).
    let n_uni = uncapped_warmup_steps(false) as u32;
    assert_eq!(n_uni, 640);
    assert_eq!(v06_warmup_stage_end(n_uni, 0), 80);
    assert_eq!(
        v06_warmup_stage_end(n_uni, 1) - v06_warmup_stage_end(n_uni, 0),
        160
    );
    assert_eq!(
        v06_warmup_stage_end(n_uni, 2) - v06_warmup_stage_end(n_uni, 1),
        240
    );
    assert_eq!(
        v06_warmup_stage_end(n_uni, 3) - v06_warmup_stage_end(n_uni, 2),
        160
    );
    assert_eq!(uncapped_warmup_steps(true), 768);
}

#[test]
fn metric_is_stable_detects_off_diagonal_sign_flip() {
    let pos = LowRankDiagMetric::from_dense_cholesky(
        &[1.0, 1.0],
        &[1.0, 0.0, 0.99, (1.0_f64 - 0.99 * 0.99).sqrt()],
    );
    let neg = LowRankDiagMetric::from_dense_cholesky(
        &[1.0, 1.0],
        &[1.0, 0.0, -0.99, (1.0_f64 - 0.99 * 0.99).sqrt()],
    );
    assert!(metric_is_stable(&pos, &pos));
    assert!(!metric_is_stable(&pos, &neg));
}

#[test]
fn symmetrize_metric_preserves_plate_shared_gt_200d_and_exact_g_invariance() {
    // 1-hidden-layer tanh BNN: H = 8, d_in = 26 => m = 28, d = 8 * 28 + 1 = 225 > 200.
    let h = 8_usize;
    let d_in = 26_usize;
    let n_w1 = h * d_in;
    let d = n_w1 + 2 * h + 1;
    let mut rng = sampling::stream(77, PhaseDomain::Pilot, 0, StreamTag::Fit, 1);
    let data: Vec<(Vec<f64>, f64)> = (0..12)
        .map(|_| {
            let x: Vec<f64> = (0..d_in).map(|_| rng.normal_f64()).collect();
            (x, rng.normal_f64())
        })
        .collect();
    let eval_bnn = |u: &[f64], g: &mut [f64], break_unit0: bool| -> f64 {
        let mut lp = -0.5 * u.iter().map(|v| v * v).sum::<f64>();
        for (gi, &ui) in g.iter_mut().zip(u) {
            *gi = -ui;
        }
        if break_unit0 {
            // Asymmetric bias shift on unit 0 only.
            lp += 0.9 * u[n_w1];
            g[n_w1] += 0.9;
        }
        for (x, y) in &data {
            let mut pred = u[n_w1 + 2 * h];
            let mut acts = [0.0_f64; 8];
            for k in 0..h {
                let mut pre = u[n_w1 + k];
                let base = k * d_in;
                for j in 0..d_in {
                    pre += x[j] * u[base + j];
                }
                let a = pre.tanh();
                acts[k] = a;
                pred += a * u[n_w1 + h + k];
            }
            let r = y - pred;
            lp -= 0.5 * r * r;
            g[n_w1 + 2 * h] += r;
            for k in 0..h {
                let a = acts[k];
                g[n_w1 + h + k] += r * a;
                let back = r * u[n_w1 + h + k] * (1.0 - a * a);
                g[n_w1 + k] += back;
                let base = k * d_in;
                for j in 0..d_in {
                    g[base + j] += back * x[j];
                }
            }
        }
        lp
    };

    let sym = CoordinateSymmetry::find(d, &[], |u, g| eval_bnn(u, g, false), &mut rng)
        .expect("S_8 ⋉ (Z/2)^8 symmetry");
    let blocks = crate::cascade::engine::select_symmetry_plate_blocks(&sym, d)
        .expect("plate blocks from S_8 ⋉ (Z/2)^8");
    assert_eq!(blocks.len(), h);
    assert!(blocks.iter().all(|b| b.len() == d_in + 2));

    // Build a non-invariant PlateShared metric (different diagonal scales across units
    // plus strong off-diagonal correlation inside the shared block).
    let m = d_in + 2;
    let mut corr = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            corr[i * m + j] = 0.7_f64.powi((i as i32 - j as i32).abs());
        }
    }
    numenomics_ir::linalg::cholesky_f64(&mut corr, m).expect("spd corr");
    let diag: Vec<f64> = (0..d).map(|i| 0.5 + 0.1 * ((i % 13) as f64)).collect();
    let plate_metric = LowRankDiagMetric::from_plate_shared_blocks(&diag, blocks.clone(), &corr);
    assert!(plate_metric.has_plate());

    // `symmetrize_metric` MUST preserve `PlateShared` even though `d = 225 > MAX_DENSE_SPD_DIM`.
    let sym_metric = symmetrize_metric(plate_metric, &sym, true, Some(&blocks));
    assert!(
        sym_metric.has_plate(),
        "symmetrize_metric must preserve PlateShared for d={d} > MAX_DENSE_SPD_DIM"
    );
    assert!(!sym_metric.is_diagonal());

    // Verify exact G-invariance: for every symmetry move `g` found by aligning random points,
    // `g (M (g^{-1} v)) == M v` (equivalently `P M P^T == M`).
    let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    let mut mv = vec![0.0_f64; d];
    sym_metric.apply_inv_mass(&v, &mut mv);
    let mut tmp = vec![0.0_f64; d];
    for trial in 0..8 {
        let mut x = vec![0.0_f64; d];
        for (k, val) in x.iter_mut().enumerate() {
            *val = ((k + 1 + trial * 7) as f64).sin();
        }
        let target_ref: Vec<f64> = x.iter().rev().copied().collect();
        if let Some(g) = sym.align(&x, &target_ref) {
            let g_inv = g.inverse();
            let v_rot = g_inv.apply(&v);
            sym_metric.apply_inv_mass(&v_rot, &mut tmp);
            let conj_mv = g.apply(&tmp);
            let max_err = conj_mv
                .iter()
                .zip(&mv)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-11,
                "PlateShared metric violates exact G-invariance: max_err={max_err:.3e}"
            );
        }
        v[trial % d] += 0.3;
        sym_metric.apply_inv_mass(&v, &mut mv);
    }

    // Broken symmetry on unit 0: unit 0 must NOT be included in the symmetric plate blocks.
    let broken_sym = CoordinateSymmetry::find(d, &[], |u, g| eval_bnn(u, g, true), &mut rng);
    if let Some(bsym) = broken_sym
        && let Some(bblocks) = crate::cascade::engine::select_symmetry_plate_blocks(&bsym, d)
    {
        assert!(
            bblocks.len() < h,
            "broken unit 0 must not be grouped with symmetric units"
        );
        assert!(
            bblocks.iter().all(|blk| !blk.contains(&n_w1)),
            "asymmetric unit 0 bias index {n_w1} must not appear in plate blocks"
        );
    }
}

#[test]
fn high_d_production_depth_gate_preserves_low_d_and_protects_poor_mixing() {
    // Low/medium-D targets (d <= 200) ALWAYS retain full max_tree_depth = 10.
    for d in [1_u32, 10, 100, 188, 200] {
        assert_eq!(v06_production_max_tree_depth(d, 1, 1, 1, 1, 0, 0), 10);
    }
    // Unsaturated high-D targets (e.g. horseshoe_sparse d=244, g/draw ~ 20) stay at 10.
    assert_eq!(v06_production_max_tree_depth(244, 0, 1, 1, 1, 0, 0), 10);
    // Clean, saturated high-D targets (e.g. digits_bnn d=612 WB) cap at 7 when Stage 3
    // mixing is tight and balanced, or 8 when Stage-3 ESS/balance is borderline.
    assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 1, 0, 0), 7);
    assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 0, 0, 0), 8);
    assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 1, 0, 1), 8);
    // Hard/slow-mixing or rough high-D targets (e.g. poorly-mixed seeds or BB) keep 10.
    assert_eq!(v06_production_max_tree_depth(259, 1, 0, 1, 1, 0, 0), 10);
    assert_eq!(v06_production_max_tree_depth(612, 1, 1, 0, 1, 0, 0), 10);
    assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 1, 1, 0), 10);

    // Verify `measure_stage2_mixing` and `measure_window_lp_mixing` distinguish clean
    // mixing from stuck chains directly via real warmup transitions.
    struct ShiftedIsoGauss2 {
        shift: f64,
    }
    impl Target for ShiftedIsoGauss2 {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let dx0 = x[0] - self.shift;
            self.shift - 0.5 * (dx0 * dx0 + x[1] * x[1])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let dx0 = x[0] - self.shift;
            grad[0] = -dx0;
            grad[1] = -x[1];
            self.shift - 0.5 * (dx0 * dx0 + x[1] * x[1])
        }
    }

    let make_state = |chain_id: u32, shift: f64| -> PooledChainState {
        let target = ShiftedIsoGauss2 { shift };
        let cfg = NutsConfig::default();
        let metric = LowRankDiagMetric::diagonal(&[1.0, 1.0]);
        let mut eval = CascadeTargetEval::new(&target, None, &[]);
        let mut st = numenomics_algo::nuts::init_pooled_chain(
            &mut eval,
            2,
            chain_id,
            100 + u64::from(chain_id),
            &cfg,
            &[&[shift + 0.1, -0.1]],
        )
        .expect("init");
        numenomics_algo::nuts::run_pooled_warmup_window(
            &mut st,
            &mut eval,
            &metric,
            0,
            160,
            0,
            160,
            0,
            777 + u64::from(chain_id),
            &cfg,
            |_, _| {},
        )
        .expect("warmup window");
        st
    };

    let clean_states: Vec<PooledChainState> = (0..4).map(|k| make_state(k, 0.0)).collect();
    let m_clean = measure_stage2_mixing(&clean_states, None).expect("clean stats");
    assert!(m_clean.lp_rhat <= 1.05, "clean lp_rhat={}", m_clean.lp_rhat);
    assert!(
        m_clean.lp_ess >= 0.20 * (m_clean.n_lp_total as f64),
        "clean lp_ess={}",
        m_clean.lp_ess
    );
    assert!(
        m_clean.med_rhat <= 1.05,
        "clean med_rhat={}",
        m_clean.med_rhat
    );
    let (s3_rh, s3_ess, n_lp) = measure_window_lp_mixing(&clean_states).expect("clean s3 lp stats");
    assert!(s3_rh <= 1.05 && s3_ess >= 0.12 * (n_lp as f64));

    // Disjoint/stuck chains (shifted by 0, 5, 10, 15) must be flagged unclean.
    let stuck_states: Vec<PooledChainState> =
        (0..4).map(|k| make_state(k, 5.0 * (k as f64))).collect();
    let m_stuck = measure_stage2_mixing(&stuck_states, None).expect("stuck stats");
    assert!(
        m_stuck.lp_rhat > 1.2 || m_stuck.med_rhat > 1.2,
        "stuck chains must fail mixing check: {m_stuck:?}"
    );
}

#[test]
fn dim_above_dense_transport_cap_skips_all_three_transports_with_zero_evals() {
    // D = 513 (> MAX_DENSE_TRANSPORT_DIM = 512) funnel target: all three O(D^3) dense
    // transports (`NeckPencil`, `ChildFunnels`, `SubspaceFunnel`) must skip immediately
    // with zero Hessian / target evaluations.
    const D: usize = MAX_DENSE_TRANSPORT_DIM + 1;

    struct Funnel513 {
        evals: AtomicU64,
    }
    impl Target for Funnel513 {
        fn dim(&self) -> usize {
            D
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            let v = x[0];
            let inv_var = (-v).exp();
            let mut lp = -0.5 * v * v / 9.0 - 0.5 * ((D - 1) as f64) * v;
            for &xi in &x[1..] {
                lp -= 0.5 * xi * xi * inv_var;
            }
            lp
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            let v = x[0];
            let inv_var = (-v).exp();
            let mut sum_sq = 0.0;
            for i in 1..D {
                let xi = x[i];
                sum_sq += xi * xi;
                grad[i] = -xi * inv_var;
            }
            grad[0] = -v / 9.0 - 0.5 * ((D - 1) as f64) + 0.5 * sum_sq * inv_var;
            -0.5 * v * v / 9.0 - 0.5 * ((D - 1) as f64) * v - 0.5 * sum_sq * inv_var
        }
    }

    let target = Funnel513 {
        evals: AtomicU64::new(0),
    };
    let cfg = NutsConfig {
        max_tree_depth: 3,
        ..NutsConfig::default()
    };
    let mut metric = LowRankDiagMetric::diagonal(&vec![1.0; D]);
    let mut states: Vec<PooledChainState> = (0..2)
        .map(|k| {
            let mut eval = CascadeTargetEval::new(&target, None, &[]);
            let init = vec![0.2 * (k as f64); D];
            let mut st = numenomics_algo::nuts::init_pooled_chain(
                &mut eval,
                D,
                k,
                100 + u64::from(k),
                &cfg,
                &[init.as_slice()],
            )
            .expect("init 513D chain");
            numenomics_algo::nuts::run_pooled_warmup_window(
                &mut st,
                &mut eval,
                &metric,
                0,
                8,
                0,
                8,
                0,
                200 + u64::from(k),
                &cfg,
                |_, _| {},
            )
            .expect("warmup 513D chain");
            st
        })
        .collect();

    // 1. `SubspaceFunnel::fit_with_deadline` skips immediately with empty output.
    let histories: Vec<_> = states
        .iter()
        .map(PooledChainState::adapter_histories)
        .collect();
    assert_eq!(SubspaceFunnel::fit_with_deadline(&histories, None).len(), 0);

    // Reset counter and budget so any dense-transport probe shows up immediately.
    target.evals.store(0, Ordering::Relaxed);
    let budget = EvalBudget::new(u64::MAX);
    let mut cond_gaussian: Option<ConditionalTransport> = None;

    // 2. `try_install_neck_pencil` skips with 0 evals even with uncapped budget.
    let (np_res, np_diag) = try_install_neck_pencil(
        &target,
        &mut cond_gaussian,
        &[],
        &mut states,
        &mut metric,
        u64::MAX,
        1e-6,
        8,
        42,
        0,
        &cfg,
        &budget,
        u64::MAX,
        u64::MAX,
        None,
        false,
        true,
    );
    assert!(np_res.is_none());
    assert_eq!(np_diag.probes_used, 0);
    assert_eq!(np_diag.reject_reason.as_deref(), Some("pre-gate skipped"));
    assert_eq!(budget.used(), 0);
    assert_eq!(target.evals.load(Ordering::Relaxed), 0);

    // 3. `install_child_funnels` skips before `fit_evals` and `tried_initial_fit`, 0 evals.
    let mut tried_initial_fit = false;
    let cf_res = install_child_funnels(
        &target,
        &mut cond_gaussian,
        &mut states,
        &mut metric,
        8,
        42,
        0,
        u64::MAX,
        1e-6,
        &cfg,
        &budget,
        u64::MAX,
        u64::MAX,
        None,
        false,
        &mut tried_initial_fit,
    );
    assert!(cf_res.is_none());
    assert!(!tried_initial_fit);
    assert_eq!(budget.used(), 0);
    assert_eq!(target.evals.load(Ordering::Relaxed), 0);
}

#[test]
fn stage1_smooth_defer_and_stage2_fallback_guardrail_unit_and_end_to_end() {
    // 1. Pure unit checks of the Stage-1 smooth defer gate and Stage-2 mandatory guardrail.
    assert!(stage1_defers_heavy_funnel_probes(160, 0, 12.0));
    assert!(stage1_defers_heavy_funnel_probes(160, 0, 48.0));
    assert!(!stage1_defers_heavy_funnel_probes(160, 0, 48.01));
    assert!(!stage1_defers_heavy_funnel_probes(160, 1, 10.0));
    assert!(!stage1_defers_heavy_funnel_probes(0, 0, 0.0));

    // When Stage 1 deferred `ChildFunnels` (`deferred = true, tried = false`):
    // - Smooth Stage 2 (`s2_divs == 0 && s2_cost <= 32.0`) skips `ChildFunnels`.
    assert!(!stage2_should_search_children(0, false, true, 0, 16.0));
    assert!(!stage2_should_search_children(0, false, true, 0, 32.0));
    // - Rough OR high-cost Stage 2 MUST retry `ChildFunnels`!
    assert!(stage2_should_search_children(0, false, true, 1, 12.0));
    assert!(stage2_should_search_children(0, false, true, 0, 32.01));
    // - White-box funnel edges suppress black-box search unconditionally.
    assert!(!stage2_should_search_children(4, false, true, 5, 100.0));

    // 2. End-to-end trace verification on a 70D smooth Gaussian: Stage 1 defers heavy probes
    // (`deferred_smooth == true`, `evals == 0`) and neither `stage1_neck_pencil` nor
    // `stage2_neck_pencil` fires.
    use crate::cascade::engine::trace::{Trace, TraceSink};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct VecTraceSink(Arc<Mutex<Vec<(String, serde_json::Value)>>>);
    impl TraceSink for VecTraceSink {
        fn event(&self, name: &str, data: serde_json::Value) {
            self.0.lock().unwrap().push((name.to_owned(), data));
        }
        fn history(&self, _stage: &str, _chain: usize, _p: &[Vec<f64>], _g: &[Vec<f64>]) {}
    }
    impl VecTraceSink {
        fn snapshot(&self) -> Vec<(String, serde_json::Value)> {
            self.0.lock().unwrap().clone()
        }
    }

    struct IsoGauss(usize);
    impl Target for IsoGauss {
        fn dim(&self) -> usize {
            self.0
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mut lp = 0.0;
            for (xi, gi) in x.iter().zip(grad.iter_mut()) {
                lp -= 0.5 * xi * xi;
                *gi = -xi;
            }
            lp
        }
    }

    let sink_smooth = VecTraceSink::default();
    let cfg_smooth = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 40,
        seed: 77,
        parallel_chains: false,
        enable_symmetry: false,
        trace: Some(Trace::new(sink_smooth.clone())),
        ..CascadeConfig::default()
    };
    let budget_smooth = EvalBudget::new(u64::MAX);
    let clock_smooth = Stopwatch::start();
    let diag_smooth = CascadeDiagnostics {
        dim: 70,
        ..CascadeDiagnostics::default()
    };
    let out_smooth = run_adaptive_walnuts(
        &IsoGauss(70),
        &cfg_smooth,
        &[],
        &budget_smooth,
        clock_smooth,
        None,
        None,
        u64::MAX,
        diag_smooth,
    );
    assert!(out_smooth.abstain_reason.is_none());
    let events_smooth = sink_smooth.snapshot();
    let (_, s1_uf_data) = events_smooth
        .iter()
        .find(|(k, _)| k == "stage1_undo_funnels")
        .expect("stage1_undo_funnels trace event expected");
    assert_eq!(
        s1_uf_data
            .get("deferred_smooth")
            .and_then(serde_json::Value::as_bool),
        Some(true),
        "smooth 70D target must defer Stage-1 heavy funnel probes: {s1_uf_data:?}"
    );
    assert_eq!(
        s1_uf_data.get("evals").and_then(serde_json::Value::as_u64),
        Some(0),
        "deferred Stage-1 undo_funnels must spend 0 evals: {s1_uf_data:?}"
    );
    assert!(
        !events_smooth.iter().any(|(k, _)| k == "stage1_neck_pencil"),
        "smooth Stage 1 must defer stage1_neck_pencil"
    );
    assert!(
        !events_smooth.iter().any(|(k, _)| k == "stage2_neck_pencil"),
        "smooth Stage 2 must not run stage2_neck_pencil"
    );

    // 3. End-to-end Stage-1 smooth -> Stage-2 rough funnel guardrail test (d = 70):
    // A 70D target that behaves smoothly in the wide mouth (Stage 1) and turns stiff with
    // divergences / elevated tree cost in Stage 2 (triggered once total evals pass Stage 1
    // so Stage 1 stays smooth with 0 divs and low cost while Stage 2 trips `s2_divs_pre > 0 ||
    // s2_cost_pre > 32.0`). Both `stage2_undo_funnels` AND `stage2_neck_pencil` MUST fire!
    struct DelayedRoughTarget {
        d: usize,
        evals: AtomicU64,
        trigger_after: u64,
    }
    impl Target for DelayedRoughTarget {
        fn dim(&self) -> usize {
            self.d
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.d];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let n = self.evals.fetch_add(1, Ordering::Relaxed);
            let mut lp = 0.0;
            // Smooth isotropic Gaussian while `n < trigger_after`, then strongly anisotropic
            // (50x scale contraction on coord 0) so Stage 2 experiences divergences / high cost.
            for (i, (&xi, gi)) in x.iter().zip(grad.iter_mut()).enumerate() {
                let prec = if n >= self.trigger_after && i == 0 {
                    2500.0
                } else {
                    1.0
                };
                lp -= 0.5 * prec * xi * xi;
                *gi = -prec * xi;
            }
            lp
        }
    }

    // Compute exact cumulative evals up to end of Stage 1 on the smooth run so
    // `trigger_after` flips strictly inside Stage 2 (after Stage 1 stays smooth).
    let s1_eval_cutoff: u64 = events_smooth
        .iter()
        .filter(|(k, _)| k == "stage0" || k == "stage1")
        .filter_map(|(_, d)| d.get("chains").and_then(|c| c.as_array()))
        .flatten()
        .filter_map(|c| c.get("evals").and_then(serde_json::Value::as_u64))
        .sum::<u64>()
        + 600;
    let delayed = DelayedRoughTarget {
        d: 70,
        evals: AtomicU64::new(0),
        trigger_after: s1_eval_cutoff,
    };
    let sink_delayed = VecTraceSink::default();
    let cfg_delayed = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 600,
        seed: 77,
        parallel_chains: false,
        enable_symmetry: false,
        trace: Some(Trace::new(sink_delayed.clone())),
        ..CascadeConfig::default()
    };
    let budget_delayed = EvalBudget::new(u64::MAX);
    let clock_delayed = Stopwatch::start();
    let diag_delayed = CascadeDiagnostics {
        dim: 70,
        ..CascadeDiagnostics::default()
    };
    let _ = run_adaptive_walnuts(
        &delayed,
        &cfg_delayed,
        &[],
        &budget_delayed,
        clock_delayed,
        None,
        None,
        u64::MAX,
        diag_delayed,
    );
    let events_delayed = sink_delayed.snapshot();
    let (_, s1_uf_d) = events_delayed
        .iter()
        .find(|(k, _)| k == "stage1_undo_funnels")
        .expect("stage1_undo_funnels event expected");
    assert_eq!(
        s1_uf_d
            .get("deferred_smooth")
            .and_then(serde_json::Value::as_bool),
        Some(true),
        "Stage 1 must defer while smooth: {s1_uf_d:?}"
    );
    let (_, s2_uf_d) = events_delayed
        .iter()
        .find(|(k, _)| k == "stage2_undo_funnels")
        .expect("Stage 2 must retry undo_funnels when Stage 2 turns rough");
    assert!(
        s2_uf_d
            .get("evals")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
            > 0,
        "Stage 2 undo_funnels must actively run ChildFunnels search on rough Stage 2: {s2_uf_d:?}"
    );
    assert!(
        events_delayed
            .iter()
            .any(|(k, _)| k == "stage2_neck_pencil"),
        "Stage 2 must ALSO retry try_install_neck_pencil when Stage 1 deferred and Stage 2 turns rough"
    );

    // 4. Collapsed target (`whitebox_schur_eliminated > 0`) must NEVER fire NeckPencil probes
    // even when Stage 2 turns rough (soundness guard 3b).
    let delayed_collapsed = DelayedRoughTarget {
        d: 70,
        evals: AtomicU64::new(0),
        trigger_after: s1_eval_cutoff.max(1500),
    };
    let sink_col = VecTraceSink::default();
    let cfg_col = CascadeConfig {
        trace: Some(Trace::new(sink_col.clone())),
        ..cfg_delayed
    };
    let budget_col = EvalBudget::new(u64::MAX);
    let diag_col = CascadeDiagnostics {
        dim: 70,
        whitebox_schur_eliminated: 40,
        ..CascadeDiagnostics::default()
    };
    let _ = run_adaptive_walnuts(
        &delayed_collapsed,
        &cfg_col,
        &[],
        &budget_col,
        Stopwatch::start(),
        None,
        None,
        u64::MAX,
        diag_col,
    );
    let events_col = sink_col.snapshot();
    assert!(
        !events_col
            .iter()
            .any(|(k, _)| k == "stage1_neck_pencil" || k == "stage2_neck_pencil"),
        "already-collapsed targets must never run speculative NeckPencil probes"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn warmup_draws_per_chain_counts_only_executed_transitions_not_skipped_stage0_or_incomplete_windows()
 {
    use crate::cascade::engine::trace::{Trace, TraceSink};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct VecTraceSink(Arc<Mutex<Vec<(String, serde_json::Value)>>>);
    impl TraceSink for VecTraceSink {
        fn event(&self, name: &str, data: serde_json::Value) {
            self.0.lock().unwrap().push((name.to_owned(), data));
        }
        fn history(&self, _stage: &str, _chain: usize, _p: &[Vec<f64>], _g: &[Vec<f64>]) {}
    }
    impl VecTraceSink {
        fn snapshot(&self) -> Vec<(String, serde_json::Value)> {
            self.0.lock().unwrap().clone()
        }
    }

    struct DominantWithTinyTrap2D;
    impl Target for DominantWithTinyTrap2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let a = -0.5 * (x[0] * x[0] + x[1] * x[1]);
            let b = -30.0 - 0.5 * ((x[0] - 20.0).powi(2) + x[1] * x[1]);
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let a = -0.5 * (x[0] * x[0] + x[1] * x[1]);
            let b = -30.0 - 0.5 * ((x[0] - 20.0).powi(2) + x[1] * x[1]);
            let m = a.max(b);
            let ea = (a - m).exp();
            let eb = (b - m).exp();
            let z = ea + eb;
            grad[0] = -(ea / z) * x[0] - (eb / z) * (x[0] - 20.0);
            grad[1] = -x[1];
            m + z.ln()
        }
    }

    // 1. Trigger unimodal basin exploration (`explored_unimodal && explored_step_size.is_some()`),
    //    which skips Stage 0's `s0 = 25` steps out of `warmup_steps = 200`.
    //    `warmup_draws_per_chain` must count only the executed transitions (`<= 175`, strictly `< 200`),
    //    never the skipped Stage 0 cursor jump.
    let eye2 = vec![1.0, 0.0, 0.0, 1.0];
    let basins = vec![
        DiscoveredBasin {
            mode: vec![0.0, 0.0],
            diag_scale: vec![1.0, 1.0],
            mode_lp: DominantWithTinyTrap2D.log_density(&[0.0, 0.0]),
            elbo: 0.0,
            weight: 0.99,
            hit_count: 6,
            converged: true,
            local_chol: Some(eye2.clone()),
        },
        DiscoveredBasin {
            mode: vec![20.0, 0.0],
            diag_scale: vec![1.0, 1.0],
            mode_lp: DominantWithTinyTrap2D.log_density(&[20.0, 0.0]),
            elbo: -30.0,
            weight: 0.01,
            hit_count: 2,
            converged: true,
            local_chol: Some(eye2),
        },
    ];
    let sink = VecTraceSink::default();
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        warmup_steps: Some(200),
        seed: 123,
        parallel_chains: false,
        enable_funnel: false,
        enable_quadratic_shear: false,
        trace: Some(Trace::new(sink.clone())),
        ..CascadeConfig::default()
    };
    let mut target = DominantWithTinyTrap2D;
    let budget = EvalBudget::new(u64::MAX);
    let diag = CascadeDiagnostics {
        dim: 2,
        ..CascadeDiagnostics::default()
    };
    let out = run_adaptive_walnuts_mut(
        &mut target,
        &cfg,
        &basins,
        &[],
        false,
        &budget,
        None,
        Stopwatch::start(),
        None,
        None,
        u64::MAX,
        None,
        None,
        None,
        diag,
    );
    let events = sink.snapshot();
    assert!(
        !events.iter().any(|(k, _)| k == "stage0"),
        "Stage 0 must be skipped after unimodal basin exploration: {events:?}"
    );
    assert!(
        events.iter().any(|(k, _)| k == "stage1"),
        "Stage 1 must execute"
    );
    let s0 = v06_warmup_stage_end(200, 0) as usize;
    assert_eq!(s0, 25);
    assert!(
        out.diagnostics.warmup_draws_per_chain > 0
            && out.diagnostics.warmup_draws_per_chain <= 200 - s0,
        "skipped Stage 0 ({s0} steps) must not be counted in warmup_draws_per_chain (got {})",
        out.diagnostics.warmup_draws_per_chain
    );

    // 2. Tight evaluation budget that stops warmup windows early (capped schedule is 80
    //    steps) must report positive completion strictly below the 80-step capped schedule.
    let cfg_capped = CascadeConfig {
        max_evals: 450,
        n_chains: 2,
        draws_per_chain: 10,
        warmup_steps: Some(200),
        seed: 124,
        parallel_chains: false,
        enable_funnel: false,
        enable_quadratic_shear: false,
        ..CascadeConfig::default()
    };
    let budget_capped = EvalBudget::new(450);
    let diag_capped = CascadeDiagnostics {
        dim: 2,
        ..CascadeDiagnostics::default()
    };
    let out_capped = run_adaptive_walnuts_mut(
        &mut target,
        &cfg_capped,
        &[],
        &[],
        false,
        &budget_capped,
        None,
        Stopwatch::start(),
        None,
        None,
        200,
        None,
        None,
        None,
        diag_capped,
    );
    assert!(
        out_capped.diagnostics.warmup_draws_per_chain > 0
            && out_capped.diagnostics.warmup_draws_per_chain < 80,
        "budget-truncated warmup must report executed transitions in (0, 80) (got {})",
        out_capped.diagnostics.warmup_draws_per_chain
    );
}

#[test]
fn adaptive_walnuts_propagates_real_max_treedepth_hits_and_zero_on_clean_gaussian() {
    struct StdNormal2D;
    impl Target for StdNormal2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            grad[0] = -x[0];
            grad[1] = -x[1];
            self.log_density(x)
        }
    }

    // Monotone narrow cubic valley: cannot be globally whitened by affine or quadratic-shear
    // transport, and its tiny perpendicular width relative to its arc length forces
    // Adaptive-WALNUTS production transitions to hit `max_tree_depth`.
    struct TightCubic2D;
    impl Target for TightCubic2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let s0 = 50.0;
            let s1 = 0.001;
            let diff = x[1] - 0.01 * x[0] * x[0] * x[0];
            -0.5 * (x[0] / s0).powi(2) - 0.5 * (diff / s1).powi(2)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let s0 = 50.0;
            let s1 = 0.001;
            let diff = x[1] - 0.01 * x[0] * x[0] * x[0];
            let inv_s1_sq = 1.0 / (s1 * s1);
            grad[0] = -x[0] / (s0 * s0) + diff * inv_s1_sq * (0.03 * x[0] * x[0]);
            grad[1] = -diff * inv_s1_sq;
            self.log_density(x)
        }
    }

    let clean_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 40,
        seed: 7,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let clean_out = crate::run_cascade(&StdNormal2D, &clean_cfg);
    assert!(!clean_out.abstained);
    assert_eq!(
        clean_out.diagnostics.n_max_treedepth, 0,
        "clean 2D standard normal should have 0 treedepth hits"
    );

    let cubic_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 15,
        seed: 19,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let cubic_out = crate::run_cascade(&TightCubic2D, &cubic_cfg);
    assert!(
        !cubic_out.abstained,
        "tight cubic abstained: {:?}",
        cubic_out.abstain_reason
    );
    assert!(
        cubic_out.diagnostics.n_max_treedepth > 0,
        "expected Adaptive-WALNUTS on tight cubic valley to propagate real n_max_treedepth > 0, got 0 (diag={:?})",
        cubic_out.diagnostics
    );
}

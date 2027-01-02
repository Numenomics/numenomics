use super::*;
use crate::graph::SlotSource;
use crate::graph::{Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind};
use crate::planner::{self, PlannerConfig};
use crate::scalar::Dual;
use crate::schema::{SupportConstraint, VarType};

#[test]
#[allow(clippy::cast_precision_loss)]
fn centered_scalar_offset_avoids_mode_cancellation_fallback_and_matches_general() {
    // Large non-zero response mean `y_bar = 100.0`, `N = 500`, `p = 6`, small `sigma = 0.12`:
    // without offset centering, `(Q_g u)_1` cancels `~50_000` at `o == y_bar` and falls back
    // to the O(N p^2) general path. With centering, SpectralTwoGroup succeeds directly with
    // full machine accuracy.
    let n = 500_usize;
    let p = 6_usize;
    let mut design = vec![0.0; n * p];
    for r in 0..n {
        for j in 0..p {
            design[r * p + j] = (((r * (j + 2) + j * 13) as f64) * 0.17).sin();
        }
    }
    let y_mean_target = 100.0_f64;
    let y: Vec<f64> = (0..n)
        .map(|r| y_mean_target + 0.12 * ((r as f64) * 0.31).cos())
        .collect();
    let y_bar = y.iter().sum::<f64>() / (n as f64);

    let mut fg = FactorGraph::new();
    fg.add_block("b", VarType::Continuous, &[p], false).unwrap();
    fg.add_block("intercept", VarType::Continuous, &[], false)
        .unwrap();
    fg.add_block(
        "sigma",
        VarType::Constrained(SupportConstraint::LowerBound(0.0)),
        &[],
        false,
    )
    .unwrap();
    for j in 0..p {
        fg.add_factor(
            format!("prior_b_{j}"),
            FactorKind::Normal,
            &[Expr::slot(j), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    }
    fg.add_factor(
        "prior_int",
        FactorKind::StudentT,
        &[Expr::slot(p), Expr::c(3.0), Expr::c(100.0), Expr::c(10.0)],
    )
    .unwrap();
    fg.add_factor(
        "prior_sig",
        FactorKind::Cauchy,
        &[Expr::slot(p + 1), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    let mut args: Vec<Expr> = (0..p).map(Expr::slot).collect();
    args.push(Expr::slot(p)); // scalar intercept
    args.push(Expr::slot(p + 1)); // sigma
    fg.add_factor(
        "lik",
        FactorKind::LinearGaussian(Box::new(LinearGaussianSpec {
            y,
            design,
            n,
            p,
            offset: OffsetKind::Scalar,
            noise: NoiseKind::SharedSigma,
            hoisted: None,
        })),
        &args,
    )
    .unwrap();

    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = planner::compile(&fg, &pcfg).expect("planner::compile");
    let red = plan.reduced();
    let spec = red
        .factors()
        .iter()
        .find_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(s) => Some(s.as_ref()),
            _ => None,
        })
        .expect("GaussianMarginal");
    let fp = CompiledFastPath::compile(spec).expect("CompiledFastPath");
    assert_eq!(fp.kind_name(), "spectral_2group");

    // Evaluate right at the mode `intercept == y_bar, sigma == 0.12` AND off-mode.
    for &(intercept, sigma) in &[(y_bar, 0.12), (y_bar + 1e-9, 0.05), (y_bar - 2.5, 0.5)] {
        struct TwoSlots([f64; 2]);
        impl SlotSource<f64> for TwoSlots {
            fn slot(&self, s: usize) -> f64 {
                self.0[s]
            }
            fn disc(&self, _s: usize) -> i64 {
                0
            }
        }
        let src = TwoSlots([intercept, sigma]);
        let FastEval::Ok(lp_fast) = fp.eval_generic(&src).expect("fast eval_generic") else {
            panic!("expected spectral_2group fast eval without fallback at ({intercept}, {sigma})");
        };
        let FastEval::Ok((lp_vg, grads_fast)) = fp.eval_val_grad(&src).expect("fast eval_val_grad")
        else {
            panic!(
                "expected spectral_2group eval_val_grad without fallback at ({intercept}, {sigma})"
            );
        };
        let lp_gen = marginal_log_density_general(spec, &src).expect("general eval");
        assert!(
            (lp_fast - lp_gen).abs() < 1e-11 * (1.0 + lp_gen.abs()),
            "lp mismatch at ({intercept}, {sigma}): fast={lp_fast} gen={lp_gen}"
        );
        assert!((lp_vg - lp_fast).abs() < 1e-12 * (1.0 + lp_fast.abs()));

        // Compare fast gradient vs general `MarginalAdjoint::new_general` directional derivatives.
        let mut gen_adj = MarginalAdjoint::new_general(spec, &src).expect("general adjoint");
        let mut g_fast = [0.0_f64; 2];
        for &(s, dv) in &grads_fast.inline[..grads_fast.len] {
            g_fast[s] += dv;
        }
        for &(s, dv) in &grads_fast.overflow {
            g_fast[s] += dv;
        }
        for i in 0..2 {
            struct TwoDuals([Dual<f64>; 2]);
            impl SlotSource<Dual<f64>> for TwoDuals {
                fn slot(&self, s: usize) -> Dual<f64> {
                    self.0[s]
                }
                fn disc(&self, _s: usize) -> i64 {
                    0
                }
            }
            let dsrc = TwoDuals([
                Dual::seed(intercept, if i == 0 { 1.0 } else { 0.0 }),
                Dual::seed(sigma, if i == 1 { 1.0 } else { 0.0 }),
            ]);
            let g_gen_i = gen_adj
                .directional(spec, &dsrc, &|s| s == i)
                .expect("general directional");
            assert!(
                (g_fast[i] - g_gen_i).abs() < 1e-9 * (1.0 + g_gen_i.abs()),
                "grad[{i}] mismatch at ({intercept}, {sigma}): fast={} gen={g_gen_i}",
                g_fast[i],
            );
        }
    }
}

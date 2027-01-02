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

#[allow(clippy::cast_precision_loss)]
fn build_heteroscedastic_hsgp_spec(d: usize, r: usize) -> (GaussianMarginalSpec, Vec<f64>) {
    // Eliminated: w[0..d] ~ Normal(0, 1).
    // Kept slots (after elimination, remapped 0..7):
    //   0: alpha_f (>0), 1: ell_f (>0), 2: mu_0, 3: beta_off,
    //   4: log_sig_0, 5: log_sig_1, 6: log_sig_2.
    let mut fg = FactorGraph::new();
    let w = fg.add_block("w", VarType::Continuous, &[d], false).unwrap();
    let alpha_f = fg
        .add_block(
            "alpha_f",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let ell_f = fg
        .add_block(
            "ell_f",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let mu_0 = fg
        .add_block("mu_0", VarType::Continuous, &[], false)
        .unwrap();
    let beta_off = fg
        .add_block("beta_off", VarType::Continuous, &[], false)
        .unwrap();
    let log_sig_0 = fg
        .add_block("log_sig_0", VarType::Continuous, &[], false)
        .unwrap();
    let log_sig_1 = fg
        .add_block("log_sig_1", VarType::Continuous, &[], false)
        .unwrap();
    let log_sig_2 = fg
        .add_block("log_sig_2", VarType::Continuous, &[], false)
        .unwrap();

    // Priors on w (eliminated) and kept hyperparameters (non-Gaussian StudentT/Cauchy so kept stays kept).
    for k in 0..d {
        fg.add_factor(
            format!("prior_w_{k}"),
            FactorKind::StdNormal,
            &[fg.var(w, k)],
        )
        .unwrap();
    }
    for (name, blk) in [
        ("p_alpha", alpha_f),
        ("p_ell", ell_f),
        ("p_mu0", mu_0),
        ("p_beta", beta_off),
        ("p_ls0", log_sig_0),
        ("p_ls1", log_sig_1),
        ("p_ls2", log_sig_2),
    ] {
        fg.add_factor(
            name,
            FactorKind::StudentT,
            &[fg.var(blk, 0), Expr::c(3.0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
    }

    let half_l = 1.5_f64;
    let sqrt_2pi = (2.0 * core::f64::consts::PI).sqrt();
    let inv_sqrt_l = half_l.recip().sqrt();
    let a_e = fg.var(alpha_f, 0);
    let ell_e = fg.var(ell_f, 0);
    let mu0_e = fg.var(mu_0, 0);
    let beta_e = fg.var(beta_off, 0);
    let ls0_e = fg.var(log_sig_0, 0);
    let ls1_e = fg.var(log_sig_1, 0);
    let ls2_e = fg.var(log_sig_2, 0);

    // Shared spectral-density coordinate scales s_k(alpha_f, ell_f) for k = 0..d.
    let s_exprs: Vec<Expr> = (0..d)
        .map(|k| {
            let omega = core::f64::consts::PI * ((k + 1) as f64) / (2.0 * half_l);
            let spec_dens = Expr::c(sqrt_2pi)
                * ell_e.clone()
                * (Expr::c(-0.5 * omega * omega) * ell_e.clone().square()).exp();
            a_e.clone() * spec_dens.sqrt()
        })
        .collect();

    for i in 0..r {
        // Place i == 0 at x = -half_l (making sin(0) == 0.0 -> exact zero row entries).
        let x = if i == 0 {
            0.0
        } else {
            -1.0 + 2.0 * (i as f64) / ((r.saturating_sub(1)).max(1) as f64)
        };
        let y = (1.8 * x).sin() + 0.3 * x + 0.15 * ((i as f64) * 1.37).cos();
        let mut loc = mu0_e.clone() + Expr::c(x) * beta_e.clone();
        for (k, s_k) in s_exprs.iter().enumerate() {
            let phi_ik = if i == 0 && k % 2 == 1 {
                0.0
            } else {
                let omega = core::f64::consts::PI * ((k + 1) as f64) / (2.0 * half_l);
                inv_sqrt_l * (omega * (x + half_l)).sin()
            };
            if phi_ik != 0.0 {
                loc = loc + (Expr::c(phi_ik) * s_k.clone()) * fg.var(w, k);
            }
        }
        let sigma_i =
            (ls0_e.clone() + Expr::c(x) * ls1_e.clone() + Expr::c((2.0 * x).sin()) * ls2_e.clone())
                .exp();
        fg.add_factor(
            format!("obs_{i}"),
            FactorKind::Normal,
            &[Expr::c(y), loc, sigma_i],
        )
        .unwrap();
    }

    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = planner::compile(&fg, &pcfg).expect("planner::compile heteroscedastic GP");
    let red = plan.reduced();
    let spec = red
        .factors()
        .iter()
        .find_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(s) => Some(s.as_ref().clone()),
            _ => None,
        })
        .expect("GaussianMarginal for heteroscedastic GP");
    assert_eq!(spec.dim, d);
    let theta = vec![1.25, 0.45, 0.15, -0.35, -1.1, 0.4, -0.25];
    (spec, theta)
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn heteroscedastic_hsgp_d25_r200_exact_parity_fd_dual_and_sampling() {
    struct SliceSrc<'a>(&'a [f64]);
    impl SlotSource<f64> for SliceSrc<'_> {
        fn slot(&self, s: usize) -> f64 {
            self.0[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }
    struct DualSliceSrc<'a>(&'a [Dual<f64>]);
    impl SlotSource<Dual<f64>> for DualSliceSrc<'_> {
        fn slot(&self, s: usize) -> Dual<f64> {
            self.0[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }

    let (spec, theta) = build_heteroscedastic_hsgp_spec(25, 200);
    let fp = CompiledFastPath::compile(&spec).expect("CompiledFastPath");
    assert_eq!(fp.kind_name(), "multigroup_hoisted");
    let src = SliceSrc(&theta);

    // 1. Exact value parity: eval_val_f64 == eval_val_grad_into == eval_generic::<f64> == general reference.
    let FastEval::Ok(lp_val) = fp.eval_val_f64(&src).unwrap() else {
        panic!("unexpected fallback on eval_val_f64");
    };
    let mut grad = vec![0.0; theta.len()];
    let FastEval::Ok(lp_vg) = fp.eval_val_grad_into(&src, &mut grad).unwrap() else {
        panic!("unexpected fallback on eval_val_grad_into");
    };
    let FastEval::Ok(lp_gen_fast) = fp.eval_generic::<f64>(&src).unwrap() else {
        panic!("unexpected fallback on eval_generic::<f64>");
    };
    let lp_ref = marginal_log_density_general(&spec, &src).unwrap();
    let mut grad_ref = vec![0.0; theta.len()];
    let lp_ref_g = marginal_log_density_grad_general(&spec, &src, &mut grad_ref).unwrap();

    assert_eq!(
        lp_val.to_bits(),
        lp_vg.to_bits(),
        "eval_val_f64 vs eval_val_grad_into bit-identity"
    );
    assert!(
        (lp_val - lp_gen_fast).abs() < 1e-11 * (1.0 + lp_ref.abs()),
        "eval_val_f64={lp_val} vs eval_generic={lp_gen_fast}"
    );
    assert!(
        (lp_val - lp_ref).abs() < 1e-11 * (1.0 + lp_ref.abs()),
        "eval_val_f64={lp_val} vs general_ref={lp_ref} (grad_ref={lp_ref_g})"
    );

    // 2. Exact gradient parity: analytic == general_ref == Dual<f64> == central finite differences.
    // Optimal f64 central FD step for `|c| ~ 7.5e3` (`(eps * |c|)^(1/3) ~ 1.2e-4`).
    let h = 1e-4_f64;
    for k in 0..theta.len() {
        // General reference
        let err_ref = (grad[k] - grad_ref[k]).abs();
        assert!(
            err_ref < 1e-10 * (1.0 + grad_ref[k].abs()),
            "grad[{k}] vs general_ref mismatch: fast={} ref={} err={err_ref:e}",
            grad[k],
            grad_ref[k]
        );

        // Dual<f64> via eval_generic
        let duals: Vec<Dual<f64>> = theta
            .iter()
            .enumerate()
            .map(|(j, &v)| Dual::seed(v, if j == k { 1.0 } else { 0.0 }))
            .collect();
        let FastEval::Ok(d_res) = fp.eval_generic(&DualSliceSrc(&duals)).unwrap() else {
            panic!("unexpected fallback on eval_generic::<Dual>");
        };
        let err_dual = (grad[k] - d_res.d).abs();
        assert!(
            err_dual < 1e-10 * (1.0 + d_res.d.abs()),
            "grad[{k}] vs Dual mismatch: fast={} dual={} err={err_dual:e}",
            grad[k],
            d_res.d
        );

        // Central finite differences
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[k] += h;
        tm[k] -= h;
        let FastEval::Ok(vp) = fp.eval_val_f64(&SliceSrc(&tp)).unwrap() else {
            panic!("unexpected fallback +h");
        };
        let FastEval::Ok(vm) = fp.eval_val_f64(&SliceSrc(&tm)).unwrap() else {
            panic!("unexpected fallback -h");
        };
        let fd = (vp - vm) / (2.0 * h);
        let err_fd = (grad[k] - fd).abs();
        assert!(
            err_fd < 1e-8 * (1.0 + fd.abs()),
            "grad[{k}] vs central FD mismatch: fast={} fd={} err={err_fd:e}",
            grad[k],
            fd
        );
    }

    // 3. Conditional mean, covariance, and back-sampling exact parity.
    let (mean_exact, l_exact) = conditional(&spec, &src).unwrap();
    let cov_exact = conditional_covariance(&spec, &src).unwrap();
    let quad_ref = assemble(&spec, &src).unwrap();
    let mut p_ref = quad_ref.p;
    crate::linalg::cholesky_f64(&mut p_ref, spec.dim).unwrap();
    let mut mean_ref = quad_ref.b;
    crate::linalg::solve_lower(&p_ref, spec.dim, &mut mean_ref);
    crate::linalg::solve_upper_t(&p_ref, spec.dim, &mut mean_ref);
    for i in 0..spec.dim {
        assert!(
            (mean_exact[i] - mean_ref[i]).abs() < 1e-11 * (1.0 + mean_ref[i].abs()),
            "conditional mean[{i}] mismatch: {} vs {}",
            mean_exact[i],
            mean_ref[i]
        );
        assert!(
            (l_exact[i * spec.dim + i] - p_ref[i * spec.dim + i]).abs()
                < 1e-11 * (1.0 + p_ref[i * spec.dim + i].abs()),
            "conditional L[{i},{i}] mismatch"
        );
    }

    let n_draws = 6_000usize;
    let mut rng = numenomics_core::rng::Substream::new(
        2027_0102,
        numenomics_core::rng::PhaseDomain::Production,
        0,
        42,
    );
    let mut sum = vec![0.0_f64; spec.dim];
    let mut sum_sq = vec![0.0_f64; spec.dim];
    for _ in 0..n_draws {
        let FastEval::Ok(draw) = fp.sample_conditional(&src, &mut rng).unwrap() else {
            panic!("unexpected fallback on sample_conditional");
        };
        for i in 0..spec.dim {
            sum[i] += draw[i];
            sum_sq[i] += draw[i] * draw[i];
        }
    }
    let nf = n_draws as f64;
    for i in 0..spec.dim {
        let emp_mean = sum[i] / nf;
        let emp_var = (sum_sq[i] / nf) - emp_mean * emp_mean;
        let true_var = cov_exact[i * spec.dim + i];
        let sd = true_var.sqrt();
        assert!(
            (emp_mean - mean_exact[i]).abs() < 5.0 * sd / nf.sqrt(),
            "sample_conditional mean[{i}]: emp={emp_mean} exact={}",
            mean_exact[i]
        );
        assert!(
            (emp_var - true_var).abs() < 0.15 * true_var + 1e-4,
            "sample_conditional var[{i}]: emp={emp_var} exact={true_var}"
        );
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn heteroscedastic_non_exp_sigma_and_multi_batch_coord_scales_parity() {
    // Exercises:
    // - Non-`exp` noise scales `sigma_i = softplus(a + x_i * b)` (`BatchPrec::PerRow` + shared CSE tape)
    // - Two distinct `coord_scales` signatures (`Rank1Batch` #0 and #1) + one unscaled `Rank1Batch` (#2)
    // - Dynamic kept offsets + `Jet2<f64>` second-order evaluation + central FD & Dual<f64> parity.
    struct SliceSrc<'a>(&'a [f64]);
    impl SlotSource<f64> for SliceSrc<'_> {
        fn slot(&self, s: usize) -> f64 {
            self.0[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }
    struct DualSliceSrc<'a>(&'a [Dual<f64>]);
    impl SlotSource<Dual<f64>> for DualSliceSrc<'_> {
        fn slot(&self, s: usize) -> Dual<f64> {
            self.0[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }

    let d = 12usize;
    let r = 48usize;
    let mut fg = FactorGraph::new();
    let w = fg.add_block("w", VarType::Continuous, &[d], false).unwrap();
    let s1 = fg.add_block("s1", VarType::Continuous, &[], false).unwrap();
    let s2 = fg.add_block("s2", VarType::Continuous, &[], false).unwrap();
    let a = fg.add_block("a", VarType::Continuous, &[], false).unwrap();
    let b = fg.add_block("b", VarType::Continuous, &[], false).unwrap();
    let mu = fg.add_block("mu", VarType::Continuous, &[], false).unwrap();

    for k in 0..d {
        fg.add_factor(format!("pw_{k}"), FactorKind::StdNormal, &[fg.var(w, k)])
            .unwrap();
    }
    for (name, blk) in [("ps1", s1), ("ps2", s2), ("pa", a), ("pb", b), ("pmu", mu)] {
        fg.add_factor(
            name,
            FactorKind::StudentT,
            &[fg.var(blk, 0), Expr::c(3.0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
    }

    let s1_e = fg.var(s1, 0);
    let s2_e = fg.var(s2, 0);
    let a_e = fg.var(a, 0);
    let b_e = fg.var(b, 0);
    let mu_e = fg.var(mu, 0);

    for i in 0..r {
        let x = -1.0 + 2.0 * (i as f64) / ((r - 1) as f64);
        let y = (1.3 * x).cos() + 0.2 * x;
        let mut loc = mu_e.clone() * Expr::c(1.0 + 0.1 * x);
        for k in 0..d {
            let phi = ((i * 7 + k * 11 + 3) as f64 * 0.23).sin();
            let term = match i % 3 {
                // Batch 0: nonlinear shared coord scales `exp(s1) / (1 + k * s2^2)`
                0 => {
                    let sc = s1_e.clone().exp()
                        / (Expr::c(1.0) + Expr::c(0.1 * (k as f64)) * s2_e.clone().square());
                    (Expr::c(phi) * sc) * fg.var(w, k)
                }
                // Batch 1: distinct coord scales `softplus(s2 + 0.05 * k)`
                1 => {
                    let sc = (s2_e.clone() + Expr::c(0.05 * (k as f64))).softplus();
                    (Expr::c(phi) * sc) * fg.var(w, k)
                }
                // Batch 2: unscaled constant design
                _ => Expr::c(phi) * fg.var(w, k),
            };
            loc = loc + term;
        }
        // Non-`exp` positive scale `softplus(a + x * b) + 0.05` -> forces `BatchPrec::PerRow`.
        let sigma_i = (a_e.clone() + Expr::c(x) * b_e.clone()).softplus() + Expr::c(0.05);
        fg.add_factor(
            format!("obs_{i}"),
            FactorKind::Normal,
            &[Expr::c(y), loc, sigma_i],
        )
        .unwrap();
    }

    let plan = planner::compile(&fg, &PlannerConfig::default()).unwrap();
    let spec = plan
        .reduced()
        .factors()
        .iter()
        .find_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(s) => Some(s.as_ref()),
            _ => None,
        })
        .expect("GaussianMarginal");
    let fp = CompiledFastPath::compile(spec).expect("CompiledFastPath");
    assert_eq!(fp.kind_name(), "multigroup_hoisted");

    let theta = vec![0.3, -0.4, -0.2, 0.5, 0.15];
    let src = SliceSrc(&theta);
    let FastEval::Ok(lp_val) = fp.eval_val_f64(&src).unwrap() else {
        panic!("unexpected fallback val");
    };
    let mut grad = vec![0.0; theta.len()];
    let FastEval::Ok(lp_vg) = fp.eval_val_grad_into(&src, &mut grad).unwrap() else {
        panic!("unexpected fallback vg");
    };
    let lp_ref = marginal_log_density_general(spec, &src).unwrap();
    assert_eq!(lp_val.to_bits(), lp_vg.to_bits());
    assert!((lp_val - lp_ref).abs() < 1e-11 * (1.0 + lp_ref.abs()));

    let h = 1e-5_f64;
    for k in 0..theta.len() {
        let duals: Vec<Dual<f64>> = theta
            .iter()
            .enumerate()
            .map(|(j, &v)| Dual::seed(v, if j == k { 1.0 } else { 0.0 }))
            .collect();
        let FastEval::Ok(d_res) = fp.eval_generic(&DualSliceSrc(&duals)).unwrap() else {
            panic!("unexpected fallback Dual");
        };
        assert!(
            (grad[k] - d_res.d).abs() < 1e-10 * (1.0 + d_res.d.abs()),
            "multi-batch grad[{k}] vs Dual: {} vs {}",
            grad[k],
            d_res.d
        );
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[k] += h;
        tm[k] -= h;
        let FastEval::Ok(vp) = fp.eval_val_f64(&SliceSrc(&tp)).unwrap() else {
            panic!("fallback +h");
        };
        let FastEval::Ok(vm) = fp.eval_val_f64(&SliceSrc(&tm)).unwrap() else {
            panic!("fallback -h");
        };
        let fd = (vp - vm) / (2.0 * h);
        assert!(
            (grad[k] - fd).abs() < 1e-8 * (1.0 + fd.abs()),
            "multi-batch grad[{k}] vs FD: {} vs {fd}",
            grad[k]
        );
    }

    // Verify `Jet2<f64>` second-order evaluation works identically on `Rank1Batch`.
    struct JetSrc<'a>(&'a [crate::scalar::Jet2<f64>]);
    impl SlotSource<crate::scalar::Jet2<f64>> for JetSrc<'_> {
        fn slot(&self, s: usize) -> crate::scalar::Jet2<f64> {
            self.0[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }
    let jets: Vec<crate::scalar::Jet2<f64>> = theta
        .iter()
        .enumerate()
        .map(|(j, &v)| crate::scalar::Jet2::seed(v, if j == 0 { 1.0 } else { 0.0 }))
        .collect();
    let FastEval::Ok(j_fast) = fp.eval_generic(&JetSrc(&jets)).unwrap() else {
        panic!("unexpected fallback Jet2");
    };
    let j_ref = marginal_log_density_general(spec, &JetSrc(&jets)).unwrap();
    assert!((j_fast.v - j_ref.v).abs() < 1e-11 * (1.0 + j_ref.v.abs()));
    assert!((j_fast.d - j_ref.d).abs() < 1e-10 * (1.0 + j_ref.d.abs()));
    assert!((j_fast.dd - j_ref.dd).abs() < 1e-9 * (1.0 + j_ref.dd.abs()));
}

#[test]
fn multigroup_complexity_gate_declines_adversarial_high_d_rank1() {
    // Adversarial high-d (`d = 80 > 64`), high-R (`R = 200 > 128`) heteroscedastic block
    // must decline `HoistedMultiGroup` cleanly (`None`) rather than blowing up latency,
    // while `d = 64, R = 200` remains enabled on `multigroup_hoisted`.
    let (spec_ok, _) = build_heteroscedastic_hsgp_spec(64, 200);
    let fp_ok = CompiledFastPath::compile(&spec_ok).expect("d=64 R=200 must compile");
    assert_eq!(fp_ok.kind_name(), "multigroup_hoisted");

    let (spec_adv, _) = build_heteroscedastic_hsgp_spec(80, 200);
    assert!(
        CompiledFastPath::compile(&spec_adv).is_none(),
        "d=80 R=200 adversarial heteroscedastic rank-1 block must be declined by complexity gate"
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn bench_heteroscedastic_hsgp_d25_r200_latency() {
    struct SliceSrc<'a>(&'a [f64]);
    impl SlotSource<f64> for SliceSrc<'_> {
        fn slot(&self, s: usize) -> f64 {
            self.0[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }
    let (spec, theta) = build_heteroscedastic_hsgp_spec(25, 200);
    let fp = CompiledFastPath::compile(&spec).expect("CompiledFastPath");
    assert_eq!(fp.kind_name(), "multigroup_hoisted");
    let src = SliceSrc(&theta);
    let mut grad = vec![0.0; theta.len()];

    // Warmup
    for _ in 0..20 {
        grad.fill(0.0);
        let FastEval::Ok(_) = fp.eval_val_grad_into(&src, &mut grad).unwrap() else {
            panic!("unexpected fallback");
        };
    }

    let iters = 2_000usize;
    let t0 = std::time::Instant::now();
    let mut acc = 0.0;
    for _ in 0..iters {
        grad.fill(0.0);
        let FastEval::Ok(v) = fp.eval_val_grad_into(&src, &mut grad).unwrap() else {
            panic!("unexpected fallback");
        };
        acc += v + grad[0];
    }
    let dt_grad = t0.elapsed();

    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        let FastEval::Ok(v) = fp.eval_val_f64(&src).unwrap() else {
            panic!("unexpected fallback");
        };
        acc += v;
    }
    let dt_val = t1.elapsed();

    std::hint::black_box(acc);
    let us_grad = dt_grad.as_secs_f64() * 1e6 / (iters as f64);
    let us_val = dt_val.as_secs_f64() * 1e6 / (iters as f64);
    eprintln!(
        "[bench d=25 R=200] eval_val_grad_into: {us_grad:.2} us/eval | eval_val_f64: {us_val:.2} us/eval"
    );
}

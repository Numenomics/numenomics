use super::*;

#[test]
fn frozen_student_imh_routes_and_samples_4d_t15_and_10d_t3_efficiently() {
    use crate::target::FnTarget;
    for &(d, nu_true) in &[(4usize, 1.5f64), (10usize, 3.0f64)] {
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let r2: f64 = x.iter().map(|v| v * v).sum();
                -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
            },
            move |x: &[f64], g: &mut [f64]| {
                let r2: f64 = x.iter().map(|v| v * v).sum();
                let factor = -(nu_true + d as f64) / (nu_true + r2);
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = factor * xi;
                }
                -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
            },
        );
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 1000,
            seed: 123,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "d={d}, nu={nu_true} abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "d={d}, nu={nu_true} should route to FrozenStudentImh, got {:?}, notes={:?}",
            out.diagnostics.kernel,
            out.diagnostics.notes
        );
        assert!(
            out.diagnostics.total_evals < 15_000,
            "d={d}, nu={nu_true} should use < 15k evals for 4x1000 draws, used {}",
            out.diagnostics.total_evals
        );
        let mut xs0: Vec<f64> = out.chains.iter().flatten().map(|x| x[0]).collect();
        let n_tot = xs0.len() as f64;
        xs0.sort_by(f64::total_cmp);
        let median0 = xs0[xs0.len() / 2];
        assert!(
            median0.abs() < 0.15,
            "d={d}, nu={nu_true}: expected median0 ~ 0, got {median0}"
        );
        if nu_true > 2.0 {
            let mean0: f64 = xs0.iter().sum::<f64>() / n_tot;
            assert!(
                mean0.abs() < 0.25,
                "d={d}, nu={nu_true}: expected mean0 ~ 0, got {mean0}"
            );
            let var0: f64 = xs0.iter().map(|&x| (x - mean0).powi(2)).sum::<f64>() / n_tot;
            let exact_var = nu_true / (nu_true - 2.0);
            assert!(
                (var0 - exact_var).abs() < 0.75,
                "d={d}, nu={nu_true}: expected var0 ~ {exact_var}, got {var0}"
            );
        }
    }
}

#[test]
fn frozen_student_imh_routes_and_balances_three_mode_t3_mixture() {
    use crate::target::FnTarget;
    let d = 3_usize;
    let nu = 3.0_f64;
    let centers = [
        [-5.0_f64, 0.0, 0.0],
        [5.0_f64, 0.0, 0.0],
        [0.0_f64, 5.0, 0.0],
    ];
    let target = FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lps = [0.0; 3];
            for (k, c) in centers.iter().enumerate() {
                let r2: f64 = x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum();
                lps[k] = -0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
            }
            numenomics_core::special::log_sum_exp(&lps)
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lps = [0.0; 3];
            let mut r2s = [0.0; 3];
            for (k, c) in centers.iter().enumerate() {
                let r2: f64 = x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum();
                r2s[k] = r2;
                lps[k] = -0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
            }
            let m = numenomics_core::special::log_sum_exp(&lps);
            g.fill(0.0);
            for (k, c) in centers.iter().enumerate() {
                let w = (lps[k] - m).exp();
                let factor = -w * (nu + d as f64) / (nu + r2s[k]);
                for j in 0..d {
                    g[j] += factor * (x[j] - c[j]);
                }
            }
            m
        },
    );
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 500,
        seed: 99,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(
        !out.abstained,
        "3-mode t_3 abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "3-mode t_3 should route to FrozenStudentImh, got {:?}, notes={:?}",
        out.diagnostics.kernel,
        out.diagnostics.notes
    );
    let mut counts = [0_usize; 3];
    for draw in out.chains.iter().flatten() {
        let best = centers
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da: f64 = draw.iter().zip(*a).map(|(x, c)| (x - c).powi(2)).sum();
                let db: f64 = draw.iter().zip(*b).map(|(x, c)| (x - c).powi(2)).sum();
                da.total_cmp(&db)
            })
            .unwrap()
            .0;
        counts[best] += 1;
    }
    let total = counts.iter().sum::<usize>() as f64;
    for (k, &cnt) in counts.iter().enumerate() {
        let frac = cnt as f64 / total;
        assert!(
            (frac - 1.0 / 3.0).abs() < 0.08,
            "mode {k} fraction {frac:.3} not balanced around 0.333 (counts={counts:?})"
        );
    }
}

#[test]
fn frozen_student_imh_zero_false_routes_on_traps() {
    use crate::target::FnTarget;
    let base_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 100,
        seed: 42,
        ..CascadeConfig::default()
    };

    // 1. Axis-aligned Product-t_3 (4D)
    let d = 4_usize;
    let nu = 3.0_f64;
    let prod_t = FnTarget::new(
        d,
        move |x: &[f64]| {
            x.iter()
                .map(|&xi| -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p())
                .sum()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                lp += -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p();
                *gi = -(nu + 1.0) * xi / (nu + xi * xi);
            }
            lp
        },
    );
    let out_prod = run_cascade(&prod_t, &base_cfg);
    assert_ne!(
        out_prod.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "product-t_3 must NOT route to FrozenStudentImh"
    );

    // 2. Rotated Product-t_3 (4D, Hadamard orthogonal rotation H = 0.5 * [[1,1,1,1], ...])
    let h_mat: [[f64; 4]; 4] = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    let rot_prod_t = FnTarget::new(
        4,
        move |x: &[f64]| {
            let mut lp = 0.0;
            for row in &h_mat {
                let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            let mut gy = [0.0; 4];
            for (i, row) in h_mat.iter().enumerate() {
                let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
                gy[i] = -(nu + 1.0) * y / (nu + y * y);
            }
            g.fill(0.0);
            for (i, row) in h_mat.iter().enumerate() {
                for j in 0..4 {
                    g[j] += row[j] * gy[i];
                }
            }
            lp
        },
    );
    let out_rot = run_cascade(&rot_prod_t, &base_cfg);
    assert_ne!(
        out_rot.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "rotated product-t_3 must NOT route to FrozenStudentImh"
    );

    // 3. Hyperbolic (exponential tail, 4D)
    let hyp = FnTarget::new(
        4,
        |x: &[f64]| -(1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt(),
        |x: &[f64], g: &mut [f64]| {
            let s = (1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt();
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi / s;
            }
            -s
        },
    );
    let out_hyp = run_cascade(&hyp, &base_cfg);
    assert_ne!(
        out_hyp.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "hyperbolic target must NOT route to FrozenStudentImh"
    );

    // 4. Gaussian (4D)
    let gauss = FnTarget::new(
        4,
        |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
        |x: &[f64], g: &mut [f64]| {
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi;
            }
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        },
    );
    let out_gauss = run_cascade(&gauss, &base_cfg);
    assert_eq!(
        out_gauss.diagnostics.kernel,
        Some(CascadeKernel::RowMhmc),
        "Gaussian must route to RowMhmc"
    );

    // 5. Neal's funnel (5D)
    let funnel = CenteredFunnel { k: 4 };
    let out_funnel = run_cascade(&funnel, &base_cfg);
    assert_eq!(
        out_funnel.diagnostics.kernel,
        Some(CascadeKernel::AdaptiveWalnuts),
        "Neal's funnel must route to AdaptiveWalnuts"
    );
}

#[test]
fn empirical_stationary_imh_accept_matches_quadratic() {
    let lws = [-3.2_f64, -0.5, 1.1, 0.0, -1.7, 2.4, -0.1, 0.8, -2.0];
    let fast = empirical_stationary_imh_accept(&lws);
    let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = lws.iter().map(|lw| (lw - lw_max).exp()).collect();
    let sum_w: f64 = w.iter().sum();
    let mut quad = 0.0_f64;
    for &wi in &w {
        for &wj in &w {
            quad += wi.min(wj);
        }
    }
    let exact = quad / ((w.len() as f64) * sum_w);
    assert!(
        (fast - exact).abs() < 1e-12,
        "O(n log n)={fast} != O(n^2)={exact}"
    );
    // Equal weights => acceptance rate 1.0
    assert!((empirical_stationary_imh_accept(&[0.0; 16]) - 1.0).abs() < 1e-12);
}

#[test]
fn frozen_student_imh_routes_light_tail_multimodal_mixtures_and_keeps_unimodal_gaussian_on_row_mhmc()
 {
    use crate::target::FnTarget;

    // 1. 2D & 10D asymmetric bimodal Gaussian mixtures should route to FrozenStudentImh at
    //    < 6k evals with accurate mode weights and IQR.
    for &(d, w0_true) in &[(2_usize, 0.30_f64), (10_usize, 0.35_f64)] {
        let w1_true = 1.0 - w0_true;
        let lw0 = w0_true.ln();
        let lw1 = w1_true.ln();
        let shift = 4.0_f64;
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let rest: f64 = x[1..].iter().map(|v| v * v).sum();
                let lp0 = lw0 - 0.5 * ((x[0] + shift).powi(2) + rest);
                let lp1 = lw1 - 0.5 * ((x[0] - shift).powi(2) + rest);
                numenomics_core::special::log_sum_exp(&[lp0, lp1])
            },
            move |x: &[f64], g: &mut [f64]| {
                let rest: f64 = x[1..].iter().map(|v| v * v).sum();
                let lp0 = lw0 - 0.5 * ((x[0] + shift).powi(2) + rest);
                let lp1 = lw1 - 0.5 * ((x[0] - shift).powi(2) + rest);
                let m = numenomics_core::special::log_sum_exp(&[lp0, lp1]);
                let r0 = (lp0 - m).exp();
                let r1 = (lp1 - m).exp();
                g[0] = -r0 * (x[0] + shift) - r1 * (x[0] - shift);
                for j in 1..d {
                    g[j] = -x[j];
                }
                m
            },
        );
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: 77,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "d={d} bimodal Gaussian abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "d={d} bimodal Gaussian should route to FrozenStudentImh, got {:?}, notes={:?}",
            out.diagnostics.kernel,
            out.diagnostics.notes
        );
        assert!(
            out.diagnostics.total_evals < 6_000,
            "d={d} bimodal Gaussian should use < 6k evals for 4x500 draws, used {}",
            out.diagnostics.total_evals
        );
        let draws: Vec<&Vec<f64>> = out.chains.iter().flatten().collect();
        let frac_left = draws.iter().filter(|x| x[0] < 0.0).count() as f64 / draws.len() as f64;
        assert!(
            (frac_left - w0_true).abs() < 0.06,
            "d={d}: expected left mode weight ~{w0_true:.2}, got {frac_left:.3}"
        );
        // Coordinate 1 is N(0, 1) with exact IQR = 2 * Phi^{-1}(0.75) ≈ 1.349.
        let mut x1: Vec<f64> = draws.iter().map(|x| x[1]).collect();
        x1.sort_by(f64::total_cmp);
        let iqr1 = x1[(3 * x1.len()) / 4] - x1[x1.len() / 4];
        assert!(
            (iqr1 - 1.349).abs() < 0.20,
            "d={d}: expected coordinate 1 IQR ~ 1.349, got {iqr1:.3}"
        );
    }

    // 2. Unimodal 2D & 10D Gaussians must still route to RowMhmc (unchanged).
    for d in [2_usize, 10_usize] {
        let gauss = FnTarget::new(
            d,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 100,
            seed: 42,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&gauss, &cfg);
        assert!(!out.abstained);
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::RowMhmc),
            "d={d} unimodal Gaussian must still route to RowMhmc, got {:?}",
            out.diagnostics.kernel
        );
    }
}

#[test]
fn v06_mode_fixed_at_origin_scale_invariant() {
    let mk = |mode: Vec<f64>, diag_scale: Vec<f64>| DiscoveredBasin {
        mode,
        mode_lp: 0.0,
        diag_scale,
        local_chol: None,
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged: true,
    };
    assert!(mode_fixed_at_origin(&mk(vec![0.0; 4], vec![1.0; 4])));
    assert!(mode_fixed_at_origin(&mk(
        vec![1e-4, -1e-4, 0.0, 2e-4],
        vec![1.0; 4]
    )));
    // Off-origin unit-scale mode must NOT be treated as origin-fixed.
    assert!(!mode_fixed_at_origin(&mk(
        vec![0.5, 0.0, 0.0, 0.0],
        vec![1.0; 4]
    )));
    // Tiny-scale off-origin mode (20 standard deviations from origin) must NOT pass.
    assert!(!mode_fixed_at_origin(&mk(vec![0.002], vec![1e-4])));
    // Non-finite or empty basin must return false.
    assert!(!mode_fixed_at_origin(&mk(vec![f64::NAN], vec![1.0])));
    assert!(!mode_fixed_at_origin(&mk(vec![], vec![])));
}

#[test]
fn multicolor_arrowhead_select_e2e_parity_and_budget_cap() {
    // Packed 6D `few_group`-style hierarchical Normal:
    // u[0]=mu, u[1]=log_tau, u[2..6]=theta[0..4].
    struct FewGroupE2e {
        y_bar: [f64; 4],
        n_j: [f64; 4],
        sigma_y: f64,
        sigma_mu: f64,
        sigma_tau: f64,
    }
    impl Target for FewGroupE2e {
        fn dim(&self) -> usize {
            6
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = [0.0; 6];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mu = x[0];
            let log_tau = x[1];
            let tau = log_tau.exp();
            let inv_tau2 = (-2.0 * log_tau).exp();
            let p_mu = 1.0 / (self.sigma_mu * self.sigma_mu);
            let inv_sy2 = 1.0 / (self.sigma_y * self.sigma_y);
            let mut lp =
                -0.5 * p_mu * mu * mu - 0.5 * (tau / self.sigma_tau).powi(2) - 3.0 * log_tau;
            let mut g_mu = -p_mu * mu;
            let mut g_lt = -(tau / self.sigma_tau).powi(2) - 3.0;
            for j in 0..4 {
                let th = x[2 + j];
                let d = th - mu;
                let r = th - self.y_bar[j];
                let pj = self.n_j[j] * inv_sy2;
                lp += -0.5 * d * d * inv_tau2 - 0.5 * pj * r * r;
                g_mu += d * inv_tau2;
                g_lt += d * d * inv_tau2;
                grad[2 + j] = -d * inv_tau2 - pj * r;
            }
            grad[0] = g_mu;
            grad[1] = g_lt;
            lp
        }
    }

    let target = FewGroupE2e {
        y_bar: [1.4, -0.6, 0.9, 2.3],
        n_j: [4.0, 7.0, 5.0, 3.0],
        sigma_y: 0.8,
        sigma_mu: 5.0,
        sigma_tau: 2.0,
    };
    let mut g = FactorGraph::new();
    let u = g.add_block("u", VarType::Continuous, &[6], false).unwrap();
    let mu = g.var(u, 0);
    let log_tau = g.var(u, 1);
    let inv_tau2 = (Expr::c(-2.0) * log_tau.clone()).exp();
    let inv_sy2 = 1.0 / (target.sigma_y * target.sigma_y);
    let mut expr = Expr::c(-0.5 / (target.sigma_mu * target.sigma_mu)) * mu.clone().square()
        + Expr::c(-0.5 / (target.sigma_tau * target.sigma_tau))
            * (Expr::c(2.0) * log_tau.clone()).exp()
        - Expr::c(3.0) * log_tau;
    for j in 0..4 {
        let th = g.var(u, 2 + j);
        expr = expr
            + Expr::c(-0.5) * (th.clone() - mu.clone()).square() * inv_tau2.clone()
            + Expr::c(-0.5 * target.n_j[j] * inv_sy2) * (th - Expr::c(target.y_bar[j])).square();
    }
    g.add_factor("all", FactorKind::Expression, &[expr])
        .unwrap();
    let mg = ModelGraph::from_factor_graph("manual", g);

    // 1. Sub-block monotonicity: `max_schur_hvp_colors = 1` selects 1-color `theta[0..4]`
    //    (never `None`), while `>= 2` selects the 5D arrowhead `[mu, theta[0..4]]`.
    let blk1 = select_schur_block(&mg, 1).expect("1-color sub-block must not be shadowed");
    assert_eq!(blk1.elim_coords, vec![2, 3, 4, 5]);
    assert!(blk1.is_diagonal);
    assert_eq!(blk1.n_colors, 1);
    let blk4 = select_schur_block(&mg, 4).expect("multi-color arrowhead must be admitted");
    assert_eq!(blk4.elim_coords, vec![0, 2, 3, 4, 5]);
    assert_eq!(blk4.core_coords, vec![1]);
    assert!(blk4.sparse_prec_exprs.is_some());

    // 2. E2E parity: collapsed 5D arrowhead vs uncollapsed ground truth.
    let cfg_col = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 400,
        seed: 17,
        parallel_chains: false,
        enable_compiled_density: false,
        ..CascadeConfig::default()
    };
    let out_col = run_cascade_with_model(&target, Some(&mg), &cfg_col);
    assert!(
        !out_col.abstained,
        "collapsed abstained: {:?}",
        out_col.abstain_reason
    );
    assert_eq!(out_col.diagnostics.whitebox_schur_eliminated, 5);
    assert!(
        out_col
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("sym_sparse=true")),
        "expected sym_sparse=true note, got: {:?}",
        out_col.diagnostics.notes
    );

    let cfg_ref = CascadeConfig {
        enable_whitebox_schur: false,
        ..cfg_col.clone()
    };
    let out_ref = run_cascade_with_model(&target, Some(&mg), &cfg_ref);
    assert!(!out_ref.abstained);
    assert_eq!(out_ref.diagnostics.whitebox_schur_eliminated, 0);
    assert!(
        out_col.diagnostics.total_evals < out_ref.diagnostics.total_evals,
        "collapsed evals ({}) should be lower than uncollapsed ({})",
        out_col.diagnostics.total_evals,
        out_ref.diagnostics.total_evals
    );

    // Verify accurate posterior means, SDs, and R-hat < 1.05 across all 6 coordinates.
    let col_flat = out_col.flat_draws();
    let ref_flat = out_ref.flat_draws();
    let n_tot = (cfg_col.n_chains * cfg_col.draws_per_chain) as f64;
    for coord in 0..6 {
        let per_chain: Vec<Vec<f64>> = out_col
            .chains
            .iter()
            .map(|ch| ch.iter().map(|draw| draw[coord]).collect())
            .collect();
        let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
        let rhat = numenomics_diag::rhat::rank_split_rhat(&refs).value;
        assert!(
            rhat < 1.05,
            "coord {coord}: collapsed R-hat {rhat:.3} >= 1.05"
        );
        let mean_c: f64 = (0..col_flat.len() / 6)
            .map(|k| col_flat[k * 6 + coord])
            .sum::<f64>()
            / n_tot;
        let mean_r: f64 = (0..ref_flat.len() / 6)
            .map(|k| ref_flat[k * 6 + coord])
            .sum::<f64>()
            / n_tot;
        let sd_c = ((0..col_flat.len() / 6)
            .map(|k| (col_flat[k * 6 + coord] - mean_c).powi(2))
            .sum::<f64>()
            / n_tot)
            .sqrt();
        let sd_r = ((0..ref_flat.len() / 6)
            .map(|k| (ref_flat[k * 6 + coord] - mean_r).powi(2))
            .sum::<f64>()
            / n_tot)
            .sqrt();
        assert!(
            (mean_c - mean_r).abs() < 0.25 * sd_r.max(0.1),
            "coord {coord}: mean parity failed (col={mean_c:.3} vs ref={mean_r:.3}, sd_r={sd_r:.3})"
        );
        assert!(
            (sd_c - sd_r).abs() < 0.25 * sd_r.max(0.1),
            "coord {coord}: sd parity failed (col={sd_c:.3} vs ref={sd_r:.3})"
        );
    }

    // 3. Strict budget caps (tiny cap and moderate cap) must never be exceeded.
    for cap in [7_u64, 250_u64] {
        let cfg_cap = CascadeConfig {
            max_evals: cap as usize,
            n_chains: 2,
            draws_per_chain: 50,
            seed: 23,
            parallel_chains: false,
            enable_compiled_density: false,
            ..CascadeConfig::default()
        };
        let out_cap = run_cascade_with_model(&target, Some(&mg), &cfg_cap);
        assert!(
            out_cap.diagnostics.total_evals <= cap,
            "cap={cap}: total_evals={} exceeded budget",
            out_cap.diagnostics.total_evals
        );
    }
}

#[test]
fn canonical_cascade_api_and_diagnostics_are_clean() {
    let target = RosenbrockBanana;
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        seed: 99,
        parallel_chains: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..CascadeConfig::default()
    };
    let out: CascadeOutput = run_cascade(&target, &cfg);
    let model_out: CascadeOutput = run_cascade_with_model(&target, None, &cfg);

    assert_eq!(out.chains, model_out.chains);
    assert_eq!(out.diagnostics.cascade_version, "0.8.0");
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.starts_with("Adaptive-WALNUTS:")),
        "expected unversioned Adaptive-WALNUTS diagnostic note, got {:?}",
        out.diagnostics.notes
    );
    assert!(
        out.diagnostics
            .notes
            .iter()
            .all(|n| !n.contains("v0.7 ") && !n.contains("v0.6 ")),
        "stale version prefix leaked into diagnostic notes: {:?}",
        out.diagnostics.notes
    );
}

#[test]
fn frozen_imh_thinning_stride_matches_lean_iat_bounds() {
    // High acceptance (`rho_avg <= 1/9`), high rel_ess, small M (`rho_tail <= 1/3`) -> thin = 1.
    assert_eq!(
        frozen_imh_thinning_stride(0.92, 0.95, 0.25, 500, 100_000),
        1
    );
    // Slightly below 0.89 (`rho_avg = 0.15`, `0.15^2 <= 1/32`) -> thin = 2.
    assert_eq!(
        frozen_imh_thinning_stride(0.85, 0.90, 0.40, 500, 100_000),
        2
    );
    // Moderate acceptance (`rho_avg = 0.20`, `0.20^3 <= 1/32`) -> thin = 3.
    assert_eq!(
        frozen_imh_thinning_stride(0.80, 0.85, 0.40, 500, 100_000),
        3
    );
    // Heavy tail stickiness (`M = exp(1.25) = 3.49`, `rho_tail = 0.713`, `0.713^4 <= 1/3`) -> thin = 4.
    assert_eq!(
        frozen_imh_thinning_stride(0.85, 0.90, 1.25, 500, 100_000),
        4
    );
    // Low acceptance (`rho_avg = 0.60`, `0.60^7 <= 1/32`) -> thin = 7.
    assert_eq!(
        frozen_imh_thinning_stride(0.40, 0.30, 0.50, 500, 100_000),
        7
    );
    // Tight evaluation budget caps thinning cleanly without starving draws.
    assert_eq!(frozen_imh_thinning_stride(0.40, 0.30, 1.50, 500, 600), 1);
    assert_eq!(frozen_imh_thinning_stride(0.40, 0.30, 1.50, 500, 1_100), 2);
}

#[test]
fn frozen_student_imh_10d_mixture_achieves_high_ess_within_low_eval_budget() {
    use numenomics_core::special::{lgamma, log_sum_exp};
    use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;

    // Exact `student_t_mix_10d` frontier target: D=10, K=3, nu=3, sigma=0.85,
    // weights [0.45, 0.35, 0.20].
    struct StudentTMix10D {
        mus: [[f64; 10]; 3],
        log_w: [f64; 3],
        nu: f64,
        inv_var: f64,
        log_norm: f64,
    }

    impl StudentTMix10D {
        fn new() -> Self {
            let d = 10.0_f64;
            let nu = 3.0_f64;
            let sigma = 0.85_f64;
            let inv_var = 1.0 / (sigma * sigma);
            let log_norm = lgamma(0.5 * (nu + d))
                - lgamma(0.5 * nu)
                - 0.5 * d * (nu * std::f64::consts::PI).ln()
                - d * sigma.ln();
            let mut m0 = [0.0; 10];
            m0[0] = -3.0;
            m0[1] = -3.0;
            let mut m1 = [0.0; 10];
            m1[0] = 3.0;
            m1[1] = 3.0;
            let mut m2 = [0.0; 10];
            m2[2] = 3.5;
            m2[3] = -3.5;
            Self {
                mus: [m0, m1, m2],
                log_w: [0.45_f64.ln(), 0.35_f64.ln(), 0.20_f64.ln()],
                nu,
                inv_var,
                log_norm,
            }
        }
    }

    impl Target for StudentTMix10D {
        fn dim(&self) -> usize {
            10
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut terms = [0.0_f64; 3];
            for k in 0..3 {
                let q: f64 = x
                    .iter()
                    .zip(&self.mus[k])
                    .map(|(xi, mi)| (xi - mi) * (xi - mi) * self.inv_var)
                    .sum();
                terms[k] =
                    self.log_w[k] + self.log_norm - 0.5 * (self.nu + 10.0) * (q / self.nu).ln_1p();
            }
            log_sum_exp(&terms)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mut terms = [0.0_f64; 3];
            let mut q_vals = [0.0_f64; 3];
            for k in 0..3 {
                let q: f64 = x
                    .iter()
                    .zip(&self.mus[k])
                    .map(|(xi, mi)| (xi - mi) * (xi - mi) * self.inv_var)
                    .sum();
                q_vals[k] = q;
                terms[k] =
                    self.log_w[k] + self.log_norm - 0.5 * (self.nu + 10.0) * (q / self.nu).ln_1p();
            }
            let lse = log_sum_exp(&terms);
            grad.fill(0.0);
            for k in 0..3 {
                let resp = (terms[k] - lse).exp();
                let factor = -resp * (self.nu + 10.0) / (self.nu + q_vals[k]) * self.inv_var;
                for j in 0..10 {
                    grad[j] += factor * (x[j] - self.mus[k][j]);
                }
            }
            lse
        }
    }

    let target = StudentTMix10D::new();
    for seed in 1_u64..=5 {
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            max_evals: 500_000,
            seed,
            parallel_chains: true,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "seed={seed} abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "seed={seed} unexpected kernel {:?}",
            out.diagnostics.kernel
        );
        assert!(
            out.diagnostics.total_evals < 25_000,
            "seed={seed} total_evals={} too high",
            out.diagnostics.total_evals
        );
        let mut min_ess = f64::INFINITY;
        let mut max_rhat = 0.0_f64;
        for j in 0..10 {
            let series: Vec<Vec<f64>> = out
                .chains
                .iter()
                .map(|ch| ch.iter().map(|d| d[j]).collect())
                .collect();
            let refs: Vec<&[f64]> = series.iter().map(Vec::as_slice).collect();
            let (rhat_res, ess) = rank_split_rhat_and_bulk_ess(&refs);
            min_ess = min_ess.min(ess);
            max_rhat = max_rhat.max(rhat_res.value);
        }
        assert!(
            min_ess > 1_500.0,
            "seed={seed} thin={} min_ess={min_ess:.1} (expected > 1500)",
            out.diagnostics.thin
        );
        assert!(
            max_rhat < 1.03,
            "seed={seed} thin={} max_rhat={max_rhat:.4}",
            out.diagnostics.thin
        );
        // Verify all three mixture components match expected proportions [0.45, 0.35, 0.20].
        let mut counts = [0_usize; 3];
        let mut total = 0_usize;
        for ch in &out.chains {
            for x in ch {
                let best_k = (0..3)
                    .min_by(|&a, &b| {
                        let da: f64 = x
                            .iter()
                            .zip(&target.mus[a])
                            .map(|(xi, mi)| (xi - mi).powi(2))
                            .sum();
                        let db: f64 = x
                            .iter()
                            .zip(&target.mus[b])
                            .map(|(xi, mi)| (xi - mi).powi(2))
                            .sum();
                        da.total_cmp(&db)
                    })
                    .unwrap();
                counts[best_k] += 1;
                total += 1;
            }
        }
        let expected = [0.45, 0.35, 0.20];
        for k in 0..3 {
            let frac = (counts[k] as f64) / (total as f64);
            assert!(
                (frac - expected[k]).abs() < 0.05,
                "seed={seed} mode {k} frac={frac:.3} expected={}",
                expected[k]
            );
        }
    }
}

/// P1 #3 regression: in `run_frozen_student_imh`, delaying one chain before its
/// `BudgetedTarget` guard drops MUST NOT starve a sibling chain out of its
/// `per_chain_evals` allocation (which would truncate both chains).
#[cfg(feature = "parallel")]
#[test]
fn frozen_student_imh_delayed_guard_drop_cannot_starve_sibling_chain() {
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    // 2 chains, cap = 1000 -> `per_chain_evals = 500`, `draws_per_chain = 480`,
    // `burnin_steps = 16`, `thin = 1` -> each chain needs 1 + 16 + 480 = 497 evals <= 500.
    const TARGET_EVALS_PER_CHAIN: usize = 497;

    struct StaggeredGaussian {
        state: Mutex<(Option<std::thread::ThreadId>, usize, usize)>,
        cv: Condvar,
    }

    impl Target for StaggeredGaussian {
        fn dim(&self) -> usize {
            2
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            let tid = std::thread::current().id();
            let mut guard = self.state.lock().unwrap();
            let is_first = match guard.0 {
                Some(first) => first == tid,
                None => {
                    guard.0 = Some(tid);
                    true
                }
            };
            if is_first {
                guard.1 += 1;
                let c0 = guard.1;
                if c0 == TARGET_EVALS_PER_CHAIN {
                    // Wake Chain B while Chain A's `BudgetedTarget` guard is still live,
                    // and hold Chain A here until Chain B finishes its allocation.
                    self.cv.notify_all();
                    let _ = self
                        .cv
                        .wait_timeout_while(guard, Duration::from_millis(500), |st| {
                            st.2 < TARGET_EVALS_PER_CHAIN
                        });
                }
            } else {
                // Wait until Chain A has consumed all 497 evals and is holding its guard live.
                let (mut g, _) = self
                    .cv
                    .wait_timeout_while(guard, Duration::from_millis(500), |st| {
                        st.1 < TARGET_EVALS_PER_CHAIN
                    })
                    .unwrap();
                g.2 += 1;
                if g.2 >= TARGET_EVALS_PER_CHAIN {
                    self.cv.notify_all();
                }
            }
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            grad[0] = -x[0];
            grad[1] = -x[1];
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        }
    }

    let target = StaggeredGaussian {
        state: Mutex::new((None, 0, 0)),
        cv: Condvar::new(),
    };
    let d = 2;
    let chol = vec![1.0, 0.0, 0.0, 1.0];
    let comp =
        StudentTComponent::from_scale(vec![0.0; d], chol.clone(), 30.0, ChartScale::StudentScale)
            .expect("student-t component");
    let proposal = StudentTMixture::new(vec![comp], &[1.0]).expect("student-t mixture");
    let plan = FrozenImhPlan {
        proposal,
        rescue_chols: vec![chol],
        rescue_weights: vec![1.0],
        fallback_center: vec![0.0; d],
        nu_hat: 30.0,
        nu_cons: 30.0,
        pilot_rel_ess: 0.99,
        pilot_imh_accept: 0.99,
        pilot_max_lw_excess: 1.0,
        pilot_k_hat: 0.0,
        skew_tilted: false,
    };
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 480,
        parallel_chains: true,
        seed: 42,
        ..CascadeConfig::default()
    };
    let budget = EvalBudget::new(1_000);
    let mut diag = CascadeDiagnostics::default();
    let (chains, _lw, abstain) = run_frozen_student_imh(
        &target,
        &plan,
        &cfg,
        &budget,
        None,
        Stopwatch::start(),
        None,
        &mut diag,
    )
    .expect("FrozenStudentImh should succeed");
    assert!(abstain.is_none(), "unexpected abstain: {abstain:?}");
    assert_eq!(chains.len(), 2);
    assert_eq!(
        diag.draws_per_chain, 480,
        "sibling chain was starved of its per_chain_evals allocation"
    );
    assert!(budget.used() <= 1_000);
}

#[test]
fn frozen_student_imh_skew_t_edgeworth_improves_unimodal_log_gamma_and_skew_normal_e2e() {
    use crate::target::FnTarget;
    use numenomics_core::special::{digamma, lgamma, normal_lcdf};
    use numenomics_diag::rhat::rank_split_rhat;

    // 1. 1D Log-Gamma(alpha=1.5) & 4D Log-Gamma(alpha=2.5) (`x_i = log G_i`, `G_i ~ Gamma(alpha, 1)`):
    //    exact mean = digamma(alpha), exact var = trigamma(alpha)
    //    (`trigamma(1.5) = pi^2/2 - 4`, `trigamma(2.5) = trigamma(1.5) - 1 / 1.5^2`).
    let trigamma_1_5 = 0.5 * std::f64::consts::PI * std::f64::consts::PI - 4.0;
    for &(d, alpha, exact_lg_var) in &[
        (1_usize, 1.5_f64, trigamma_1_5),
        (4_usize, 2.5_f64, trigamma_1_5 - 1.0 / (1.5 * 1.5)),
    ] {
        let exact_lg_mean = digamma(alpha);
        let lg_const = -lgamma(alpha);
        let target = FnTarget::new(
            d,
            move |x: &[f64]| x.iter().map(|&xi| alpha * xi - xi.exp() + lg_const).sum(),
            move |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    let ex = xi.exp();
                    lp += alpha * xi - ex + lg_const;
                    *gi = alpha - ex;
                }
                lp
            },
        );

        // Compare held-out symmetric Student-t vs Skew-t Edgeworth proposal directly on the
        // exact same held-out evaluation split to verify strictly higher rel_ess and imh_accept.
        let mode = vec![alpha.ln(); d];
        let mut lap_chol = vec![0.0_f64; d * d];
        for i in 0..d {
            lap_chol[i * d + i] = 1.0 / alpha.sqrt();
        }
        let nu_d = (5.0 + 1.5 * ((d - 1) as f64)).min(15.0);
        let sym_comp =
            StudentTComponent::from_scale(mode, lap_chol, nu_d, ChartScale::LaplacePrecision)
                .unwrap();
        let tilt = crate::cascade::multichart_tail::fit_skew_cubic_tilt(
            &target,
            &sym_comp.center,
            &sym_comp.chol,
            crate::cascade::multichart_tail::DEFAULT_SKEW_FIT_EPS,
            crate::cascade::multichart_tail::DEFAULT_SKEW_TILT_DELTA,
            crate::cascade::multichart_tail::DEFAULT_SKEW_TILT_GAMMA,
        )
        .expect("log-Gamma must yield non-negligible skew cubic tilt");
        let skew_comp = sym_comp.clone().with_skew_tilt(tilt).unwrap();
        let sym_mix = StudentTMixture::new(vec![sym_comp], &[1.0]).unwrap();
        let skew_mix = StudentTMixture::new(vec![skew_comp], &[1.0]).unwrap();
        let eval_ess_acc = |mix: &StudentTMixture, stream_id: u64| -> (f64, f64) {
            let mut rng = crate::sampling::stream(
                101,
                numenomics_core::rng::PhaseDomain::Pilot,
                stream_id,
                crate::sampling::StreamTag::Proposal,
                0,
            );
            let n = 1_000_usize;
            let mut lws = Vec::with_capacity(n);
            let mut buf = vec![0.0_f64; d];
            for _ in 0..n {
                let lq = mix.sample_with_log_density_into(&mut rng, &mut buf);
                lws.push(target.log_density(&buf) - lq);
            }
            let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = lws.iter().map(|lw| (lw - lw_max).exp()).collect();
            let sw: f64 = w.iter().sum();
            let sw2: f64 = w.iter().map(|v| v * v).sum();
            let rel_ess = (sw * sw / sw2) / (n as f64);
            let acc = empirical_stationary_imh_accept(&lws);
            (rel_ess, acc)
        };
        let (sym_ess, sym_acc) = eval_ess_acc(&sym_mix, 1);
        let (skew_ess, skew_acc) = eval_ess_acc(&skew_mix, 2);
        assert!(
            skew_ess > sym_ess * 1.10 && skew_acc > sym_acc + 0.05,
            "d={d} log-Gamma: Skew-t (ess={skew_ess:.3}, acc={skew_acc:.3}) must strictly beat \
             symmetric Student-t (ess={sym_ess:.3}, acc={sym_acc:.3})"
        );

        // End-to-end `run_cascade`: routes to `FrozenStudentImh` with `skew_t=true`, achieves
        // R-hat < 1.02, accurate posterior mean & variance, and respects EvalBudget.
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 800,
            max_evals: 20_000,
            seed: 42,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "d={d} log-Gamma abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "d={d} log-Gamma should route to FrozenStudentImh, got {:?}, notes={:?}",
            out.diagnostics.kernel,
            out.diagnostics.notes
        );
        assert!(
            out.diagnostics
                .notes
                .iter()
                .any(|n| n.contains("skew_t=true")),
            "d={d} log-Gamma should log skew_t=true, got {:?}",
            out.diagnostics.notes
        );
        assert!(
            out.diagnostics.total_evals <= 20_000,
            "d={d} log-Gamma exceeded max_evals: {}",
            out.diagnostics.total_evals
        );
        let n_tot = (cfg.n_chains * cfg.draws_per_chain) as f64;
        for coord in 0..d {
            let per_chain: Vec<Vec<f64>> = out
                .chains
                .iter()
                .map(|ch| ch.iter().map(|draw| draw[coord]).collect())
                .collect();
            let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
            let rhat = rank_split_rhat(&refs).value;
            assert!(rhat < 1.02, "d={d} coord {coord}: R-hat={rhat:.4} >= 1.02");
            let mean: f64 = per_chain.iter().flatten().sum::<f64>() / n_tot;
            let var: f64 = per_chain
                .iter()
                .flatten()
                .map(|&v| (v - mean).powi(2))
                .sum::<f64>()
                / n_tot;
            assert!(
                (mean - exact_lg_mean).abs() < 0.08,
                "d={d} coord {coord}: mean={mean:.4} vs exact={exact_lg_mean:.4}"
            );
            assert!(
                (var - exact_lg_var).abs() < 0.15,
                "d={d} coord {coord}: var={var:.4} vs exact={exact_lg_var:.4}"
            );
        }
    }

    // 2. 1D Skew-Normal(alpha=3.0) & 4D Skew-Normal(alpha=2.0): exact mean & variance parity.
    let sn_log_const = 2.0_f64.ln() - numenomics_core::special::HALF_LN_2PI;
    for &(d_sn, sn_alpha) in &[(1_usize, 3.0_f64), (4_usize, 2.0_f64)] {
        let delta_sn = sn_alpha / (1.0 + sn_alpha * sn_alpha).sqrt();
        let exact_sn_mean = delta_sn * (2.0 / std::f64::consts::PI).sqrt();
        let exact_sn_var = 1.0 - 2.0 * delta_sn * delta_sn / std::f64::consts::PI;
        let sn_target = FnTarget::new(
            d_sn,
            move |x: &[f64]| {
                x.iter()
                    .map(|&xi| sn_log_const - 0.5 * xi * xi + normal_lcdf(sn_alpha * xi))
                    .sum()
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    let ax = sn_alpha * xi;
                    let lcdf = normal_lcdf(ax);
                    let lpdf = -numenomics_core::special::HALF_LN_2PI - 0.5 * ax * ax;
                    lp += sn_log_const - 0.5 * xi * xi + lcdf;
                    let ratio = if lcdf.is_finite() {
                        (lpdf - lcdf).exp()
                    } else {
                        -ax
                    };
                    *gi = -xi + sn_alpha * ratio;
                }
                lp
            },
        );
        let cfg_sn = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 800,
            max_evals: 25_000,
            seed: 55,
            ..CascadeConfig::default()
        };
        let out_sn = run_cascade(&sn_target, &cfg_sn);
        assert!(
            !out_sn.abstained,
            "d={d_sn} skew-normal abstained: {:?}",
            out_sn.abstain_reason
        );
        assert_eq!(
            out_sn.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "d={d_sn} skew-normal should route to FrozenStudentImh, got {:?}, notes={:?}",
            out_sn.diagnostics.kernel,
            out_sn.diagnostics.notes
        );
        assert!(
            out_sn
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("skew_t=true")),
            "d={d_sn} skew-normal should use skew_t=true, got {:?}",
            out_sn.diagnostics.notes
        );
        assert!(out_sn.diagnostics.total_evals <= 25_000);
        let n_sn = (cfg_sn.n_chains * cfg_sn.draws_per_chain) as f64;
        for coord in 0..d_sn {
            let per_chain: Vec<Vec<f64>> = out_sn
                .chains
                .iter()
                .map(|ch| ch.iter().map(|draw| draw[coord]).collect())
                .collect();
            let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
            let rhat = rank_split_rhat(&refs).value;
            assert!(
                rhat < 1.02,
                "d={d_sn} skew-normal coord {coord}: R-hat={rhat:.4} >= 1.02"
            );
            let mean: f64 = per_chain.iter().flatten().sum::<f64>() / n_sn;
            let var: f64 = per_chain
                .iter()
                .flatten()
                .map(|&v| (v - mean).powi(2))
                .sum::<f64>()
                / n_sn;
            assert!(
                (mean - exact_sn_mean).abs() < 0.06,
                "d={d_sn} skew-normal coord {coord}: mean={mean:.4} vs exact={exact_sn_mean:.4}"
            );
            assert!(
                (var - exact_sn_var).abs() < 0.08,
                "d={d_sn} skew-normal coord {coord}: var={var:.4} vs exact={exact_sn_var:.4}"
            );
        }
    }
}

#[test]
fn frozen_student_imh_skew_t_regression_zero_extra_evals_and_clean_declines() {
    use crate::target::FnTarget;
    // 1. Symmetric Student-t_3 (4D): symmetric pilot hits near-optimal fast path (`skew_t=false`),
    //    never fitting the cubic tensor.
    let nu = 3.0_f64;
    let d_sym = 4_usize;
    let sym_t = FnTarget::new(
        d_sym,
        move |x: &[f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            -0.5 * (nu + d_sym as f64) * (r2 / nu).ln_1p()
        },
        move |x: &[f64], g: &mut [f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let factor = -(nu + d_sym as f64) / (nu + r2);
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = factor * xi;
            }
            -0.5 * (nu + d_sym as f64) * (r2 / nu).ln_1p()
        },
    );
    let out_sym = run_cascade(
        &sym_t,
        &CascadeConfig {
            n_chains: 2,
            draws_per_chain: 200,
            seed: 42,
            ..CascadeConfig::default()
        },
    );
    assert_eq!(
        out_sym.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh)
    );
    assert!(
        out_sym
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("skew_t=false")),
        "symmetric Student-t must keep skew_t=false (zero extra cubic-fit evals), got {:?}",
        out_sym.diagnostics.notes
    );

    // 2. High-dimension skewed unimodal (`d = 10 > MAX_SKEW_FIT_DIM = 8`): must NOT route to
    //    `FrozenStudentImh` via Skew-t Edgeworth.
    let alpha = 1.5_f64;
    let lg10 = FnTarget::new(
        10,
        move |x: &[f64]| x.iter().map(|&xi| alpha * xi - xi.exp()).sum(),
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                let ex = xi.exp();
                lp += alpha * xi - ex;
                *gi = alpha - ex;
            }
            lp
        },
    );
    let out_lg10 = run_cascade(
        &lg10,
        &CascadeConfig {
            n_chains: 2,
            draws_per_chain: 100,
            seed: 42,
            ..CascadeConfig::default()
        },
    );
    assert_ne!(
        out_lg10.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "d=10 > 8 skewed log-Gamma must NOT trigger Skew-t FrozenStudentImh"
    );

    // 3. Tight EvalBudget cap on 4D log-Gamma must never be exceeded.
    let lg4 = FnTarget::new(
        4,
        move |x: &[f64]| x.iter().map(|&xi| alpha * xi - xi.exp()).sum(),
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                let ex = xi.exp();
                lp += alpha * xi - ex;
                *gi = alpha - ex;
            }
            lp
        },
    );
    for cap in [120_usize, 600_usize] {
        let out_cap = run_cascade(
            &lg4,
            &CascadeConfig {
                n_chains: 2,
                draws_per_chain: 100,
                max_evals: cap,
                seed: 19,
                ..CascadeConfig::default()
            },
        );
        assert!(
            out_cap.diagnostics.total_evals <= cap as u64,
            "cap={cap}: total_evals={} exceeded EvalBudget",
            out_cap.diagnostics.total_evals
        );
    }

    // 4. Heavy-tailed skewed unimodal 4D Student-t_4 (Wang-Boyer-Genton tilted target):
    //    passes the heavy-tail radial probe, upgrades from symmetric Student-t to Skew-t
    //    Edgeworth (`skew_t=true`), and recovers accurate posterior moments with R-hat < 1.02.
    let d_ht = 4_usize;
    let chol_ht = vec![
        1.0, 0.0, 0.0, 0.0, //
        0.2, 0.9, 0.0, 0.0, //
        0.0, 0.15, 1.1, 0.0, //
        -0.1, 0.0, 0.2, 0.95,
    ];
    let mut packed_ht =
        vec![0.0_f64; crate::cascade::multichart_tail::SkewCubicTilt::num_packed_triples(d_ht)];
    packed_ht[0] = 2.4; // T_{000}
    packed_ht[10] = -2.0; // T_{111}
    let tilt_ht = crate::cascade::multichart_tail::SkewCubicTilt::from_packed_tensor(
        d_ht, &packed_ht, 0.08, 0.25,
    )
    .unwrap();
    let truth_comp = StudentTComponent::new(vec![0.0; d_ht], chol_ht, 4.0)
        .unwrap()
        .with_skew_tilt(tilt_ht)
        .unwrap();
    let truth_lp = truth_comp.clone();
    let truth_lpg = truth_comp.clone();
    let ht_target = FnTarget::new(
        d_ht,
        move |x: &[f64]| truth_lp.log_density(x),
        move |x: &[f64], g: &mut [f64]| {
            let (lp, grad) = truth_lpg.log_density_grad(x);
            g.copy_from_slice(&grad);
            lp
        },
    );
    let out_ht = run_cascade(
        &ht_target,
        &CascadeConfig {
            n_chains: 4,
            draws_per_chain: 800,
            max_evals: 20_000,
            seed: 73,
            ..CascadeConfig::default()
        },
    );
    assert!(
        !out_ht.abstained,
        "heavy-tail skew-t abstained: {:?}",
        out_ht.abstain_reason
    );
    assert_eq!(
        out_ht.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh)
    );
    assert!(
        out_ht
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("skew_t=true")),
        "heavy-tail skewed Student-t_4 should upgrade to skew_t=true, got {:?}",
        out_ht.diagnostics.notes
    );
    // Exact reference mean via direct i.i.d. draws from `truth_comp`.
    let mut ref_rng = crate::sampling::stream(
        999,
        numenomics_core::rng::PhaseDomain::Production,
        0,
        crate::sampling::StreamTag::Proposal,
        0,
    );
    let n_ref = 30_000_usize;
    let mut ref_mean = [0.0_f64; 4];
    let mut buf = [0.0_f64; 4];
    for _ in 0..n_ref {
        truth_comp.sample_with_log_density_into(&mut ref_rng, &mut buf);
        for j in 0..d_ht {
            ref_mean[j] += buf[j] / (n_ref as f64);
        }
    }
    let n_ht = (out_ht.n_chains() * out_ht.draws_per_chain()) as f64;
    for coord in 0..d_ht {
        let per_chain: Vec<Vec<f64>> = out_ht
            .chains
            .iter()
            .map(|ch| ch.iter().map(|draw| draw[coord]).collect())
            .collect();
        let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
        let rhat = numenomics_diag::rhat::rank_split_rhat(&refs).value;
        assert!(rhat < 1.02, "ht skew-t coord {coord}: R-hat={rhat:.4}");
        let mean: f64 = per_chain.iter().flatten().sum::<f64>() / n_ht;
        assert!(
            (mean - ref_mean[coord]).abs() < 0.12,
            "ht skew-t coord {coord}: mean={mean:.4} vs ref={:.4}",
            ref_mean[coord]
        );
    }
}

#[test]
fn frozen_student_imh_rejects_symmetric_tied_weight_missed_mode_mixture() {
    use std::sync::Mutex;

    use crate::cascade::engine::frozen_imh::eval_frozen_imh_pilot;
    use crate::cascade::plan::BudgetedTarget;
    use crate::target::FnTarget;

    // Constant-offset missed-mode mixture `pi(x) = 0.5 * q(x) + 0.5 * q_far(x)`: every draw from
    // the symmetric proposal `q` yields exact constant tied log-weights `lws[i] == ln(0.5)`
    // (`rel_ess == 1.0`, `imh_accept == 1.0`, tied PSIS `k_hat = +inf`). With
    // `allow_flat_tied_khat = false`, the symmetric pilot MUST be rejected!
    let d = 4_usize;
    let mut chol = vec![0.0_f64; d * d];
    for i in 0..d {
        chol[i * d + i] = 1.0;
    }
    let q_comp = StudentTComponent::new(vec![0.0; d], chol, 3.0).unwrap();
    let q_mix = StudentTMixture::new(vec![q_comp], &[1.0]).unwrap();
    // Pre-record exact `lq` values produced by `eval_frozen_imh_pilot`'s RNG stream so `lp - lq`
    // is bit-identically `ln(0.5)` (zero 1-ULP `dot(z,z)/w` vs `dot(u,u)` jitter).
    let mut pre_rng = sampling::stream(42, PhaseDomain::Pilot, 98, StreamTag::Proposal, 0);
    let mut pre_buf = vec![0.0_f64; d];
    let exact_lqs: Vec<f64> = (0..96)
        .map(|_| q_mix.sample_with_log_density_into(&mut pre_rng, &mut pre_buf))
        .collect();
    let idx = Mutex::new(0_usize);
    let lqs_lp = exact_lqs.clone();
    let missed_mode_target = FnTarget::new(
        d,
        move |_x: &[f64]| {
            let mut k = idx.lock().unwrap();
            let lq = lqs_lp[*k % lqs_lp.len()];
            *k += 1;
            // Exact constant-offset unnormalized log-density (e.g. `log(0.5 q + 0.5 q_far) - ln 0.5`):
            // `lp - lq == 0.0` bit-identically across all 96 draws -> tied PSIS `k_hat = +inf`.
            lq
        },
        move |_x: &[f64], g: &mut [f64]| {
            g.fill(0.0);
            0.0
        },
    );
    let budget = EvalBudget::new(u64::MAX);
    let guard = BudgetedTarget::new(&missed_mode_target, &budget, u64::MAX, u64::MAX, None);
    let mut rng = sampling::stream(42, PhaseDomain::Pilot, 98, StreamTag::Proposal, 0);
    let sym_pilot = eval_frozen_imh_pilot(&q_mix, &guard, &mut rng, false)
        .expect("pilot should produce metrics");
    assert!((sym_pilot.rel_ess - 1.0).abs() < 1e-12);
    assert!((sym_pilot.imh_accept - 1.0).abs() < 1e-12);
    assert!(
        !sym_pilot.k_hat.is_finite(),
        "expected tied-weight infinite k_hat, got {}",
        sym_pilot.k_hat
    );
    assert!(
        !sym_pilot.admitted,
        "symmetric missed-mode constant-offset mixture MUST be rejected (no flat-weight bypass)"
    );
    // Contrast: with `allow_flat_tied_khat = true` (only enabled for gradient-validated Skew-t),
    // the flat-weight guard admits the exact-match pilot.
    let mut rng2 = sampling::stream(42, PhaseDomain::Pilot, 98, StreamTag::Proposal, 0);
    let validated_pilot = eval_frozen_imh_pilot(&q_mix, &guard, &mut rng2, true)
        .expect("pilot should produce metrics");
    assert!(validated_pilot.admitted);
}

#[test]
fn frozen_student_imh_skew_t_zero_extra_evals_exact_budget_and_trap_shape_rejects() {
    use crate::cascade::engine::frozen_imh::try_admit_frozen_student_imh;
    use crate::cascade::engine::scout::DiscoveredBasin;
    use crate::target::FnTarget;

    // 1. Near-optimal symmetric 4D Student-t_3: `try_admit_frozen_student_imh` hits the
    //    `sym_near_optimal` fast path and spends EXACTLY `16 (probe) + 12 (grad gate) + 96 (pilot) = 124`
    //    evaluations — ZERO Skew-t cubic-fit (33), mid-field grad (16), or 2nd-pilot (96) evals!
    let d = 4_usize;
    let nu = 3.0_f64;
    let sym_t = FnTarget::new(
        d,
        move |x: &[f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            -0.5 * (nu + d as f64) * (r2 / nu).ln_1p()
        },
        move |x: &[f64], g: &mut [f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let factor = -(nu + d as f64) / (nu + r2);
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = factor * xi;
            }
            -0.5 * (nu + d as f64) * (r2 / nu).ln_1p()
        },
    );
    let lap_s = (nu / (nu + d as f64)).sqrt();
    let mut lap_chol = vec![0.0_f64; d * d];
    for i in 0..d {
        lap_chol[i * d + i] = lap_s;
    }
    let basin = DiscoveredBasin {
        mode: vec![0.0; d],
        mode_lp: 0.0,
        diag_scale: vec![lap_s; d],
        local_chol: Some(lap_chol),
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged: true,
    };
    let budget_sym = EvalBudget::new(u64::MAX);
    let plan = try_admit_frozen_student_imh(
        &sym_t,
        &[basin],
        None,
        &budget_sym,
        u64::MAX,
        None,
        42,
        false,
    )
    .expect("symmetric 4D t_3 must be admitted");
    assert!(!plan.skew_tilted);
    assert_eq!(
        budget_sym.used(),
        124,
        "expected exactly 124 evals (16 probe + 12 grad gate + 96 sym pilot, 0 Skew-t evals), used {}",
        budget_sym.used()
    );

    // 2. High-dimension skewed unimodal (`d = 10 > MAX_SKEW_FIT_DIM = 8`): declines right after
    //    `probe_affine_radial_score` (`<= 32` evals, zero asymmetry/cubic/pilot evals).
    let d10 = 10_usize;
    let alpha = 2.0_f64;
    let lg10 = FnTarget::new(
        d10,
        move |x: &[f64]| x.iter().map(|&xi| alpha * xi - xi.exp()).sum(),
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                let ex = xi.exp();
                lp += alpha * xi - ex;
                *gi = alpha - ex;
            }
            lp
        },
    );
    let s10 = 1.0 / alpha.sqrt();
    let mut chol10 = vec![0.0_f64; d10 * d10];
    for i in 0..d10 {
        chol10[i * d10 + i] = s10;
    }
    let basin10 = DiscoveredBasin {
        mode: vec![alpha.ln(); d10],
        mode_lp: (d10 as f64) * (alpha * alpha.ln() - alpha),
        diag_scale: vec![s10; d10],
        local_chol: Some(chol10),
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged: true,
    };
    let budget_10 = EvalBudget::new(u64::MAX);
    assert!(
        try_admit_frozen_student_imh(
            &lg10,
            &[basin10],
            None,
            &budget_10,
            u64::MAX,
            None,
            42,
            false,
        )
        .is_none()
    );
    assert!(
        budget_10.used() <= 32,
        "d=10 > 8 must decline immediately after radial probe (<= 32 evals), used {}",
        budget_10.used()
    );

    // 3. Strongly curved 2D Rosenbrock (`b = 25`): rejected cleanly by the tilted mid-field
    //    gradient-residual shape gate before admitting `FrozenStudentImh`.
    let b_rosen = 25.0_f64;
    let rosen2d = FnTarget::new(
        2,
        move |x: &[f64]| -0.5 * (x[0] - 1.0).powi(2) - 0.5 * b_rosen * (x[1] - x[0] * x[0]).powi(2),
        move |x: &[f64], g: &mut [f64]| {
            let r = x[1] - x[0] * x[0];
            g[0] = -(x[0] - 1.0) + 2.0 * b_rosen * r * x[0];
            g[1] = -b_rosen * r;
            -0.5 * (x[0] - 1.0).powi(2) - 0.5 * b_rosen * r * r
        },
    );
    let rosen_basin = DiscoveredBasin {
        mode: vec![1.0, 1.0],
        mode_lp: 0.0,
        diag_scale: vec![1.0, 0.2],
        local_chol: Some(vec![1.0, 0.0, 2.0, 0.2]),
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged: true,
    };
    let budget_rosen = EvalBudget::new(u64::MAX);
    assert!(
        try_admit_frozen_student_imh(
            &rosen2d,
            &[rosen_basin],
            None,
            &budget_rosen,
            u64::MAX,
            None,
            42,
            false,
        )
        .is_none(),
        "curved 2D Rosenbrock (b=25) must be declined by Skew-t shape/pilot gates"
    );
}

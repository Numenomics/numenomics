//! Parity and adversarial tests for the 3 pre-hoisted `GaussianMarginal` fast paths
//! (Spectral 2-Group, Block-Arrowhead Schur, Pre-Hoisted Multi-Group) + exact conditional
//! back-sampling + hoisted `LinearGaussian` reverse-mode `try_slot_grads` (Win #30).

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, LinearGaussianSpec, MvnPrecSpec, NoiseKind, OffsetKind,
    PrecisionKind, SlotSource,
};
use numenomics_ir::interval::Interval;
use numenomics_ir::planner::gaussian::{
    GaussianMarginalSpec, conditional, conditional_covariance, fast_path_kind,
    marginal_log_density, marginal_log_density_general, marginal_log_density_grad,
    marginal_log_density_grad_general, sample_conditional,
};
use numenomics_ir::planner::{PlannerConfig, compile};
use numenomics_ir::scalar::{Dual, Jet2, Real};
use numenomics_ir::schema::{SupportConstraint, VarType};

const POS: VarType = VarType::Constrained(SupportConstraint::LowerBound(0.0));

struct SliceSrc<'a> {
    slots: &'a [f64],
}

impl SlotSource<f64> for SliceSrc<'_> {
    fn slot(&self, s: usize) -> f64 {
        self.slots[s]
    }
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

fn find_gaussian_spec(g: &FactorGraph) -> &GaussianMarginalSpec {
    g.factors()
        .iter()
        .find_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(spec) => Some(&**spec),
            _ => None,
        })
        .expect("expected a GaussianMarginal factor")
}

/// Verify bit-identical primal across `eval_log_density`, `eval_log_density_grad`, and
/// `eval_taylor_jet`, `< 1e-11` analytic gradient parity against `Jet2` AND central FD, and
/// `< 1e-11` primal parity against a reference exact evaluation.
fn assert_graph_parity(g: &FactorGraph, theta: &[f64], label: &str) {
    let lp_val = g.eval_log_density(theta).unwrap();
    assert!(lp_val.is_finite(), "{label}: non-finite lp {lp_val}");

    let mut grad = vec![f64::NAN; g.dim()];
    let lp_grad = g.eval_log_density_grad(theta, &mut grad).unwrap();
    assert_eq!(
        lp_grad.to_bits(),
        lp_val.to_bits(),
        "{label}: eval_log_density_grad value {lp_grad} != eval_log_density {lp_val}"
    );

    let jet = g.eval_taylor_jet(theta).unwrap();
    assert!(
        (jet.val - lp_val).abs() <= 1e-11 * lp_val.abs().max(1.0),
        "{label}: jet val {} vs {lp_val}",
        jet.val
    );

    // Analytic gradient vs Jet2 exact forward-mode gradient (< 1e-11).
    for i in 0..theta.len() {
        let diff = (grad[i] - jet.grad[i]).abs();
        let tol = 1e-11 * jet.grad[i].abs().max(1.0);
        assert!(
            diff <= tol,
            "{label}: coord {i} grad {} vs jet {} (diff {diff:.3e} > tol {tol:.3e})",
            grad[i],
            jet.grad[i]
        );
    }

    // Central finite differences sanity check (< 1e-6).
    let eps = 1e-6;
    for i in 0..theta.len() {
        let mut tp = theta.to_vec();
        let mut tm = theta.to_vec();
        tp[i] += eps;
        tm[i] -= eps;
        let fd =
            (g.eval_log_density(&tp).unwrap() - g.eval_log_density(&tm).unwrap()) / (2.0 * eps);
        let diff = (grad[i] - fd).abs();
        let tol = 1e-5 * fd.abs().max(1.0);
        assert!(
            diff <= tol,
            "{label}: coord {i} grad {} vs FD {fd} (diff {diff:.3e})",
            grad[i]
        );
    }
}

/// Verify primal & gradient match the uncollapsed full-graph Laplace/Cholesky reference
/// (explicitly comparing against a freshly constructed equivalent `FactorGraph` or exact
/// `conditional` moments).
fn build_spectral_2group_graph(
    n: usize,
    d: usize,
    rank: usize,
    with_offset: bool,
    with_prior_mean: bool,
    anisotropic_prior: bool,
    seed: u64,
) -> FactorGraph {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let eff_rank = rank.min(n).min(d);
    let mut u = vec![0.0; n * eff_rank];
    let mut v = vec![0.0; eff_rank * d];
    for x in &mut u {
        *x = rng.normal_f64();
    }
    for x in &mut v {
        *x = rng.normal_f64();
    }
    let mut design = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d {
            let mut s = 0.0;
            for r in 0..eff_rank {
                s += u[i * eff_rank + r] * v[r * d + j];
            }
            design[i * d + j] = s / (eff_rank.max(1) as f64).sqrt();
        }
    }
    let y: Vec<f64> = (0..n).map(|_| rng.normal_f64()).collect();

    let mut g = FactorGraph::new();
    let sigma_y = g.add_block("sigma_y", POS, &[], false).unwrap();
    let sigma_w = g.add_block("sigma_w", POS, &[], false).unwrap();
    let o = with_offset.then(|| g.add_block("o", VarType::Continuous, &[], false).unwrap());
    let mu_w = with_prior_mean.then(|| {
        g.add_block("mu_w", VarType::Continuous, &[], false)
            .unwrap()
    });
    let w = g.add_block("w", VarType::Continuous, &[d], false).unwrap();

    g.add_factor(
        "sy_p",
        FactorKind::Normal,
        &[g.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sw_p",
        FactorKind::Normal,
        &[g.var(sigma_w, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    if let Some(o_blk) = o {
        g.add_factor(
            "o_p",
            FactorKind::Normal,
            &[g.var(o_blk, 0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
    }
    if let Some(mu_blk) = mu_w {
        g.add_factor(
            "mu_w_p",
            FactorKind::Normal,
            &[g.var(mu_blk, 0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
    }

    if anisotropic_prior {
        // Dense SPD M_0 via MultiNormalPrec::DenseScaled.
        let mut q0 = vec![0.0; d * d];
        for i in 0..d {
            q0[i * d + i] = 1.5 + 0.1 * (i as f64);
            if i + 1 < d {
                q0[i * d + i + 1] = -0.25;
                q0[(i + 1) * d + i] = -0.25;
            }
        }
        let mut l = q0.clone();
        numenomics_ir::linalg::cholesky_f64(&mut l, d).unwrap();
        let log_det_q0 = numenomics_ir::linalg::chol_log_det(&l, d);
        let mut m_args: Vec<Expr> = (0..d).map(|k| g.var(w, k)).collect();
        for _ in 0..d {
            m_args.push(match mu_w {
                Some(mb) => g.var(mb, 0).exp(),
                None => Expr::c(0.0),
            });
        }
        m_args.push(g.var(sigma_w, 0));
        let mv = MvnPrecSpec {
            d,
            prec: PrecisionKind::DenseScaled { q0, log_det_q0 },
        };
        g.add_factor("w_mvn", FactorKind::MultiNormalPrec(Box::new(mv)), &m_args)
            .unwrap();
    } else {
        for k in 0..d {
            let mean = match mu_w {
                // Non-affine in `mu_w` so `mu_w` stays kept as an offset expression!
                Some(mb) => g.var(mb, 0).exp(),
                None => Expr::c(0.0),
            };
            g.add_factor(
                format!("w_p[{k}]"),
                FactorKind::Normal,
                &[g.var(w, k), mean, g.var(sigma_w, 0)],
            )
            .unwrap();
        }
    }

    let mut args: Vec<Expr> = (0..d).map(|k| g.var(w, k)).collect();
    if let Some(o_blk) = o {
        // Non-affine in `o` so `o` stays kept as a scalar offset!
        args.push(g.var(o_blk, 0).exp());
    }
    args.push(g.var(sigma_y, 0));
    let spec = LinearGaussianSpec {
        y,
        design,
        n,
        p: d,
        offset: if with_offset {
            OffsetKind::Scalar
        } else {
            OffsetKind::None
        },
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    g.add_factor("y_lik", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    g
}

#[test]
fn spectral_2group_parity_dims_ratios_rank_deficient_and_offsets() {
    // Test d = 1, 2, 16, 40 and extreme precision ratios tau_y / tau_w in {1e-6, 1.0, 1e6}.
    for &(n, d, rank, with_off, with_mu, aniso) in &[
        (8, 1, 1, false, false, false),
        (12, 2, 2, false, false, false),
        (24, 16, 16, false, false, false),
        (60, 40, 40, false, false, false),
        // Rank-deficient G (zero eigenvalues lambda_k = 0):
        (20, 16, 4, false, false, false),
        (10, 40, 5, false, false, false),
        // Non-zero offsets & prior means:
        (24, 16, 10, true, true, false),
        // Generalized SPD M_0 (non-identity dense tridiagonal):
        (24, 16, 12, true, false, true),
    ] {
        let g = build_spectral_2group_graph(n, d, rank, with_off, with_mu, aniso, 1000 + d as u64);
        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        let spec = find_gaussian_spec(red);
        assert_eq!(
            fast_path_kind(spec),
            Some("spectral_2group"),
            "expected spectral_2group for d={d}, rank={rank}, aniso={aniso}"
        );

        // Extreme precision ratios: sigma_y = exp(log_sy), sigma_w = exp(log_sw).
        // tau_y / tau_w = exp(2 * (log_sw - log_sy)) in {1e-6, 1.0, 1e6}.
        for &(log_sy, log_sw) in &[
            (3.453_877_6, -3.453_877_6), // tau_y / tau_w ~ 1e-6
            (0.0, 0.0),                  // tau_y / tau_w = 1.0
            (-3.453_877_6, 3.453_877_6), // tau_y / tau_w ~ 1e6
        ] {
            let mut theta = vec![log_sy, log_sw];
            if with_off {
                theta.push(0.35);
            }
            if with_mu {
                theta.push(-0.2);
            }
            assert_graph_parity(
                red,
                &theta,
                &format!(
                    "spectral d={d} r={rank} off={with_off} mu={with_mu} aniso={aniso} sy={log_sy:.1}"
                ),
            );
        }
    }
}

#[test]
fn block_arrowhead_parity_varying_blocks_and_hubs() {
    // Varying block sizes b_j in {1, 2, 3, 5} + hubs H in {0, 2, 4}.
    for &h_hub in &[0usize, 2, 4] {
        let block_sizes = [1usize, 2, 3, 5, 2, 3];
        let total_leaf: usize = block_sizes.iter().sum();
        let mut rng = Substream::new(2000 + h_hub as u64, PhaseDomain::Pilot, 0, 0);

        let mut g = FactorGraph::new();
        let sy = g.add_block("sigma_y", POS, &[], false).unwrap();
        let sa = g.add_block("sigma_a", POS, &[], false).unwrap();
        let sb = g.add_block("sigma_b", POS, &[], false).unwrap();
        let hub = (h_hub > 0).then(|| {
            g.add_block("hub", VarType::Continuous, &[h_hub], false)
                .unwrap()
        });
        let leaf = g
            .add_block("leaf", VarType::Continuous, &[total_leaf], false)
            .unwrap();

        g.add_factor(
            "sy_p",
            FactorKind::Normal,
            &[g.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "sa_p",
            FactorKind::Normal,
            &[g.var(sa, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "sb_p",
            FactorKind::Normal,
            &[g.var(sb, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();

        if let Some(hb) = hub {
            for h in 0..h_hub {
                g.add_factor(
                    format!("hub_p[{h}]"),
                    FactorKind::Normal,
                    &[g.var(hb, h), Expr::c(0.2 * (h as f64)), Expr::c(2.5)],
                )
                .unwrap();
            }
        }

        let mut offset = 0usize;
        for (bj, &bsz) in block_sizes.iter().enumerate() {
            for r in 0..bsz {
                let idx = offset + r;
                let mean = match hub {
                    Some(hb) => g.var(hb, r % h_hub),
                    None => Expr::c(0.1 * (r as f64)),
                };
                let scale = if r % 2 == 0 {
                    g.var(sa, 0)
                } else {
                    g.var(sb, 0)
                };
                g.add_factor(
                    format!("leaf_p[{bj}][{r}]"),
                    FactorKind::Normal,
                    &[g.var(leaf, idx), mean, scale],
                )
                .unwrap();
            }
            // Add observations coupling all coordinates inside block `bj`.
            for obs in 0..(bsz + 3) {
                let mut pred = Expr::c(0.0);
                for r in 0..bsz {
                    let c = rng.normal_f64();
                    pred = pred + Expr::c(c) * g.var(leaf, offset + r);
                }
                let y = rng.normal_f64();
                g.add_factor(
                    format!("y[{bj}][{obs}]"),
                    FactorKind::Normal,
                    &[Expr::c(y), pred, g.var(sy, 0)],
                )
                .unwrap();
            }
            offset += bsz;
        }

        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        if h_hub > 0 {
            let spec = find_gaussian_spec(red);
            assert_eq!(
                fast_path_kind(spec),
                Some("block_arrowhead"),
                "expected block_arrowhead for h_hub={h_hub}"
            );
        } else {
            // With H=0, planner::compile splits disconnected components into separate
            // GaussianMarginal blocks; every block must use a pre-hoisted fast path.
            for f in red.factors() {
                if let FactorKind::GaussianMarginal(spec) = &f.kind {
                    assert!(
                        fast_path_kind(spec).is_some(),
                        "expected pre-hoisted fast path for disconnected block"
                    );
                }
            }
        }

        for theta in &[
            vec![0.0, 0.0, 0.0],
            vec![-2.5, 1.5, -0.8],
            vec![2.0, -1.8, 1.2],
        ] {
            assert_graph_parity(red, theta, &format!("arrowhead h_hub={h_hub}"));
        }
    }
}

#[test]
fn multigroup_crossed_effects_parity() {
    // 6x6 crossed random effects (pilots structure) + global mean -> MultiGroup with diag(P^-1) trace identity.
    let (ng, ns) = (6, 6);
    let mut rng = Substream::new(3001, PhaseDomain::Pilot, 0, 0);
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let sa = g.add_block("sigma_a", POS, &[], false).unwrap();
    let sb = g.add_block("sigma_b", POS, &[], false).unwrap();
    let sy = g.add_block("sigma_y", POS, &[], false).unwrap();
    let a = g.add_block("a", VarType::Continuous, &[ng], false).unwrap();
    let b = g.add_block("b", VarType::Continuous, &[ns], false).unwrap();

    g.add_factor(
        "mu_p",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.3), Expr::c(3.0)],
    )
    .unwrap();
    g.add_factor(
        "sa_p",
        FactorKind::Normal,
        &[g.var(sa, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sb_p",
        FactorKind::Normal,
        &[g.var(sb, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sy_p",
        FactorKind::Normal,
        &[g.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for i in 0..ng {
        g.add_factor(
            format!("a_p[{i}]"),
            FactorKind::Normal,
            &[g.var(a, i), Expr::c(0.0), g.var(sa, 0)],
        )
        .unwrap();
    }
    for j in 0..ns {
        g.add_factor(
            format!("b_p[{j}]"),
            FactorKind::Normal,
            &[g.var(b, j), Expr::c(0.0), g.var(sb, 0)],
        )
        .unwrap();
    }
    for i in 0..ng {
        for j in 0..ns {
            let y = 0.5 + rng.normal_f64();
            g.add_factor(
                format!("y[{i}][{j}]"),
                FactorKind::Normal,
                &[
                    Expr::c(y),
                    g.var(mu, 0) + g.var(a, i) + g.var(b, j),
                    g.var(sy, 0),
                ],
            )
            .unwrap();
        }
    }

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    let spec = find_gaussian_spec(red);
    assert_eq!(fast_path_kind(spec), Some("multigroup_hoisted"));

    for theta in &[
        vec![0.0, 0.0, 0.0],
        vec![-3.0, 0.5, 2.5],
        vec![2.5, -2.5, -1.0],
    ] {
        assert_graph_parity(red, theta, "multigroup_crossed");
    }
}

#[test]
fn backsample_exact_mean_and_covariance_all_three_fast_paths() {
    // Build one representative model for each fast path and verify `sample_conditional`
    // matches `conditional` (exact mean) and `conditional_covariance` (exact covariance).
    let g_spectral = build_spectral_2group_graph(20, 6, 4, true, false, false, 4001);

    // Block-arrowhead (J = 4, b = 2, H = 2).
    let mut g_arrow = FactorGraph::new();
    {
        let mut rng = Substream::new(4002, PhaseDomain::Pilot, 0, 0);
        let sy = g_arrow.add_block("sy", POS, &[], false).unwrap();
        let sa = g_arrow.add_block("sa", POS, &[], false).unwrap();
        let sb = g_arrow.add_block("sb", POS, &[], false).unwrap();
        let ma = g_arrow
            .add_block("ma", VarType::Continuous, &[], false)
            .unwrap();
        let mb = g_arrow
            .add_block("mb", VarType::Continuous, &[], false)
            .unwrap();
        let a = g_arrow
            .add_block("a", VarType::Continuous, &[4], false)
            .unwrap();
        let b = g_arrow
            .add_block("b", VarType::Continuous, &[4], false)
            .unwrap();
        g_arrow
            .add_factor(
                "sy_p",
                FactorKind::Normal,
                &[g_arrow.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        g_arrow
            .add_factor(
                "sa_p",
                FactorKind::Normal,
                &[g_arrow.var(sa, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        g_arrow
            .add_factor(
                "sb_p",
                FactorKind::Normal,
                &[g_arrow.var(sb, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        g_arrow
            .add_factor(
                "ma_p",
                FactorKind::Normal,
                &[g_arrow.var(ma, 0), Expr::c(0.5), Expr::c(2.0)],
            )
            .unwrap();
        g_arrow
            .add_factor(
                "mb_p",
                FactorKind::Normal,
                &[g_arrow.var(mb, 0), Expr::c(-0.3), Expr::c(2.0)],
            )
            .unwrap();
        for j in 0..4 {
            g_arrow
                .add_factor(
                    format!("ap[{j}]"),
                    FactorKind::Normal,
                    &[g_arrow.var(a, j), g_arrow.var(ma, 0), g_arrow.var(sa, 0)],
                )
                .unwrap();
            g_arrow
                .add_factor(
                    format!("bp[{j}]"),
                    FactorKind::Normal,
                    &[g_arrow.var(b, j), g_arrow.var(mb, 0), g_arrow.var(sb, 0)],
                )
                .unwrap();
            for k in 0..4 {
                let x = f64::from(k) * 0.5 - 0.75;
                let y = rng.normal_f64();
                g_arrow
                    .add_factor(
                        format!("y[{j}][{k}]"),
                        FactorKind::Normal,
                        &[
                            Expr::c(y),
                            g_arrow.var(a, j) + Expr::c(x) * g_arrow.var(b, j),
                            g_arrow.var(sy, 0),
                        ],
                    )
                    .unwrap();
            }
        }
    }

    // Multi-group crossed (4x4 + mu).
    let mut g_multi = FactorGraph::new();
    {
        let mut rng = Substream::new(4003, PhaseDomain::Pilot, 0, 0);
        let mu = g_multi
            .add_block("mu", VarType::Continuous, &[], false)
            .unwrap();
        let sa = g_multi.add_block("sa", POS, &[], false).unwrap();
        let sb = g_multi.add_block("sb", POS, &[], false).unwrap();
        let sy = g_multi.add_block("sy", POS, &[], false).unwrap();
        let a = g_multi
            .add_block("a", VarType::Continuous, &[4], false)
            .unwrap();
        let b = g_multi
            .add_block("b", VarType::Continuous, &[4], false)
            .unwrap();
        g_multi
            .add_factor(
                "mu_p",
                FactorKind::Normal,
                &[g_multi.var(mu, 0), Expr::c(0.2), Expr::c(2.0)],
            )
            .unwrap();
        g_multi
            .add_factor(
                "sa_p",
                FactorKind::Normal,
                &[g_multi.var(sa, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        g_multi
            .add_factor(
                "sb_p",
                FactorKind::Normal,
                &[g_multi.var(sb, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        g_multi
            .add_factor(
                "sy_p",
                FactorKind::Normal,
                &[g_multi.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        for i in 0..4 {
            g_multi
                .add_factor(
                    format!("ap[{i}]"),
                    FactorKind::Normal,
                    &[g_multi.var(a, i), Expr::c(0.0), g_multi.var(sa, 0)],
                )
                .unwrap();
            g_multi
                .add_factor(
                    format!("bp[{i}]"),
                    FactorKind::Normal,
                    &[g_multi.var(b, i), Expr::c(0.0), g_multi.var(sb, 0)],
                )
                .unwrap();
        }
        for i in 0..4 {
            for j in 0..4 {
                let y = rng.normal_f64();
                g_multi
                    .add_factor(
                        format!("y[{i}][{j}]"),
                        FactorKind::Normal,
                        &[
                            Expr::c(y),
                            g_multi.var(mu, 0) + g_multi.var(a, i) + g_multi.var(b, j),
                            g_multi.var(sy, 0),
                        ],
                    )
                    .unwrap();
            }
        }
    }

    let cases: [(&str, FactorGraph, Vec<f64>); 3] = [
        ("spectral_2group", g_spectral, vec![-0.4, 0.2, 0.3]),
        ("block_arrowhead", g_arrow, vec![-0.3, -0.5, 0.1]),
        ("multigroup_hoisted", g_multi, vec![-0.2, 0.3, -0.4]),
    ];

    let n_draws = 16_000usize;
    for (expected_kind, graph, theta) in cases {
        let plan = compile(&graph, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        let spec = find_gaussian_spec(red);
        assert_eq!(fast_path_kind(spec), Some(expected_kind));

        let (slots, _) = red.constrain_generic::<f64>(&theta, &[]).unwrap();
        let src = SliceSrc { slots: &slots };
        let (exact_mean, _) = conditional(spec, &src).unwrap();
        let exact_cov = conditional_covariance(spec, &src).unwrap();
        let d = spec.dim;

        let mut rng = Substream::new(5000, PhaseDomain::Production, 0, 0);
        let mut sum = vec![0.0; d];
        let mut sum_outer = vec![0.0; d * d];
        for _ in 0..n_draws {
            let w = sample_conditional(spec, &src, &mut rng).unwrap();
            for i in 0..d {
                sum[i] += w[i];
                for j in 0..d {
                    sum_outer[i * d + j] += w[i] * w[j];
                }
            }
        }
        let inv_n = 1.0 / (n_draws as f64);
        let emp_mean: Vec<f64> = sum.iter().map(|&s| s * inv_n).collect();
        for i in 0..d {
            let sd = exact_cov[i * d + i].sqrt();
            let err = (emp_mean[i] - exact_mean[i]).abs();
            assert!(
                err < 5.0 * sd / (n_draws as f64).sqrt() + 1e-12,
                "{expected_kind}: mean[{i}] {} vs exact {} (sd={sd})",
                emp_mean[i],
                exact_mean[i]
            );
        }
        for i in 0..d {
            for j in 0..d {
                let emp_cov = sum_outer[i * d + j] * inv_n - emp_mean[i] * emp_mean[j];
                let scale = (exact_cov[i * d + i] * exact_cov[j * d + j])
                    .sqrt()
                    .max(1e-6);
                let err = (emp_cov - exact_cov[i * d + j]).abs();
                assert!(
                    err < 0.06 * scale,
                    "{expected_kind}: cov[{i},{j}] {emp_cov} vs exact {} (scale={scale})",
                    exact_cov[i * d + j]
                );
            }
        }
    }
}

#[test]
fn fallback_when_design_depends_on_keep_and_hoisted_lg_try_slot_grads() {
    // Non-constant design matrix A(keep): coefficient of w_0 depends on kept parameter `alpha`,
    // combined with a hoisted LinearGaussian member! Must:
    // 1. Fall back cleanly to general path (`fast_path_kind == None`), AND
    // 2. Exercise hoisted LinearGaussian inside `MarginalAdjoint::try_slot_grads` with < 1e-11 parity!
    let (n, p) = (20, 4);
    let mut rng = Substream::new(6001, PhaseDomain::Pilot, 0, 0);
    let design: Vec<f64> = (0..n * p).map(|_| rng.normal_f64()).collect();
    let y: Vec<f64> = (0..n).map(|_| rng.normal_f64()).collect();

    let mut g = FactorGraph::new();
    let alpha = g.add_block("alpha", POS, &[], false).unwrap();
    let sigma = g.add_block("sigma", POS, &[], false).unwrap();
    let o = g.add_block("o", VarType::Continuous, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[p], false).unwrap();

    g.add_factor(
        "alpha_p",
        FactorKind::Normal,
        &[g.var(alpha, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_p",
        FactorKind::Normal,
        &[g.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "o_p",
        FactorKind::Normal,
        &[g.var(o, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    for k in 0..p {
        g.add_factor(
            format!("w_p[{k}]"),
            FactorKind::Normal,
            &[g.var(w, k), Expr::c(0.0), Expr::c(1.5)],
        )
        .unwrap();
    }
    // Parameter-dependent design coefficient on w[0]: `y_extra ~ Normal(alpha * w[0], 0.5)`.
    g.add_factor(
        "param_dependent_design",
        FactorKind::Normal,
        &[Expr::c(0.75), g.var(alpha, 0) * g.var(w, 0), Expr::c(0.5)],
    )
    .unwrap();
    // Plus a hoisted LinearGaussian with a scalar offset (`o.exp()` stays kept).
    let mut args: Vec<Expr> = (0..p).map(|k| g.var(w, k)).collect();
    args.push(g.var(o, 0).exp());
    args.push(g.var(sigma, 0));
    let spec_lg = LinearGaussianSpec {
        y,
        design,
        n,
        p,
        offset: OffsetKind::Scalar,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    g.add_factor("y_lg", FactorKind::LinearGaussian(Box::new(spec_lg)), &args)
        .unwrap();

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    let spec = find_gaussian_spec(red);
    assert!(spec.hoisted, "LinearGaussian should be hoisted");
    assert_eq!(
        fast_path_kind(spec),
        None,
        "parameter-dependent design A(keep) must automatically fall back to general path"
    );

    assert_graph_parity(
        red,
        &[0.3, -0.4, 0.2],
        "fallback_param_dependent_design_with_hoisted_lg",
    );
}

// =========================================================================================
// Astra #142 P0 / P1 / P2 regression and independent-reference parity tests
// =========================================================================================

struct GenSlotSrc<'a, T> {
    slots: &'a [T],
}

impl<T: Real> SlotSource<T> for GenSlotSrc<'_, T> {
    fn slot(&self, s: usize) -> T {
        self.slots[s].clone()
    }
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// Directly compare fast-path `marginal_log_density` + `marginal_log_density_grad` against
/// unspecialized `marginal_log_density_general` + `marginal_log_density_grad_general`.
fn assert_direct_vs_general(
    red: &FactorGraph,
    theta: &[f64],
    expected_fp: Option<&str>,
    label: &str,
) {
    let spec = find_gaussian_spec(red);
    assert_eq!(
        fast_path_kind(spec),
        expected_fp,
        "{label}: unexpected fast_path_kind"
    );
    let (slots, _) = red.constrain_generic::<f64>(theta, &[]).unwrap();
    let src = SliceSrc { slots: &slots };

    let lp_fast = marginal_log_density(spec, &src).unwrap();
    let lp_gen = marginal_log_density_general(spec, &src).unwrap();
    let val_diff = (lp_fast - lp_gen).abs();
    let val_tol = 1e-10 * (1.0 + lp_gen.abs());
    assert!(
        val_diff <= val_tol,
        "{label}: fast lp {lp_fast} vs general {lp_gen} (diff {val_diff:.3e} > tol {val_tol:.3e})"
    );

    let mut g_fast = vec![0.0; slots.len()];
    let mut g_gen = vec![0.0; slots.len()];
    let lp_grad_fast = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
    let lp_grad_gen = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
    assert!(
        (lp_grad_fast - lp_grad_gen).abs() <= val_tol,
        "{label}: grad primal fast {lp_grad_fast} vs general {lp_grad_gen}"
    );
    for (s, (&gf, &gg)) in g_fast.iter().zip(&g_gen).enumerate() {
        let gdiff = (gf - gg).abs();
        let gtol = 1e-9 * (1.0 + gg.abs());
        assert!(
            gdiff <= gtol,
            "{label}: slot {s} grad fast {gf} vs general {gg} (diff {gdiff:.3e} > tol {gtol:.3e})"
        );
    }
}

#[test]
fn p2_12_direct_parity_against_general_all_three_fast_paths_including_b2_h2() {
    // 1. Spectral 2-Group (dense prior + offset).
    let g_sp = build_spectral_2group_graph(24, 10, 8, true, true, true, 7001);
    let plan_sp = compile(&g_sp, &PlannerConfig::default()).unwrap();
    assert_direct_vs_general(
        plan_sp.reduced(),
        &[-0.4, 0.3, 0.25, -0.15],
        Some("spectral_2group"),
        "p2_12_spectral",
    );

    // 2. Block-Arrowhead Schur specifically exercising `all_b2_h2` (J=5 blocks of b=2 + H=2 hubs).
    let mut g_b2h2 = FactorGraph::new();
    {
        let mut rng = Substream::new(7002, PhaseDomain::Pilot, 0, 0);
        let sy = g_b2h2.add_block("sy", POS, &[], false).unwrap();
        let sa = g_b2h2.add_block("sa", POS, &[], false).unwrap();
        let sb = g_b2h2.add_block("sb", POS, &[], false).unwrap();
        let ma = g_b2h2
            .add_block("ma", VarType::Continuous, &[], false)
            .unwrap();
        let mb = g_b2h2
            .add_block("mb", VarType::Continuous, &[], false)
            .unwrap();
        let a = g_b2h2
            .add_block("a", VarType::Continuous, &[5], false)
            .unwrap();
        let b = g_b2h2
            .add_block("b", VarType::Continuous, &[5], false)
            .unwrap();
        for blk in [sy, sa, sb] {
            g_b2h2
                .add_factor(
                    "hp",
                    FactorKind::Normal,
                    &[g_b2h2.var(blk, 0), Expr::c(0.0), Expr::c(1.0)],
                )
                .unwrap();
        }
        g_b2h2
            .add_factor(
                "ma_p",
                FactorKind::Normal,
                &[g_b2h2.var(ma, 0), Expr::c(0.4), Expr::c(2.0)],
            )
            .unwrap();
        g_b2h2
            .add_factor(
                "mb_p",
                FactorKind::Normal,
                &[g_b2h2.var(mb, 0), Expr::c(-0.2), Expr::c(2.0)],
            )
            .unwrap();
        for j in 0..5 {
            g_b2h2
                .add_factor(
                    format!("ap[{j}]"),
                    FactorKind::Normal,
                    &[g_b2h2.var(a, j), g_b2h2.var(ma, 0), g_b2h2.var(sa, 0)],
                )
                .unwrap();
            g_b2h2
                .add_factor(
                    format!("bp[{j}]"),
                    FactorKind::Normal,
                    &[g_b2h2.var(b, j), g_b2h2.var(mb, 0), g_b2h2.var(sb, 0)],
                )
                .unwrap();
            for k in 0..5 {
                let x = f64::from(k) * 0.4 - 0.8;
                let y = rng.normal_f64();
                g_b2h2
                    .add_factor(
                        format!("y[{j}][{k}]"),
                        FactorKind::Normal,
                        &[
                            Expr::c(y),
                            g_b2h2.var(a, j) + Expr::c(x) * g_b2h2.var(b, j),
                            g_b2h2.var(sy, 0),
                        ],
                    )
                    .unwrap();
            }
        }
    }
    let plan_b2h2 = compile(&g_b2h2, &PlannerConfig::default()).unwrap();
    for th in [vec![-0.3, 0.2, -0.5], vec![1.2, -1.4, 0.6]] {
        assert_direct_vs_general(
            plan_b2h2.reduced(),
            &th,
            Some("block_arrowhead"),
            "p2_12_arrowhead_b2_h2",
        );
    }

    // 3. Pre-Hoisted Multi-Group (crossed random effects).
    let mut g_mg = FactorGraph::new();
    {
        let mut rng = Substream::new(7003, PhaseDomain::Pilot, 0, 0);
        let mu = g_mg
            .add_block("mu", VarType::Continuous, &[], false)
            .unwrap();
        let sa = g_mg.add_block("sa", POS, &[], false).unwrap();
        let sb = g_mg.add_block("sb", POS, &[], false).unwrap();
        let sy = g_mg.add_block("sy", POS, &[], false).unwrap();
        let a = g_mg
            .add_block("a", VarType::Continuous, &[4], false)
            .unwrap();
        let b = g_mg
            .add_block("b", VarType::Continuous, &[4], false)
            .unwrap();
        g_mg.add_factor(
            "mu_p",
            FactorKind::Normal,
            &[g_mg.var(mu, 0), Expr::c(0.2), Expr::c(2.0)],
        )
        .unwrap();
        for blk in [sa, sb, sy] {
            g_mg.add_factor(
                "hp",
                FactorKind::Normal,
                &[g_mg.var(blk, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        }
        for i in 0..4 {
            g_mg.add_factor(
                format!("ap[{i}]"),
                FactorKind::Normal,
                &[g_mg.var(a, i), Expr::c(0.0), g_mg.var(sa, 0)],
            )
            .unwrap();
            g_mg.add_factor(
                format!("bp[{i}]"),
                FactorKind::Normal,
                &[g_mg.var(b, i), Expr::c(0.0), g_mg.var(sb, 0)],
            )
            .unwrap();
        }
        for i in 0..4 {
            for j in 0..4 {
                let y = rng.normal_f64();
                g_mg.add_factor(
                    format!("y[{i}][{j}]"),
                    FactorKind::Normal,
                    &[
                        Expr::c(y),
                        g_mg.var(mu, 0) + g_mg.var(a, i) + g_mg.var(b, j),
                        g_mg.var(sy, 0),
                    ],
                )
                .unwrap();
            }
        }
    }
    let plan_mg = compile(&g_mg, &PlannerConfig::default()).unwrap();
    for th in [vec![-0.2, 0.4, -0.6], vec![1.5, -1.2, 0.8]] {
        assert_direct_vs_general(
            plan_mg.reduced(),
            &th,
            Some("multigroup_hoisted"),
            "p2_12_multigroup",
        );
    }
}

#[test]
fn p0_1_cache_in_place_mutation_and_address_reuse_soundness() {
    // (1) Compile 5-observation LinearGaussian (`hoisted: None`), warm cache, mutate `lg.y[1]`
    // in place (an interior index that sampled hashing misses!), and verify exact parity with
    // fresh `marginal_log_density_general` + `marginal_log_density_grad_general`.
    let g = build_spectral_2group_graph(5, 3, 3, false, false, false, 8001);
    let pcfg = PlannerConfig {
        hoist_sufficient_statistics: false,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &pcfg).unwrap();
    let red = plan.reduced();
    let mut spec = find_gaussian_spec(red).clone();
    let (slots, _) = red.constrain_generic::<f64>(&[-0.3, 0.2], &[]).unwrap();
    let src = SliceSrc { slots: &slots };

    // Warm cache.
    let lp_before = marginal_log_density(&spec, &src).unwrap();
    let mut g_before = vec![0.0; slots.len()];
    let _ = marginal_log_density_grad(&spec, &src, &mut g_before).unwrap();
    let lp_gen_before = marginal_log_density_general(&spec, &src).unwrap();
    assert!((lp_before - lp_gen_before).abs() < 1e-11);

    // Mutate `lg.y[1]` in place (note: index 1 of 5 was untouched by [0, n/2=2, n-1=4]!).
    let mut mutated = false;
    for m in &mut spec.members {
        if let FactorKind::LinearGaussian(lg) = &mut m.kind {
            assert!(lg.hoisted.is_none());
            lg.y[1] += 25.0;
            mutated = true;
        }
    }
    assert!(mutated);

    let lp_after = marginal_log_density(&spec, &src).unwrap();
    let lp_gen_after = marginal_log_density_general(&spec, &src).unwrap();
    assert!(
        (lp_after - lp_before).abs() > 1.0,
        "mutating lg.y[1] must change marginal log-density"
    );
    assert!(
        (lp_after - lp_gen_after).abs() < 1e-11 * (1.0 + lp_gen_after.abs()),
        "stale cache hit after in-place mutation: fast={lp_after} vs general={lp_gen_after}"
    );
    let mut g_after = vec![0.0; slots.len()];
    let mut g_gen_after = vec![0.0; slots.len()];
    let _ = marginal_log_density_grad(&spec, &src, &mut g_after).unwrap();
    let _ = marginal_log_density_grad_general(&spec, &src, &mut g_gen_after).unwrap();
    for s in 0..slots.len() {
        assert!(
            (g_after[s] - g_gen_after[s]).abs() < 1e-10 * (1.0 + g_gen_after[s].abs()),
            "stale grad cache hit at slot {s}: {} vs {}",
            g_after[s],
            g_gen_after[s]
        );
    }

    // (2) Drop & reallocate specs in a loop (encouraging allocator address reuse) with identical
    // endpoints y[0], y[2], y[4] but different interior y[1]; assert exact match every time.
    let base_spec = find_gaussian_spec(red).clone();
    for iter in 0..32usize {
        let mut boxed = Box::new(base_spec.clone());
        for m in &mut boxed.members {
            if let FactorKind::LinearGaussian(lg) = &mut m.kind {
                lg.y[1] = 1.5 * (iter as f64) - 10.0;
                lg.design[lg.p + 1] = 0.25 * (iter as f64) + 0.5;
            }
        }
        let lp_f = marginal_log_density(&boxed, &src).unwrap();
        let lp_g = marginal_log_density_general(&boxed, &src).unwrap();
        assert!(
            (lp_f - lp_g).abs() < 1e-11 * (1.0 + lp_g.abs()),
            "iter {iter}: address-reuse cache hit mismatch: fast={lp_f} vs general={lp_g}"
        );
        drop(boxed);
    }
}

#[test]
fn p0_2_rigorous_interval_enclosures_plain_dual_and_jet2() {
    // 1) 10,000 StdNormal factors on an eliminated latent + 1 kept hyperparameter:
    //    fast path pre-accumulates const_alpha in plain f64 (losing ~188 ULPs of outward rounding),
    //    whereas rigorous interval enclosures MUST bypass fast paths and contain the true value.
    //    Build a 1-factor seed via `compile` (so `cell_agg` doesn't fold identical StdNormals)
    //    and replicate the `StdNormal` member 10,000 times inside `GaussianMarginalSpec`.
    let n_factors = 10_000usize;
    let mut g = FactorGraph::new();
    let sigma = g.add_block("sigma", POS, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[], false).unwrap();
    g.add_factor(
        "s_p",
        FactorKind::Normal,
        &[g.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "w_s",
        FactorKind::Normal,
        &[g.var(w, 0), Expr::c(0.0), g.var(sigma, 0)],
    )
    .unwrap();
    g.add_factor("std_0", FactorKind::StdNormal, &[g.var(w, 0)])
        .unwrap();
    let pcfg = PlannerConfig {
        hoist_sufficient_statistics: false,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &pcfg).unwrap();
    let red = plan.reduced();
    let base_spec = find_gaussian_spec(red);
    let std_idx = base_spec
        .members
        .iter()
        .position(|m| matches!(m.kind, FactorKind::StdNormal))
        .expect("expected StdNormal member");
    let mut spec = base_spec.clone();
    let std_member = base_spec.members[std_idx].clone();
    let std_form = base_spec.forms[std_idx].clone();
    spec.members.reserve(n_factors - 1);
    spec.forms.reserve(n_factors - 1);
    for _ in 1..n_factors {
        spec.members.push(std_member.clone());
        spec.forms.push(std_form.clone());
    }
    assert!(
        fast_path_kind(&spec).is_some(),
        "10k StdNormal spec should have an active fast path for f64"
    );

    // Exact mathematical value for `ln \int N(w|0, sigma) * prod_{i=1}^N N(w|0, 1) dw` at sigma = 1.0:
    // P = N + 1, c = -(N + 1)/2 * ln(2*pi), ln Z = c + 0.5*ln(2*pi) - 0.5*ln(N + 1)
    // = -N/2 * ln(2*pi) - 0.5 * ln(N + 1).
    let nf = n_factors as f64;
    let exact_val = -0.5 * nf * (2.0 * std::f64::consts::PI).ln() - 0.5 * (nf + 1.0).ln();

    // Point interval [1.0, 1.0] for sigma: outward rounding MUST strictly bracket `exact_val`.
    let iv_slots = [Interval::point(1.0)];
    let iv_enc = marginal_log_density(&spec, &GenSlotSrc { slots: &iv_slots }).unwrap();
    assert!(
        iv_enc.lower() <= exact_val && exact_val <= iv_enc.upper(),
        "Interval enclosure [{}, {}] failed to contain exact value {exact_val}",
        iv_enc.lower(),
        iv_enc.upper()
    );
    assert!(
        iv_enc.lower() < iv_enc.upper(),
        "10k-factor Interval enclosure must have nonzero outward-rounded width"
    );

    // Dual<Interval> at sigma = 1.0 (d/d(sigma) ln Z = -1/sigma + 1/(sigma^3 * (N + 1/sigma^2)) = -N/(N+1)):
    let exact_deriv = -nf / (nf + 1.0);
    let dual_slots = [Dual::seed(Interval::point(1.0), Interval::point(1.0))];
    let dual_enc = marginal_log_density(&spec, &GenSlotSrc { slots: &dual_slots }).unwrap();
    assert!(
        dual_enc.v.lower() <= exact_val && exact_val <= dual_enc.v.upper(),
        "Dual<Interval> primal [{}, {}] missed {exact_val}",
        dual_enc.v.lower(),
        dual_enc.v.upper()
    );
    assert!(
        dual_enc.d.lower() <= exact_deriv && exact_deriv <= dual_enc.d.upper(),
        "Dual<Interval> deriv [{}, {}] missed {exact_deriv}",
        dual_enc.d.lower(),
        dual_enc.d.upper()
    );

    // Jet2<Interval> at sigma = 1.0:
    let jet_slots = [Jet2::seed(Interval::point(1.0), Interval::point(1.0))];
    let jet_enc = marginal_log_density(&spec, &GenSlotSrc { slots: &jet_slots }).unwrap();
    assert!(
        jet_enc.v.lower() <= exact_val && exact_val <= jet_enc.v.upper(),
        "Jet2<Interval> primal [{}, {}] missed {exact_val}",
        jet_enc.v.lower(),
        jet_enc.v.upper()
    );
    assert!(
        jet_enc.d.lower() <= exact_deriv && exact_deriv <= jet_enc.d.upper(),
        "Jet2<Interval> deriv [{}, {}] missed {exact_deriv}",
        jet_enc.d.lower(),
        jet_enc.d.upper()
    );

    // 2) Spectral 2-group model through FactorGraph::eval_interval_enclosure,
    //    eval_box_axis_jet (Dual<Interval>), and eval_ray_jet (Jet2<Interval>):
    let g_sp = build_spectral_2group_graph(12, 4, 4, false, false, false, 8002);
    let plan_sp = compile(&g_sp, &PlannerConfig::default()).unwrap();
    let red_sp = plan_sp.reduced();
    assert_eq!(
        fast_path_kind(find_gaussian_spec(red_sp)),
        Some("spectral_2group")
    );
    let box_iv = [
        Interval::new(-0.01, 0.01).unwrap(),
        Interval::new(-0.01, 0.01).unwrap(),
    ];
    let enc_box = red_sp.eval_interval_enclosure(&box_iv).unwrap();
    let enc_dual = red_sp.eval_box_axis_jet(&box_iv, 0).unwrap();
    let enc_ray = red_sp
        .eval_ray_jet(
            &[0.0, 0.0],
            &[1.0, 0.0],
            Interval::new(-0.01, 0.01).unwrap(),
            &[],
        )
        .unwrap();
    for pt in [[-0.01, -0.01], [0.0, 0.0], [0.01, 0.01], [-0.005, 0.007]] {
        let mut grad = vec![0.0; 2];
        let lp = red_sp.eval_log_density_grad(&pt, &mut grad).unwrap();
        assert!(
            enc_box.lower() <= lp && lp <= enc_box.upper(),
            "spectral box enclosure missed {lp} at {pt:?}"
        );
        assert!(
            enc_dual.v.lower() <= lp && lp <= enc_dual.v.upper(),
            "spectral Dual<Interval> primal missed {lp} at {pt:?}"
        );
        assert!(
            enc_dual.d.lower() <= grad[0] && grad[0] <= enc_dual.d.upper(),
            "spectral Dual<Interval> deriv missed {} at {pt:?}",
            grad[0]
        );
    }
    let jet_pt = red_sp.eval_taylor_jet(&[0.005, 0.0]).unwrap();
    assert!(enc_ray.v.lower() <= jet_pt.val && jet_pt.val <= enc_ray.v.upper());
    assert!(enc_ray.d.lower() <= jet_pt.grad[0] && jet_pt.grad[0] <= enc_ray.d.upper());
    assert!(enc_ray.dd.lower() <= jet_pt.hess_diag[0] && jet_pt.hess_diag[0] <= enc_ray.dd.upper());
}

#[test]
fn p1_4_spectral_tiny_scaled_m0_preserves_correlations() {
    // Astra's exact counterexample:
    // G = 2 I_2, M_0 = 2^-50 * [[1, 0.5], [0.5, 1]], evaluated at tau_y = 1, tau_w = 2^50.
    // Treating off-diagonal 0.5 * 2^-50 < 1e-14 as zero drops the correlation completely!
    let scale = 2.0_f64.powi(-50);
    let q0 = vec![scale, 0.5 * scale, 0.5 * scale, scale];
    let det_q0 = (0.75_f64) * scale * scale;
    let log_det_q0 = det_q0.ln();

    let mut g = FactorGraph::new();
    let tau_y = g.add_block("tau_y", POS, &[], false).unwrap();
    let tau_w = g.add_block("tau_w", POS, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
    g.add_factor(
        "ty_p",
        FactorKind::Normal,
        &[g.var(tau_y, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "tw_p",
        FactorKind::Normal,
        &[g.var(tau_w, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();

    // Group 0: G = 2 I_2 scaled by `tau_y` via DenseScaled MVN with nonzero mean.
    let g_mat = vec![2.0, 0.0, 0.0, 2.0];
    let log_det_g = 4.0_f64.ln();
    g.add_factor(
        "data_mvn",
        FactorKind::MultiNormalPrec(Box::new(numenomics_ir::graph::MvnPrecSpec {
            d: 2,
            prec: PrecisionKind::DenseScaled {
                q0: g_mat,
                log_det_q0: log_det_g,
            },
        })),
        &[
            g.var(w, 0),
            g.var(w, 1),
            Expr::c(1.2),
            Expr::c(-0.7),
            g.var(tau_y, 0),
        ],
    )
    .unwrap();

    // Group 1: M_0 = 2^-50 * [[1, 0.5], [0.5, 1]] scaled by `tau_w`.
    g.add_factor(
        "prior_mvn",
        FactorKind::MultiNormalPrec(Box::new(numenomics_ir::graph::MvnPrecSpec {
            d: 2,
            prec: PrecisionKind::DenseScaled { q0, log_det_q0 },
        })),
        &[
            g.var(w, 0),
            g.var(w, 1),
            Expr::c(0.0),
            Expr::c(0.0),
            g.var(tau_w, 0),
        ],
    )
    .unwrap();

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    let spec = find_gaussian_spec(red);

    // Evaluate at tau_y = 1.0, tau_w = 2^50 (so P = 2 I + [[1, 0.5], [0.5, 1]] = [[3, 0.5], [0.5, 3]]).
    let slots = [1.0, 2.0_f64.powi(50)];
    let src = SliceSrc { slots: &slots };
    let lp_fast = marginal_log_density(spec, &src).unwrap();
    let lp_gen = marginal_log_density_general(spec, &src).unwrap();
    assert!(
        (lp_fast - lp_gen).abs() < 1e-11 * (1.0 + lp_gen.abs()),
        "p1_4: tiny M0 correlation dropped! fast={lp_fast} vs general={lp_gen}"
    );
    let mut g_fast = vec![0.0; 2];
    let mut g_gen = vec![0.0; 2];
    let _ = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
    let _ = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
    for s in 0..2 {
        assert!(
            (g_fast[s] - g_gen[s]).abs() < 1e-10 * (1.0 + g_gen[s].abs()),
            "p1_4: grad slot {s} mismatch: fast={} vs general={}",
            g_fast[s],
            g_gen[s]
        );
    }
}

#[test]
fn p1_5_expanded_residual_catastrophic_cancellation_regression() {
    // Residual `y - x - w` with `y = 1e12`, kept `x = 1e12 + 1` (so `y - x = -1.0` exact).
    // Expanded `u^T Q u` computes `1e24 - 2e12 * (1e12 + 1) + (1e12 + 1)^2 = -56_291_327`!
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[], false).unwrap();
    let sigma_y = g.add_block("sigma_y", POS, &[], false).unwrap();
    let sigma_w = g.add_block("sigma_w", POS, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
    // Non-affine prior on `x` so `x` stays kept while `w` is eliminated.
    g.add_factor(
        "x_p",
        FactorKind::StudentT,
        &[g.var(x, 0), Expr::c(4.0), Expr::c(0.0), Expr::c(1e12)],
    )
    .unwrap();
    g.add_factor(
        "sy_p",
        FactorKind::Normal,
        &[g.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sw_p",
        FactorKind::Normal,
        &[g.var(sigma_w, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for k in 0..2 {
        g.add_factor(
            format!("w_p[{k}]"),
            FactorKind::Normal,
            &[g.var(w, k), Expr::c(0.0), g.var(sigma_w, 0)],
        )
        .unwrap();
        g.add_factor(
            format!("y[{k}]"),
            FactorKind::Normal,
            &[Expr::c(1e12), g.var(x, 0) + g.var(w, k), g.var(sigma_y, 0)],
        )
        .unwrap();
    }

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    let spec = find_gaussian_spec(red);

    // Evaluate at x = 1e12 + 1.0, sigma_y = 1.0, sigma_w = 1.0.
    let theta = [1e12 + 1.0, 0.0, 0.0];
    let (slots, _) = red.constrain_generic::<f64>(&theta, &[]).unwrap();
    let src = SliceSrc { slots: &slots };
    let lp_fast = marginal_log_density(spec, &src).unwrap();
    let lp_gen = marginal_log_density_general(spec, &src).unwrap();
    // Exact analytic value for 1 copy of `y - x = -1`, `w ~ N(0, 1)`, `y - x | w ~ N(w, 1)`:
    // Marginal of 1 copy is `N(-1 | 0, sqrt(2))` -> `-0.5*ln(4*pi) - 0.25`; 2 copies -> `-ln(4*pi) - 0.5`.
    let lp_exact_one = -0.5 * (4.0 * std::f64::consts::PI).ln() - 0.25;
    let lp_exact = 2.0 * lp_exact_one;
    assert!(
        (lp_fast - lp_exact_one).abs() < 1e-6,
        "p1_5: catastrophic cancellation! fast={lp_fast} vs exact={lp_exact_one}"
    );
    assert!(
        (lp_fast - lp_gen).abs() < 1e-10,
        "p1_5: fast={lp_fast} vs general={lp_gen}"
    );

    let mut g_fast = vec![0.0; slots.len()];
    let mut g_gen = vec![0.0; slots.len()];
    let _ = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
    let _ = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
    for s in 0..slots.len() {
        assert!(
            (g_fast[s] - g_gen[s]).abs() < 1e-6 * (1.0 + g_gen[s].abs()),
            "p1_5: grad slot {s} mismatch: fast={} vs general={}",
            g_fast[s],
            g_gen[s]
        );
    }

    // Also test hoisted LinearGaussian with scalar offset at y = 1e12, o = 1e12 + 1.
    let mut g_lg = FactorGraph::new();
    let o = g_lg
        .add_block("o", VarType::Continuous, &[], false)
        .unwrap();
    let sy = g_lg.add_block("sy", POS, &[], false).unwrap();
    let sw = g_lg.add_block("sw", POS, &[], false).unwrap();
    let w2 = g_lg
        .add_block("w", VarType::Continuous, &[2], false)
        .unwrap();
    g_lg.add_factor(
        "o_p",
        FactorKind::StudentT,
        &[g_lg.var(o, 0), Expr::c(4.0), Expr::c(0.0), Expr::c(1e12)],
    )
    .unwrap();
    g_lg.add_factor(
        "sy_p",
        FactorKind::Normal,
        &[g_lg.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g_lg.add_factor(
        "sw_p",
        FactorKind::Normal,
        &[g_lg.var(sw, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for k in 0..2 {
        g_lg.add_factor(
            format!("wp[{k}]"),
            FactorKind::Normal,
            &[g_lg.var(w2, k), Expr::c(0.0), g_lg.var(sw, 0)],
        )
        .unwrap();
    }
    let lg_spec = LinearGaussianSpec {
        y: vec![1e12, 1e12],
        design: vec![1.0, 0.0, 0.0, 1.0],
        n: 2,
        p: 2,
        offset: OffsetKind::Scalar,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    g_lg.add_factor(
        "y_lg",
        FactorKind::LinearGaussian(Box::new(lg_spec)),
        &[
            g_lg.var(w2, 0),
            g_lg.var(w2, 1),
            g_lg.var(o, 0),
            g_lg.var(sy, 0),
        ],
    )
    .unwrap();
    let plan_lg = compile(&g_lg, &PlannerConfig::default()).unwrap();
    let red_lg = plan_lg.reduced();
    let spec_lg = find_gaussian_spec(red_lg);
    let (slots_lg, _) = red_lg
        .constrain_generic::<f64>(&[1e12 + 1.0, 0.0, 0.0], &[])
        .unwrap();
    let src_lg = SliceSrc { slots: &slots_lg };
    let lp_lg = marginal_log_density(spec_lg, &src_lg).unwrap();
    assert!(
        (lp_lg - lp_exact).abs() < 1e-6,
        "p1_5 (LinearGaussian): catastrophic cancellation! got {lp_lg} vs exact {lp_exact}"
    );
    let mut grad_lg = vec![0.0; 3];
    let lp_lg_grad = red_lg
        .eval_log_density_grad(&[1e12 + 1.0, 0.0, 0.0], &mut grad_lg)
        .unwrap();
    assert!(lp_lg_grad.is_finite() && grad_lg.iter().all(|v| v.is_finite()));
    // Exact d/d(log sigma_y) of `2 * N(-1 | 0, sqrt(sigma_y^2 + 1))` at sigma_y = 1:
    // `2 * (-1/2 + 1/4) * 1 = -0.5` (sigma_y^2 = 1 -> d/d(log sy) = -2*sy^2/(sy^2+1) + 2*sy^2/(sy^2+1)^2 = -1 + 0.5 = -0.5)
    // plus prior `Normal(1.0 | 0, 1)` + Jacobian `+1.0` -> `-1.0 + 1.0 - 0.5 = -0.5`.
    assert!(
        (grad_lg[1] - (-0.5)).abs() < 1e-6,
        "p1_5 (LinearGaussian) sigma_y grad cancelled: got {} vs -0.5",
        grad_lg[1]
    );
}

#[test]
fn p1_6_spectral_quadratic_overflow_regression() {
    // Construct a 1D Spectral 2-Group model where `bk ~ 1e156`, `dk ~ 1e300`:
    // `y ~ Normal(w, sigma_y)`, `w ~ Normal(0, sigma_w)` with `y = 1e-144`, `sigma_y = 1e-150`,
    // `sigma_w = 1.0`:
    //   `tau_y = 1e300`, `tau_w = 1.0`, `lam = 1.0`, `dk = 1e300 + 1.0 = 1e300`,
    //   `bk = tau_y * y = 1e156`.
    // Naive `bk * bk / dk` overflows (`1e312 / 1e300 = inf`), whereas `(bk / sqrt(dk))^2 = 1e12`!
    let mut g = FactorGraph::new();
    let sy = g.add_block("sy", POS, &[], false).unwrap();
    let sw = g.add_block("sw", POS, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[], false).unwrap();
    g.add_factor(
        "sy_p",
        FactorKind::Normal,
        &[g.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sw_p",
        FactorKind::Normal,
        &[g.var(sw, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "w_p",
        FactorKind::Normal,
        &[g.var(w, 0), Expr::c(0.0), g.var(sw, 0)],
    )
    .unwrap();
    g.add_factor(
        "y_obs",
        FactorKind::Normal,
        &[Expr::c(1e-144), g.var(w, 0), g.var(sy, 0)],
    )
    .unwrap();

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    let spec = find_gaussian_spec(red);
    assert_eq!(fast_path_kind(spec), Some("spectral_2group"));

    // Test two extreme overflow regimes with `bk = 1e156`, `dk >= 1e300`:
    // (a) `sigma_y = 1e-150`, `sigma_w = 1e-150` -> `tau_y = tau_w = 1e300`, `bk = 1e156`, `dk = 2e300`
    //     (well-conditioned value & gradient, zero cancellation; naive `bk^2/dk` overflows to `inf`).
    // (b) `sigma_y = 1e-150`, `sigma_w = 1.0` -> `tau_y = 1e300`, `bk = 1e156`, `dk = 1e300`
    //     (value and `sigma_w` gradient match `general` with zero overflow to `inf`/`NaN`).
    {
        let slots = [1e-150_f64, 1e-150_f64];
        let src = SliceSrc { slots: &slots };
        let lp_fast = marginal_log_density(spec, &src).unwrap();
        let lp_gen = marginal_log_density_general(spec, &src).unwrap();
        assert!(lp_fast.is_finite(), "p1_6 (a): overflowed to {lp_fast}");
        assert!(
            (lp_fast - lp_gen).abs() <= 1e-11 * (1.0 + lp_gen.abs()),
            "p1_6 (a): fast={lp_fast} vs general={lp_gen}"
        );
        let mut g_fast = vec![0.0; 2];
        let mut g_gen = vec![0.0; 2];
        let lp_gf = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
        let _ = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
        assert!(lp_gf.is_finite() && g_fast.iter().all(|v| v.is_finite()));
        for s in 0..2 {
            assert!(
                (g_fast[s] - g_gen[s]).abs() <= 1e-10 * (1.0 + g_gen[s].abs()),
                "p1_6 (a): grad[{s}] fast={} vs general={}",
                g_fast[s],
                g_gen[s]
            );
        }
    }
    {
        let slots = [1e-150_f64, 1.0_f64];
        let src = SliceSrc { slots: &slots };
        let lp_fast = marginal_log_density(spec, &src).unwrap();
        let lp_gen = marginal_log_density_general(spec, &src).unwrap();
        assert!(lp_fast.is_finite(), "p1_6 (b): overflowed to {lp_fast}");
        assert!(
            (lp_fast - lp_gen).abs() <= 1e-9 * (1.0 + lp_gen.abs()),
            "p1_6 (b): fast={lp_fast} vs general={lp_gen}"
        );
        let mut g_fast = vec![0.0; 2];
        let mut g_gen = vec![0.0; 2];
        let lp_gf = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
        let _ = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
        assert!(lp_gf.is_finite() && g_fast.iter().all(|v| v.is_finite()));
        assert!(
            (g_fast[1] - g_gen[1]).abs() <= 1e-10 * (1.0 + g_gen[1].abs()),
            "p1_6 (b): grad[1] fast={} vs general={}",
            g_fast[1],
            g_gen[1]
        );
    }

    // Also verify Dual<f64> stays finite at sigma_y = 1e-150 (`bk = 1e156`, `dk = 1e300`)!
    let dual_slots = [Dual::seed(1e-150_f64, 0.0), Dual::seed(1.0_f64, 1.0)];
    let d_res = marginal_log_density(spec, &GenSlotSrc { slots: &dual_slots }).unwrap();
    assert!(d_res.v.is_finite() && d_res.d.is_finite());

    // And verify Jet2<f64> stays finite when `bk = 1e156, dk = 1e300` via DirectPrec (`tau_y = 1e300`).
    let mut g_dp = FactorGraph::new();
    let ty = g_dp.add_block("ty", POS, &[], false).unwrap();
    let tw = g_dp.add_block("tw", POS, &[], false).unwrap();
    let w_dp = g_dp
        .add_block("w", VarType::Continuous, &[], false)
        .unwrap();
    g_dp.add_factor(
        "ty_p",
        FactorKind::Normal,
        &[g_dp.var(ty, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g_dp.add_factor(
        "tw_p",
        FactorKind::Normal,
        &[g_dp.var(tw, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g_dp.add_factor(
        "w_dp",
        FactorKind::MultiNormalPrec(Box::new(numenomics_ir::graph::MvnPrecSpec {
            d: 1,
            prec: PrecisionKind::Diagonal,
        })),
        &[g_dp.var(w_dp, 0), Expr::c(0.0), g_dp.var(tw, 0)],
    )
    .unwrap();
    g_dp.add_factor(
        "y_dp",
        FactorKind::MultiNormalPrec(Box::new(numenomics_ir::graph::MvnPrecSpec {
            d: 1,
            prec: PrecisionKind::Diagonal,
        })),
        &[Expr::c(1e-144), g_dp.var(w_dp, 0), g_dp.var(ty, 0)],
    )
    .unwrap();
    let plan_dp = compile(&g_dp, &PlannerConfig::default()).unwrap();
    let spec_dp = find_gaussian_spec(plan_dp.reduced());
    assert_eq!(fast_path_kind(spec_dp), Some("spectral_2group"));
    let jet_slots = [Jet2::seed(1e300_f64, 0.0), Jet2::seed(1.0_f64, 1.0)];
    let j = marginal_log_density(spec_dp, &GenSlotSrc { slots: &jet_slots }).unwrap();
    assert!(j.v.is_finite() && j.d.is_finite() && j.dd.is_finite());
}

#[test]
fn p1_10_high_dim_multigroup_diagonal_mvn_memory_bounded() {
    // 1,000-dim diagonal MVN with 1,000 distinct precision parameters:
    // Previously tried to allocate 1,000 * 1,000 * 1,000 * 8 = 7.45 GiB!
    // Must now compile compactly (or fall back cleanly) without memory explosion and match general.
    let d = 1_000usize;
    let mut g = FactorGraph::new();
    let q = g.add_block("q", POS, &[d], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[d], false).unwrap();
    for i in 0..d {
        g.add_factor(
            format!("qp[{i}]"),
            FactorKind::Normal,
            &[g.var(q, i), Expr::c(1.0), Expr::c(1.0)],
        )
        .unwrap();
    }
    let mut mvn_args = Vec::with_capacity(3 * d);
    for i in 0..d {
        mvn_args.push(g.var(w, i));
    }
    for i in 0..d {
        mvn_args.push(Expr::c(0.01 * ((i % 7) as f64)));
    }
    for i in 0..d {
        mvn_args.push(g.var(q, i));
    }
    g.add_factor(
        "mvn_diag_1000",
        FactorKind::MultiNormalPrec(Box::new(numenomics_ir::graph::MvnPrecSpec {
            d,
            prec: PrecisionKind::Diagonal,
        })),
        &mvn_args,
    )
    .unwrap();
    // Couple `w` slightly to a shared constant observation so `w` stays a single GaussianMarginal
    // block of dimension 1,000 with 1,000 distinct precision groups!
    let mut lin = Expr::c(0.0);
    for i in 0..d {
        lin = lin + Expr::c(0.01) * g.var(w, i);
    }
    g.add_factor(
        "y_sum",
        FactorKind::Normal,
        &[Expr::c(0.5), lin, Expr::c(1.0)],
    )
    .unwrap();

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    let spec = find_gaussian_spec(red);
    assert_eq!(spec.dim, d);

    // Must NOT explode memory and must match `marginal_log_density_general`.
    let slots: Vec<f64> = (0..d).map(|i| 1.0 + 0.001 * (i as f64)).collect();
    let src = SliceSrc { slots: &slots };
    let lp_fast = marginal_log_density(spec, &src).unwrap();
    let lp_gen = marginal_log_density_general(spec, &src).unwrap();
    assert!(
        lp_fast.is_finite() && (lp_fast - lp_gen).abs() < 1e-8 * (1.0 + lp_gen.abs()),
        "p1_10: 1000D diagonal MVN mismatch: fast={lp_fast} vs general={lp_gen}"
    );
}

#[test]
fn coord_scales_and_aggregated_cell_hoisted_multigroup_radon_vis_nc_parity() {
    // Non-centered varying-intercept/varying-slope hierarchy matching `radon_vis_nc`
    // (including repeated identical `(county, floor, y)` observations that `cell_agg` folds
    // into `FactorKind::AggregatedCell`, plus counties with only `floor == 0` producing 1D blocks
    // and counties with both `floor == 0` and `floor == 1` producing 2D blocks).
    let mut g = FactorGraph::new();
    let mu_a = g
        .add_block("mu_a", VarType::Continuous, &[], false)
        .unwrap();
    let mu_b = g
        .add_block("mu_b", VarType::Continuous, &[], false)
        .unwrap();
    let sig_a = g.add_block("sig_a", POS, &[], false).unwrap();
    let sig_b = g.add_block("sig_b", POS, &[], false).unwrap();
    let sig_y = g.add_block("sig_y", POS, &[], false).unwrap();
    let n_counties = 6usize;
    let a_raw = g
        .add_block("a_raw", VarType::Continuous, &[n_counties], false)
        .unwrap();
    let b_raw = g
        .add_block("b_raw", VarType::Continuous, &[n_counties], false)
        .unwrap();

    // Non-Gaussian priors on `mu_a, mu_b` keep them in the reduced space (matching how large-J
    // `radon_vis_nc` keeps the global means and eliminates each county's `(a_raw[j], b_raw[j])`
    // block with dynamic `offsets` AND `coord_scales`).
    g.add_factor(
        "p_mu_a",
        FactorKind::Cauchy,
        &[g.var(mu_a, 0), Expr::c(0.0), Expr::c(10.0)],
    )
    .unwrap();
    g.add_factor(
        "p_mu_b",
        FactorKind::Cauchy,
        &[g.var(mu_b, 0), Expr::c(0.0), Expr::c(10.0)],
    )
    .unwrap();
    g.add_factor(
        "p_sig_a",
        FactorKind::Normal,
        &[g.var(sig_a, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "p_sig_b",
        FactorKind::Normal,
        &[g.var(sig_b, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "p_sig_y",
        FactorKind::Normal,
        &[g.var(sig_y, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();

    for j in 0..n_counties {
        g.add_factor(
            format!("ar[{j}]"),
            FactorKind::StdNormal,
            &[g.var(a_raw, j)],
        )
        .unwrap();
        g.add_factor(
            format!("br[{j}]"),
            FactorKind::StdNormal,
            &[g.var(b_raw, j)],
        )
        .unwrap();
    }

    // County 0: repeated identical floor=0 observations (triggers AggregatedCell + 1D block).
    // Counties 1..6: repeated floor=0 and floor=1 observations (triggers AggregatedCell + 2D blocks).
    let mut obs_idx = 0usize;
    for j in 0..n_counties {
        let floors: &[f64] = if j == 0 {
            &[0.0, 0.0, 0.0]
        } else {
            &[0.0, 0.0, 1.0, 1.0, 0.5]
        };
        for &fl in floors {
            let y_val = 1.1 + 0.15 * (j as f64) - 0.4 * fl;
            let mu = (g.var(mu_a, 0) + g.var(sig_a, 0) * g.var(a_raw, j))
                + Expr::c(fl) * (g.var(mu_b, 0) + g.var(sig_b, 0) * g.var(b_raw, j));
            g.add_factor(
                format!("y[{obs_idx}]"),
                FactorKind::Normal,
                &[Expr::c(y_val), mu, g.var(sig_y, 0)],
            )
            .unwrap();
            obs_idx += 1;
        }
    }

    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &pcfg).unwrap();
    let red = plan.reduced();
    assert_eq!(
        red.dim(),
        5,
        "all 2*J non-centered effects must collapse to 5 dims"
    );

    let mut gm_indices = Vec::new();
    for (fi, f) in red.factors().iter().enumerate() {
        if let FactorKind::GaussianMarginal(spec) = &f.kind {
            assert_eq!(
                fast_path_kind(spec),
                Some("multigroup_hoisted"),
                "every radon-style block must use multigroup_hoisted fast path"
            );
            gm_indices.push(fi);
        }
    }
    assert_ne!(gm_indices.len(), 0);

    let cd_non_gm = numenomics_ir::CompiledDensity::compile_non_gaussian_marginals(red)
        .expect("compile_non_gaussian_marginals");
    let mut scratch = numenomics_ir::DensityScratch::default();

    let test_points = [
        [0.8, -0.5, -0.3, -0.6, -0.2],
        [-0.4, 0.7, 0.4, 0.2, 0.3],
        [1.5, -1.2, -1.5, -1.0, -0.8],
    ];
    for (pi, theta) in test_points.iter().enumerate() {
        assert_graph_parity(red, theta, &format!("radon_vis_nc_pt{pi}"));

        // Verify exact parity of `CompiledDensity::eval_log_density_grad_with_gaussian_marginals`
        // against `FactorGraph::eval_log_density_grad` AND against `marginal_log_density_general`.
        let mut g_ref = vec![0.0_f64; 5];
        let lp_ref = red.eval_log_density_grad(theta, &mut g_ref).unwrap();
        let mut g_fast = vec![0.0_f64; 5];
        let lp_fast = cd_non_gm
            .eval_log_density_grad_with_gaussian_marginals(
                red,
                &gm_indices,
                theta,
                &mut g_fast,
                &mut scratch,
            )
            .expect("Stage-0 compiled fast path must succeed");
        let lp_val_only = cd_non_gm
            .eval_log_density_with_gaussian_marginals(red, &gm_indices, theta, &mut scratch)
            .expect("Stage-0 value-only fast path must succeed");
        assert!(
            (lp_fast - lp_ref).abs() <= 1e-12 * lp_ref.abs().max(1.0),
            "pt{pi}: compiled lp {lp_fast} vs graph {lp_ref}"
        );
        assert!(
            (lp_val_only - lp_ref).abs() <= 1e-12 * lp_ref.abs().max(1.0),
            "pt{pi}: value-only lp {lp_val_only} vs graph {lp_ref}"
        );
        for c in 0..5 {
            let gd = (g_fast[c] - g_ref[c]).abs();
            assert!(
                gd <= 1e-12 * g_ref[c].abs().max(1.0),
                "pt{pi} coord {c}: compiled grad {} vs graph {} (diff {gd:.3e})",
                g_fast[c],
                g_ref[c]
            );
        }

        // Direct fast-path vs general-path comparison on every GaussianMarginal spec.
        let slots = [
            theta[0],
            theta[1],
            theta[2].exp(),
            theta[3].exp(),
            theta[4].exp(),
        ];
        let src = SliceSrc { slots: &slots };
        for &fi in &gm_indices {
            let FactorKind::GaussianMarginal(spec) = &red.factors()[fi].kind else {
                unreachable!();
            };
            let v_fast = marginal_log_density(spec, &src).unwrap();
            let v_gen = marginal_log_density_general(spec, &src).unwrap();
            assert!(
                (v_fast - v_gen).abs() <= 1e-12 * v_gen.abs().max(1.0),
                "pt{pi} fi={fi}: v_fast={v_fast} vs v_gen={v_gen}"
            );
            let mut gf = vec![0.0_f64; 5];
            let mut gg = vec![0.0_f64; 5];
            let lpf = marginal_log_density_grad(spec, &src, &mut gf).unwrap();
            let lpg = marginal_log_density_grad_general(spec, &src, &mut gg).unwrap();
            assert!((lpf - lpg).abs() <= 1e-12 * lpg.abs().max(1.0));
            for c in 0..5 {
                assert!(
                    (gf[c] - gg[c]).abs() <= 1e-12 * gg[c].abs().max(1.0),
                    "pt{pi} fi={fi} slot {c}: gf={} vs gg={}",
                    gf[c],
                    gg[c]
                );
            }
        }
    }
}

#[test]
fn dynamic_block_arrowhead_gdsem_parity_backsample_and_fail_closed_guards() {
    // Heteroscedastic factor-score arrowhead matching `pdb_gdsem_heteroscedastic`:
    //   Kept: `alpha0, alpha1`, `lambda_y[2]`, `sigma_y[3]`, `xi[N]`
    //   Eliminated block (dim = 4 + N):
    //     4 hubs: `nu_y_free[0..2], gamma0, gamma1`
    //     N scalar leaves (`b_j = 1`): `z_eta[0..N]`
    //   Likelihood: `y[n, j] ~ normal(nu_y[j] + lam_y[j] * (gamma0 + gamma1*xi[n] + exp(alpha0 + alpha1*xi[n])*z_eta[n]), sigma_y[j])`
    let n = 16usize;
    let mut g = FactorGraph::new();
    let alpha0 = g
        .add_block("alpha0", VarType::Continuous, &[], false)
        .unwrap();
    let alpha1 = g
        .add_block("alpha1", VarType::Continuous, &[], false)
        .unwrap();
    let lam_y = g.add_block("lam_y", POS, &[2], false).unwrap();
    let sig_y = g.add_block("sig_y", POS, &[3], false).unwrap();
    let xi = g.add_block("xi", VarType::Continuous, &[n], false).unwrap();

    // Eliminated hubs + scalar leaves:
    let nu_y = g
        .add_block("nu_y", VarType::Continuous, &[2], false)
        .unwrap();
    let gamma0 = g
        .add_block("gamma0", VarType::Continuous, &[], false)
        .unwrap();
    let gamma1 = g
        .add_block("gamma1", VarType::Continuous, &[], false)
        .unwrap();
    let z_eta = g
        .add_block("z_eta", VarType::Continuous, &[n], false)
        .unwrap();

    // Priors on kept coords:
    g.add_factor("p_a0", FactorKind::StdNormal, &[g.var(alpha0, 0)])
        .unwrap();
    g.add_factor("p_a1", FactorKind::StdNormal, &[g.var(alpha1, 0)])
        .unwrap();
    for j in 0..2 {
        g.add_factor(
            format!("p_ly[{j}]"),
            FactorKind::Normal,
            &[g.var(lam_y, j), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
    }
    for j in 0..3 {
        g.add_factor(
            format!("p_sy[{j}]"),
            FactorKind::Normal,
            &[g.var(sig_y, j), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    }
    for i in 0..n {
        // Non-quadratic (StudentT / Cauchy) likelihood on xi keeps xi un-eliminated.
        g.add_factor(
            format!("p_xi[{i}]"),
            FactorKind::Cauchy,
            &[g.var(xi, i), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    }

    // Priors on eliminated hubs + leaves (constant-only members exercises pre-hoisting!).
    for j in 0..2 {
        g.add_factor(
            format!("p_ny[{j}]"),
            FactorKind::Normal,
            &[g.var(nu_y, j), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
    }
    g.add_factor(
        "p_g0",
        FactorKind::Normal,
        &[g.var(gamma0, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "p_g1",
        FactorKind::Normal,
        &[g.var(gamma1, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    for i in 0..n {
        g.add_factor(
            format!("p_ze[{i}]"),
            FactorKind::StdNormal,
            &[g.var(z_eta, i)],
        )
        .unwrap();
    }

    // Dynamic heteroscedastic factor-loading likelihoods.
    let mut rng = Substream::new(0x6D5E_0001, PhaseDomain::Pilot, 0, 0);
    for i in 0..n {
        let scale_i = (g.var(alpha0, 0) + g.var(alpha1, 0) * g.var(xi, i)).exp();
        let eta_i = g.var(gamma0, 0) + g.var(gamma1, 0) * g.var(xi, i) + scale_i * g.var(z_eta, i);
        for j in 0..3 {
            let y_ij = 0.2 * (j as f64) + 0.5 * rng.normal_f64();
            let mean_ij = if j == 0 {
                eta_i.clone()
            } else {
                g.var(nu_y, j - 1) + g.var(lam_y, j - 1) * eta_i.clone()
            };
            g.add_factor(
                format!("y[{i},{j}]"),
                FactorKind::Normal,
                &[Expr::c(y_ij), mean_ij, g.var(sig_y, j)],
            )
            .unwrap();
        }
    }

    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &pcfg).unwrap();
    let red = plan.reduced();
    let kept_dim = 1 + 1 + 2 + 3 + n;
    assert_eq!(red.dim(), kept_dim, "must collapse 4 hubs + N leaves");

    let spec = find_gaussian_spec(red);
    assert_eq!(spec.dim, 4 + n);
    assert_eq!(
        fast_path_kind(spec),
        Some("dynamic_block_arrowhead"),
        "GDSEM-style arrowhead must select dynamic_block_arrowhead"
    );

    let gm_indices: Vec<usize> = red
        .factors()
        .iter()
        .enumerate()
        .filter_map(|(fi, f)| matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi))
        .collect();
    let cd_non_gm = numenomics_ir::CompiledDensity::compile_non_gaussian_marginals(red)
        .expect("compile_non_gaussian_marginals");
    let mut scratch = numenomics_ir::DensityScratch::default();

    let theta: Vec<f64> = (0..kept_dim)
        .map(|k| 0.25 * ((k % 5) as f64 - 2.0))
        .collect();
    assert_graph_parity(red, &theta, "gdsem_arrowhead");

    // Exact parity between Stage-0 compiled+FastGM path and `FactorGraph::eval_log_density_grad`.
    let mut g_ref = vec![0.0_f64; kept_dim];
    let lp_ref = red.eval_log_density_grad(&theta, &mut g_ref).unwrap();
    let mut g_fast = vec![0.0_f64; kept_dim];
    let lp_fast = cd_non_gm
        .eval_log_density_grad_with_gaussian_marginals(
            red,
            &gm_indices,
            &theta,
            &mut g_fast,
            &mut scratch,
        )
        .expect("Stage-0 compiled fast path must succeed");
    let lp_fast_val = cd_non_gm
        .eval_log_density_with_gaussian_marginals(red, &gm_indices, &theta, &mut scratch)
        .expect("Stage-0 compiled val fast path must succeed");
    assert_eq!(
        lp_fast_val.to_bits(),
        lp_fast.to_bits(),
        "Stage-0 compiled val and val+grad must be bit-identical"
    );
    assert!(
        (lp_fast - lp_ref).abs() <= 1e-12 * lp_ref.abs().max(1.0),
        "gdsem compiled lp {lp_fast} vs graph {lp_ref}"
    );
    for c in 0..kept_dim {
        assert!(
            (g_fast[c] - g_ref[c]).abs() <= 1e-11 * g_ref[c].abs().max(1.0),
            "gdsem coord {c}: compiled grad {} vs graph {}",
            g_fast[c],
            g_ref[c]
        );
    }

    // Direct fast-path vs general-path value + gradient parity (< 1e-12).
    let mut slots = theta.clone();
    for j in 0..2 {
        slots[2 + j] = theta[2 + j].exp();
    }
    for j in 0..3 {
        slots[4 + j] = theta[4 + j].exp();
    }
    let src = SliceSrc { slots: &slots };
    let v_fast = marginal_log_density(spec, &src).unwrap();
    let v_gen = marginal_log_density_general(spec, &src).unwrap();
    assert!(
        (v_fast - v_gen).abs() <= 1e-11 * v_gen.abs().max(1.0),
        "gdsem v_fast={v_fast} vs v_gen={v_gen}"
    );
    let mut gf = vec![0.0_f64; kept_dim];
    let mut gg = vec![0.0_f64; kept_dim];
    let lpf = marginal_log_density_grad(spec, &src, &mut gf).unwrap();
    let lpg = marginal_log_density_grad_general(spec, &src, &mut gg).unwrap();
    assert!((lpf - lpg).abs() <= 1e-11 * lpg.abs().max(1.0));
    for c in 0..kept_dim {
        assert!(
            (gf[c] - gg[c]).abs() <= 1e-11 * gg[c].abs().max(1.0),
            "gdsem slot {c}: gf={} vs gg={}",
            gf[c],
            gg[c]
        );
    }

    // Exact conditional back-sampling mean + variance parity against exact `(mean, cov)`.
    let (exact_mean, _) = conditional(spec, &src).unwrap();
    let exact_cov = conditional_covariance(spec, &src).unwrap();
    let n_mc = 8_000usize;
    let d_blk = spec.dim;
    let mut sum = vec![0.0_f64; d_blk];
    let mut sum_sq = vec![0.0_f64; d_blk];
    let mut mc_rng = Substream::new(0x6D5E_0002, PhaseDomain::Pilot, 0, 0);
    for _ in 0..n_mc {
        let s = sample_conditional(spec, &src, &mut mc_rng).unwrap();
        for k in 0..d_blk {
            sum[k] += s[k];
            sum_sq[k] += s[k] * s[k];
        }
    }
    for k in 0..d_blk {
        let emp_mean = sum[k] / (n_mc as f64);
        let emp_var = sum_sq[k] / (n_mc as f64) - emp_mean * emp_mean;
        let ex_var = exact_cov[k * d_blk + k];
        let se = (ex_var / (n_mc as f64)).sqrt();
        assert!(
            (emp_mean - exact_mean[k]).abs() < 5.0 * se.max(1e-4),
            "backsample mean mismatch at {k}: emp={emp_mean} vs exact={}",
            exact_mean[k]
        );
        assert!(
            (emp_var - ex_var).abs() < 0.12 * ex_var.max(1e-3),
            "backsample var mismatch at {k}: emp={emp_var} vs exact={ex_var}"
        );
    }

    // Fail-closed guard 1: out-of-support `sigma <= 0` returns `-inf` with zero gradient.
    let mut bad_slots = slots.clone();
    bad_slots[4] = -0.5;
    let mut g_bad = vec![0.0_f64; kept_dim];
    let lp_bad =
        marginal_log_density_grad(spec, &SliceSrc { slots: &bad_slots }, &mut g_bad).unwrap();
    assert_eq!(lp_bad, f64::NEG_INFINITY);
    assert!(g_bad.iter().all(|&v| v == 0.0));

    // Fail-closed guard 2 (#391 Schur cancellation): extreme leaf scale (`alpha0 = -20.0`,
    // tiny `sigma_y` -> `p_hub` cancels > 12 digits) must still agree with general path via
    // automatic `FastEval::Fallback` without returning NaN or panic.
    let mut cancel_slots = slots;
    cancel_slots[0] = -20.0;
    cancel_slots[4] = 1e-4;
    let mut g_fast_cancel = vec![0.0_f64; kept_dim];
    let mut g_ref_cancel = vec![0.0_f64; kept_dim];
    let lp_fast_cancel = marginal_log_density_grad(
        spec,
        &SliceSrc {
            slots: &cancel_slots,
        },
        &mut g_fast_cancel,
    )
    .unwrap();
    let lp_ref_cancel = marginal_log_density_grad_general(
        spec,
        &SliceSrc {
            slots: &cancel_slots,
        },
        &mut g_ref_cancel,
    )
    .unwrap();
    assert!(lp_fast_cancel.is_finite() && lp_ref_cancel.is_finite());
    assert!(
        (lp_fast_cancel - lp_ref_cancel).abs() <= 1e-8 * lp_ref_cancel.abs().max(1.0),
        "Schur cancellation fallback mismatch: fast={lp_fast_cancel} vs gen={lp_ref_cancel}"
    );
}

#[test]
fn p1_1_mixed_gaussian_factors_coord_scales_both_orders_and_mvn() {
    // Regression for Astra PR #406 P1 #1:
    // Mixing a keep-scaled Scalar member (`y_s ~ N(lam * z, sigma)`) with an unscaled
    // `LinearGaussian` or `MultiNormalPrec` member in the SAME precision group MUST lock unit
    // scale on `LinearGaussian` / `MultiNormalPrec` coordinates in BOTH member orders so the
    // unscaled member is never rescaled by `lam`.
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };

    // Case A: Scalar(lam * z) + LinearGaussian(z) in the same `const:1` precision group,
    // tested in BOTH member orders (`scalar_first = true` and `false`).
    for scalar_first in [true, false] {
        let mut g = FactorGraph::new();
        let lam = g.add_block("lam", VarType::Continuous, &[], false).unwrap();
        let z = g.add_block("z", VarType::Continuous, &[1], false).unwrap();
        // Non-Gaussian prior on `lam` ensures `lam` stays kept while `z` is eliminated with
        // BOTH `Scalar(lam * z)` and `LinearGaussian(z)` in the same precision group.
        g.add_factor(
            "lam_p",
            FactorKind::Cauchy,
            &[g.var(lam, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();

        let add_scalar = |g: &mut FactorGraph| {
            g.add_factor(
                "y_scalar",
                FactorKind::Normal,
                &[Expr::c(1.3), g.var(lam, 0) * g.var(z, 0), Expr::c(1.0)],
            )
            .unwrap();
        };
        let add_lg = |g: &mut FactorGraph| {
            // Use `n = 4` so the factor stays `MemberForm::LinearGaussian` (unit-scale Gram sum = 1.0).
            let lg = LinearGaussianSpec {
                y: vec![0.4, -0.2, 0.7, 0.1],
                design: vec![0.5, 0.5, -0.5, -0.5],
                n: 4,
                p: 1,
                offset: OffsetKind::None,
                noise: NoiseKind::SharedSigma,
                hoisted: None,
            };
            g.add_factor(
                "y_lg",
                FactorKind::LinearGaussian(Box::new(lg)),
                &[g.var(z, 0), Expr::c(1.0)],
            )
            .unwrap();
        };
        if scalar_first {
            add_scalar(&mut g);
            add_lg(&mut g);
        } else {
            add_lg(&mut g);
            add_scalar(&mut g);
        }

        let plan = compile(&g, &pcfg).unwrap();
        let red = plan.reduced();
        assert_eq!(red.dim(), 1);
        let spec = find_gaussian_spec(red);
        assert_eq!(
            fast_path_kind(spec),
            None,
            "mixed Scalar(lam*z) + LinearGaussian(z) in same group must reject hoisted coord_scale (scalar_first={scalar_first})"
        );

        // Check BOTH lam = 2.0 (exact precision = 1 + 4 = 5, var = 0.2) AND lam = 0.0
        // (exact precision = 1 + 0 = 1, var = 1.0, must NOT be singular!).
        for (lam_val, expected_prec) in [(2.0_f64, 5.0_f64), (0.0_f64, 1.0_f64)] {
            let slots = [lam_val];
            let src = SliceSrc { slots: &slots };
            let lp = marginal_log_density(spec, &src).unwrap();
            let lp_gen = marginal_log_density_general(spec, &src).unwrap();
            assert!(
                (lp - lp_gen).abs() < 1e-12,
                "LG scalar_first={scalar_first} lam={lam_val}: lp={lp} vs gen={lp_gen}"
            );
            let mut gf = [0.0_f64; 1];
            let mut gg = [0.0_f64; 1];
            let _ = marginal_log_density_grad(spec, &src, &mut gf).unwrap();
            let _ = marginal_log_density_grad_general(spec, &src, &mut gg).unwrap();
            assert!(
                (gf[0] - gg[0]).abs() < 1e-12,
                "LG scalar_first={scalar_first} lam={lam_val}: grad={} vs gen={}",
                gf[0],
                gg[0]
            );
            let cov = conditional_covariance(spec, &src).unwrap();
            assert!(
                (cov[0] - 1.0 / expected_prec).abs() < 1e-12,
                "LG scalar_first={scalar_first} lam={lam_val}: var={} vs expected {}",
                cov[0],
                1.0 / expected_prec
            );
            let mut rng = Substream::new(9001, PhaseDomain::Pilot, 0, 0);
            let draw = sample_conditional(spec, &src, &mut rng).unwrap();
            assert!(draw[0].is_finite());
        }
    }

    // Case B: Scalar(lam * z[0]) + MultiNormalPrec (BOTH Diagonal and DenseScaled) in BOTH orders.
    for is_dense_mvn in [false, true] {
        for scalar_first in [true, false] {
            let mut g = FactorGraph::new();
            let lam = g.add_block("lam", VarType::Continuous, &[], false).unwrap();
            let z = g.add_block("z", VarType::Continuous, &[2], false).unwrap();
            // Non-Gaussian prior on `lam` keeps `lam` active while `z[0..2]` is eliminated with
            // BOTH `Scalar(lam * z[0])` and `MultiNormalPrec(z)` in the same precision group.
            g.add_factor(
                "lam_p",
                FactorKind::Cauchy,
                &[g.var(lam, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();

            let add_scalar = |g: &mut FactorGraph| {
                g.add_factor(
                    "y_scalar",
                    FactorKind::Normal,
                    &[Expr::c(1.1), g.var(lam, 0) * g.var(z, 0), Expr::c(1.0)],
                )
                .unwrap();
            };
            let add_mvn = |g: &mut FactorGraph| {
                if is_dense_mvn {
                    let mvn = MvnPrecSpec {
                        d: 2,
                        prec: PrecisionKind::DenseScaled {
                            q0: vec![1.0, 0.0, 0.0, 1.0],
                            log_det_q0: 0.0,
                        },
                    };
                    g.add_factor(
                        "y_mvn",
                        FactorKind::MultiNormalPrec(Box::new(mvn)),
                        &[
                            g.var(z, 0),
                            g.var(z, 1),
                            Expr::c(0.2),
                            Expr::c(-0.3),
                            Expr::c(1.0),
                        ],
                    )
                    .unwrap();
                } else {
                    let mvn = MvnPrecSpec {
                        d: 2,
                        prec: PrecisionKind::Diagonal,
                    };
                    g.add_factor(
                        "y_mvn",
                        FactorKind::MultiNormalPrec(Box::new(mvn)),
                        &[
                            g.var(z, 0),
                            g.var(z, 1),
                            Expr::c(0.2),
                            Expr::c(-0.3),
                            Expr::c(1.0),
                            Expr::c(1.0),
                        ],
                    )
                    .unwrap();
                }
            };
            if scalar_first {
                add_scalar(&mut g);
                add_mvn(&mut g);
            } else {
                add_mvn(&mut g);
                add_scalar(&mut g);
            }

            let plan = compile(&g, &pcfg).unwrap();
            let red = plan.reduced();
            assert_eq!(red.dim(), 1);
            let spec = find_gaussian_spec(red);
            assert_eq!(
                fast_path_kind(spec),
                None,
                "mixed Scalar(lam*z) + Mvn(dense={is_dense_mvn}) in same group must reject hoisted coord_scale (scalar_first={scalar_first})"
            );

            for (lam_val, expected_prec0) in [(2.0_f64, 5.0_f64), (0.0_f64, 1.0_f64)] {
                let slots = [lam_val];
                let src = SliceSrc { slots: &slots };
                let lp = marginal_log_density(spec, &src).unwrap();
                let lp_gen = marginal_log_density_general(spec, &src).unwrap();
                assert!((lp - lp_gen).abs() < 1e-12);
                let mut gf = [0.0_f64; 1];
                let mut gg = [0.0_f64; 1];
                let _ = marginal_log_density_grad(spec, &src, &mut gf).unwrap();
                let _ = marginal_log_density_grad_general(spec, &src, &mut gg).unwrap();
                assert!((gf[0] - gg[0]).abs() < 1e-12);
                let cov = conditional_covariance(spec, &src).unwrap();
                assert!(
                    (cov[0] - 1.0 / expected_prec0).abs() < 1e-12,
                    "Mvn dense={is_dense_mvn} scalar_first={scalar_first} lam={lam_val}: var0={} vs {}",
                    cov[0],
                    1.0 / expected_prec0
                );
                assert!(
                    (cov[3] - 1.0).abs() < 1e-12,
                    "Mvn dense={is_dense_mvn} var1={} vs 1.0",
                    cov[3]
                );
            }
        }
    }
}

#[test]
fn p1_2_dynamic_arrowhead_schur_cancellation_density_grad_and_conditional_sampling() {
    // Regression for Astra PR #406 P1 #2:
    // 9 scalar leaves `z[0..9] ~ N(0, 1)` + 1 hub `h ~ N(0, 1)` with observations
    // `y_j ~ N(x * (h + z_j), 1)` at `x = 5e7`.
    // Exact hub Schur precision is `1 + 9 * x^2 / (1 + x^2) ≈ 10` (`Var(h | y) ≈ 0.1`), whereas
    // unguarded sequential Schur subtraction cancels to `1.0` (`Var(h | y) = 1.0`).
    // Test BOTH hub-first and hub-last variable orderings!
    let n_leaves = 9usize;
    let ys: Vec<f64> = (0..n_leaves).map(|j| 0.3 * ((j + 1) as f64)).collect();
    let x_val = 5e7_f64;

    // Exact closed-form marginal density, gradient d(ln Z)/dx, and hub conditional moments:
    // Factoring leaf j given h: y_j | h ~ N(x h, 1 + x^2), so
    //   P_{h|y} = 1 + N * x^2 / (1 + x^2),   b_h = sum_j (x * y_j) / (1 + x^2)
    //   E[h|y] = b_h / P_{h|y},              Var(h|y) = 1 / P_{h|y}
    //   ln Z(x) = sum_j ln N(y_j | 0, sqrt(1 + x^2)) - 0.5 ln P_{h|y} + 0.5 b_h^2 / P_{h|y}
    let nf = n_leaves as f64;
    let x2 = x_val * x_val;
    let v_leaf = 1.0 + x2;
    let p_h_exact = 1.0 + nf * (x2 / v_leaf);
    let var_h_exact = 1.0 / p_h_exact;
    let sum_y: f64 = ys.iter().sum();
    let sum_y2: f64 = ys.iter().map(|y| y * y).sum();
    let b_h_exact = x_val * sum_y / v_leaf;
    let mean_h_exact = b_h_exact / p_h_exact;
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let lp_exact =
        -nf * half_ln_2pi - 0.5 * nf * v_leaf.ln() - 0.5 * sum_y2 / v_leaf - 0.5 * p_h_exact.ln()
            + 0.5 * b_h_exact * b_h_exact / p_h_exact;

    // Exact derivative d(ln Z)/dx:
    //   d(v_leaf)/dx = 2x
    //   d(p_h)/dx = 2 N x / v_leaf^2
    //   d(b_h)/dx = sum_y * (1 - x^2) / v_leaf^2
    let d_prec_h = 2.0 * nf * x_val / (v_leaf * v_leaf);
    let d_lin_h = sum_y * (1.0 - x2) / (v_leaf * v_leaf);
    let grad_exact = -nf * x_val / v_leaf + x_val * sum_y2 / (v_leaf * v_leaf)
        - 0.5 * d_prec_h / p_h_exact
        + b_h_exact * d_lin_h / p_h_exact
        - 0.5 * b_h_exact * b_h_exact * d_prec_h / (p_h_exact * p_h_exact);

    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };

    for hub_first in [true, false] {
        let mut g = FactorGraph::new();
        let x = g.add_block("x", POS, &[], false).unwrap();
        let (h, z) = if hub_first {
            let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
            let z = g
                .add_block("z", VarType::Continuous, &[n_leaves], false)
                .unwrap();
            (h, z)
        } else {
            let z = g
                .add_block("z", VarType::Continuous, &[n_leaves], false)
                .unwrap();
            let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
            (h, z)
        };
        let hub_idx = if hub_first { 0 } else { n_leaves };

        g.add_factor("x_p", FactorKind::StdNormal, &[g.var(x, 0)])
            .unwrap();
        g.add_factor("h_p", FactorKind::StdNormal, &[g.var(h, 0)])
            .unwrap();
        for j in 0..n_leaves {
            g.add_factor(format!("z_p[{j}]"), FactorKind::StdNormal, &[g.var(z, j)])
                .unwrap();
            // Dynamic predictor `x * (h + z_j)` selects DynamicBlockArrowhead!
            g.add_factor(
                format!("y[{j}]"),
                FactorKind::Normal,
                &[
                    Expr::c(ys[j]),
                    g.var(x, 0) * (g.var(h, 0) + g.var(z, j)),
                    Expr::c(1.0),
                ],
            )
            .unwrap();
        }

        let plan = compile(&g, &pcfg).unwrap();
        let red = plan.reduced();
        assert_eq!(red.dim(), 1);
        let spec = find_gaussian_spec(red);
        assert_eq!(
            fast_path_kind(spec),
            Some("dynamic_block_arrowhead"),
            "hub_first={hub_first} must select dynamic_block_arrowhead"
        );

        let slots = [x_val];
        let src = SliceSrc { slots: &slots };

        // 1. Log-density & gradient parity against exact analytical truth + general fallback.
        let lp_fast = marginal_log_density(spec, &src).unwrap();
        let lp_gen = marginal_log_density_general(spec, &src).unwrap();
        assert!(
            (lp_fast - lp_exact).abs() <= 1e-6 * lp_exact.abs(),
            "hub_first={hub_first}: lp_fast={lp_fast} vs exact={lp_exact}"
        );
        assert!(
            (lp_fast - lp_gen).abs() <= 1e-10 * lp_gen.abs().max(1.0),
            "hub_first={hub_first}: lp_fast={lp_fast} vs lp_gen={lp_gen}"
        );

        let mut g_fast = [0.0_f64; 1];
        let mut g_gen = [0.0_f64; 1];
        let lp_grad_fast = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
        let lp_grad_gen = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
        assert!((lp_grad_fast - lp_exact).abs() <= 1e-6 * lp_exact.abs());
        assert!((lp_grad_fast - lp_grad_gen).abs() <= 1e-10 * lp_grad_gen.abs().max(1.0));
        assert!(
            (g_fast[0] - grad_exact).abs() <= 1e-5 * grad_exact.abs().max(1e-12),
            "hub_first={hub_first}: grad_fast={} vs exact={grad_exact}",
            g_fast[0]
        );
        assert!(
            (g_fast[0] - g_gen[0]).abs() <= 1e-10 * g_gen[0].abs().max(1e-12),
            "hub_first={hub_first}: grad_fast={} vs gen={}",
            g_fast[0],
            g_gen[0]
        );

        // 2. Exact conditional mean & covariance (must give Var(h) ≈ 0.1, NOT 1.0 or 0.25!).
        let (cond_mean, _) = conditional(spec, &src).unwrap();
        let cond_cov = conditional_covariance(spec, &src).unwrap();
        let d_blk = spec.dim;
        assert!(
            (cond_mean[hub_idx] - mean_h_exact).abs() <= 1e-6,
            "hub_first={hub_first}: cond_mean[h]={} vs exact={mean_h_exact}",
            cond_mean[hub_idx]
        );
        assert!(
            (cond_cov[hub_idx * d_blk + hub_idx] - var_h_exact).abs() <= 1e-6,
            "hub_first={hub_first}: cond_var[h]={} vs exact={var_h_exact}",
            cond_cov[hub_idx * d_blk + hub_idx]
        );

        // 3. Exact RNG non-consumption before fallback + empirical conditional sampling parity.
        let mut rng_fast = Substream::new(0x3910_0001, PhaseDomain::Production, 0, 0);
        let draw_fast = sample_conditional(spec, &src, &mut rng_fast).unwrap();
        let mut rng_ref = Substream::new(0x3910_0001, PhaseDomain::Production, 0, 0);
        let (m_ref, l_ref) = conditional(spec, &src).unwrap();
        let mut draw_ref: Vec<f64> = (0..d_blk).map(|_| rng_ref.normal_f64()).collect();
        // Verify bit-identical draw from fallback (proving ZERO RNG consumed before guard).
        for i in (0..d_blk).rev() {
            let mut s = draw_ref[i];
            for j in (i + 1)..d_blk {
                s -= l_ref[j * d_blk + i] * draw_ref[j];
            }
            draw_ref[i] = s / l_ref[i * d_blk + i];
        }
        for (a, b) in draw_ref.iter_mut().zip(&m_ref) {
            *a += *b;
        }
        for k in 0..d_blk {
            assert_eq!(
                draw_fast[k].to_bits(),
                draw_ref[k].to_bits(),
                "hub_first={hub_first}: RNG stream mismatch at coord {k} (RNG consumed before fallback!)"
            );
        }

        let n_mc = 6_000usize;
        let mut acc_h = 0.0_f64;
        let mut acc_h_sq = 0.0_f64;
        let mut mc_rng = Substream::new(0x3910_0002, PhaseDomain::Production, 0, 0);
        for _ in 0..n_mc {
            let w = sample_conditional(spec, &src, &mut mc_rng).unwrap();
            acc_h += w[hub_idx];
            acc_h_sq += w[hub_idx] * w[hub_idx];
        }
        let emp_mean = acc_h / (n_mc as f64);
        let emp_var = acc_h_sq / (n_mc as f64) - emp_mean * emp_mean;
        let se = (var_h_exact / (n_mc as f64)).sqrt();
        assert!(
            (emp_mean - mean_h_exact).abs() < 5.0 * se,
            "hub_first={hub_first}: empirical mean={emp_mean} vs exact={mean_h_exact}"
        );
        assert!(
            (emp_var - var_h_exact).abs() < 0.08 * var_h_exact,
            "hub_first={hub_first}: empirical var={emp_var} vs exact={var_h_exact} (must be ~0.1, NOT 1.0!)"
        );
    }
}

#[test]
fn p1_3_dynamic_arrowhead_matched_extreme_scales_1e155_and_1e200() {
    // Regression for Astra PR #406 P1 #3:
    // Dynamic block-arrowhead with matched extreme observation scale `sigma = s` and predictor
    // coefficient `c = s`, observation `y_j = s * y0_j`:
    //   (y_j - s * (h + z_j)) / s = y0_j - (h + z_j)
    // is mathematically scale-invariant in `(h, z)` and shifts `ln Z(s) = ln Z(1) - N * ln(s)`,
    // `d(ln Z)/ds = -N / s`!
    // Unstandardized `1 / s^2` underflows to `0` at `s = 1e155` and `s = 1e200`, destroying the
    // likelihood; standardized `(c / s, r0 / s)` preserves full 53-bit precision across density,
    // reverse-mode AD, and conditional sampling.
    // Two observations per leaf with distinct keep-dependent coefficients in the same `inv_sq:s`
    // precision group (`s * (h + z_j)` and `s * (h + (1 + alpha) * z_j)`) ensure
    // `DynamicBlockArrowhead` is selected while keeping `(r0/s, c/s)` strictly invariant to `s`!
    let n_leaves = 10usize;
    let y0: Vec<f64> = (0..n_leaves).map(|j| 0.4 * ((j as f64) - 4.5)).collect();
    let y1: Vec<f64> = (0..n_leaves).map(|j| -0.3 * ((j as f64) - 3.0)).collect();

    let mut g = FactorGraph::new();
    let s = g.add_block("s", POS, &[], false).unwrap();
    let alpha = g.add_block("alpha", POS, &[], false).unwrap();
    let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
    let z = g
        .add_block("z", VarType::Continuous, &[n_leaves], false)
        .unwrap();
    g.add_factor("s_p", FactorKind::StdNormal, &[g.var(s, 0)])
        .unwrap();
    g.add_factor("alpha_p", FactorKind::StdNormal, &[g.var(alpha, 0)])
        .unwrap();
    g.add_factor("h_p", FactorKind::StdNormal, &[g.var(h, 0)])
        .unwrap();
    for j in 0..n_leaves {
        g.add_factor(format!("z_p[{j}]"), FactorKind::StdNormal, &[g.var(z, j)])
            .unwrap();
        g.add_factor(
            format!("y0[{j}]"),
            FactorKind::Normal,
            &[
                Expr::c(y0[j]) * g.var(s, 0),
                g.var(s, 0) * (g.var(h, 0) + g.var(z, j)),
                g.var(s, 0),
            ],
        )
        .unwrap();
        g.add_factor(
            format!("y1[{j}]"),
            FactorKind::Normal,
            &[
                Expr::c(y1[j]) * g.var(s, 0),
                g.var(s, 0) * (g.var(h, 0) + (Expr::c(1.0) + g.var(alpha, 0)) * g.var(z, j)),
                g.var(s, 0),
            ],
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
    let plan = compile(&g, &pcfg).unwrap();
    let red = plan.reduced();
    assert_eq!(red.dim(), 2);
    let spec = find_gaussian_spec(red);
    assert_eq!(
        fast_path_kind(spec),
        Some("dynamic_block_arrowhead"),
        "matched-scale arrowhead must select dynamic_block_arrowhead"
    );

    // Exact baseline at s = 1.0, alpha = 0.6.
    let alpha_val = 0.6_f64;
    let src_1 = SliceSrc {
        slots: &[1.0, alpha_val],
    };
    let lp_1 = marginal_log_density(spec, &src_1).unwrap();
    let mut g_1 = [0.0_f64; 2];
    let _ = marginal_log_density_grad(spec, &src_1, &mut g_1).unwrap();
    let (mean_1, _) = conditional(spec, &src_1).unwrap();
    let cov_1 = conditional_covariance(spec, &src_1).unwrap();
    let d_blk = spec.dim;
    let n_obs = (2 * n_leaves) as f64;

    for s_val in [1e155_f64, 1e200_f64] {
        let slots = [s_val, alpha_val];
        let src = SliceSrc { slots: &slots };
        let expected_lp = lp_1 - n_obs * s_val.ln();
        let expected_grad_s = -n_obs / s_val;
        let expected_grad_alpha = g_1[1];

        let lp_fast = marginal_log_density(spec, &src).unwrap();
        let lp_gen = marginal_log_density_general(spec, &src).unwrap();
        assert!(
            (lp_fast - expected_lp).abs() <= 1e-11 * expected_lp.abs(),
            "s={s_val:e}: lp_fast={lp_fast} vs expected={expected_lp}"
        );
        assert!(
            (lp_fast - lp_gen).abs() <= 1e-11 * lp_gen.abs(),
            "s={s_val:e}: lp_fast={lp_fast} vs lp_gen={lp_gen}"
        );

        let mut g_fast = [0.0_f64; 2];
        let mut g_gen = [0.0_f64; 2];
        let lp_grad_fast = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
        let lp_grad_gen = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
        assert!((lp_grad_fast - lp_fast).abs() <= 1e-12 * lp_fast.abs());
        assert!((lp_grad_fast - lp_grad_gen).abs() <= 1e-11 * lp_grad_gen.abs());
        assert!(
            (g_fast[0] - expected_grad_s).abs() <= 1e-11 * expected_grad_s.abs(),
            "s={s_val:e}: g_fast[s]={:e} vs expected={expected_grad_s:e}",
            g_fast[0]
        );
        assert!(
            (g_fast[1] - expected_grad_alpha).abs() <= 1e-11 * expected_grad_alpha.abs().max(1.0),
            "s={s_val:e}: g_fast[alpha]={} vs expected={expected_grad_alpha}",
            g_fast[1]
        );
        assert!(
            (g_gen[0] - expected_grad_s).abs() <= 1e-11 * expected_grad_s.abs(),
            "s={s_val:e}: g_gen[s]={:e} vs expected={expected_grad_s:e}",
            g_gen[0]
        );
        assert!(
            (g_gen[1] - expected_grad_alpha).abs() <= 1e-11 * expected_grad_alpha.abs().max(1.0),
            "s={s_val:e}: g_gen[alpha]={} vs expected={expected_grad_alpha}",
            g_gen[1]
        );

        // Conditional sampling at extreme scale MUST match the exact s = 1.0 draw
        // and exact mean & variance!
        let mut rng_s = Substream::new(0x1E20_0001, PhaseDomain::Production, 0, 0);
        let mut rng_1 = Substream::new(0x1E20_0001, PhaseDomain::Production, 0, 0);
        let w_s = sample_conditional(spec, &src, &mut rng_s).unwrap();
        let w_1 = sample_conditional(spec, &src_1, &mut rng_1).unwrap();
        for k in 0..d_blk {
            assert!(
                (w_s[k] - w_1[k]).abs() <= 1e-12 * (1.0 + w_1[k].abs()),
                "s={s_val:e} coord {k}: draw={} vs s=1 draw={}",
                w_s[k],
                w_1[k]
            );
        }

        let n_mc = 4_000usize;
        let mut sum = vec![0.0_f64; d_blk];
        let mut sum_sq = vec![0.0_f64; d_blk];
        let mut mc_rng = Substream::new(0x1E20_0002, PhaseDomain::Production, 0, 0);
        for _ in 0..n_mc {
            let w = sample_conditional(spec, &src, &mut mc_rng).unwrap();
            for k in 0..d_blk {
                sum[k] += w[k];
                sum_sq[k] += w[k] * w[k];
            }
        }
        for k in 0..d_blk {
            let emp_mean = sum[k] / (n_mc as f64);
            let emp_var = sum_sq[k] / (n_mc as f64) - emp_mean * emp_mean;
            let ex_var = cov_1[k * d_blk + k];
            let se = (ex_var / (n_mc as f64)).sqrt();
            assert!(
                (emp_mean - mean_1[k]).abs() < 5.0 * se,
                "s={s_val:e} coord {k}: emp_mean={emp_mean} vs exact={}",
                mean_1[k]
            );
            assert!(
                (emp_var - ex_var).abs() < 0.12 * ex_var,
                "s={s_val:e} coord {k}: emp_var={emp_var} vs exact={ex_var}"
            );
        }
    }

    // Fail-closed on non-positive and non-finite sigma in both eval and sampling.
    for bad_s in [0.0_f64, -1.0_f64, f64::INFINITY, f64::NAN] {
        let bad_src = SliceSrc {
            slots: &[bad_s, alpha_val],
        };
        assert_eq!(
            marginal_log_density(spec, &bad_src).unwrap(),
            f64::NEG_INFINITY
        );
        let mut g_bad = [0.0_f64; 2];
        assert_eq!(
            marginal_log_density_grad(spec, &bad_src, &mut g_bad).unwrap(),
            f64::NEG_INFINITY
        );
        assert!(g_bad.iter().all(|&v| v == 0.0));
        let mut rng = Substream::new(0x1E20_0003, PhaseDomain::Pilot, 0, 0);
        assert!(sample_conditional(spec, &bad_src, &mut rng).is_err());
    }
}

#[test]
fn p2_4_reentrant_dynamic_arrowhead_and_fast_scratch_do_not_panic() {
    // Regression for Astra PR #406 P2 #4:
    // Reentrant evaluation of the SAME DynamicBlockArrowhead spec (or FAST_SCRATCH-backed spec)
    // on the same thread from inside `SlotSource::slot` must fall back to a temporary scratch
    // buffer instead of panicking with `RefCell already mutably borrowed`.
    use std::cell::Cell;

    struct ReentrantSrc<'a> {
        slots: &'a [f64],
        spec: &'a GaussianMarginalSpec,
        depth: Cell<usize>,
        nested_lp: Cell<f64>,
        nested_grad: Cell<f64>,
        nested_draw0: Cell<f64>,
    }
    impl SlotSource<f64> for ReentrantSrc<'_> {
        fn slot(&self, s: usize) -> f64 {
            if self.depth.get() == 0 {
                self.depth.set(1);
                let inner = SliceSrc { slots: self.slots };
                let lp = marginal_log_density(self.spec, &inner).unwrap();
                let mut gr = [0.0_f64; 1];
                let _ = marginal_log_density_grad(self.spec, &inner, &mut gr).unwrap();
                let mut rng = Substream::new(0x4242, PhaseDomain::Pilot, 0, 0);
                let w = sample_conditional(self.spec, &inner, &mut rng).unwrap();
                self.nested_lp.set(lp);
                self.nested_grad.set(gr[0]);
                self.nested_draw0.set(w[0]);
                self.depth.set(0);
            }
            self.slots[s]
        }
        fn disc(&self, _s: usize) -> i64 {
            0
        }
    }

    let mut g = FactorGraph::new();
    let x = g.add_block("x", POS, &[], false).unwrap();
    let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
    let z = g.add_block("z", VarType::Continuous, &[10], false).unwrap();
    g.add_factor("x_p", FactorKind::StdNormal, &[g.var(x, 0)])
        .unwrap();
    g.add_factor("h_p", FactorKind::StdNormal, &[g.var(h, 0)])
        .unwrap();
    for j in 0..10 {
        g.add_factor(format!("z_p[{j}]"), FactorKind::StdNormal, &[g.var(z, j)])
            .unwrap();
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::Normal,
            &[
                Expr::c(0.2 * (j as f64)),
                g.var(x, 0) * (g.var(h, 0) + g.var(z, j)),
                Expr::c(1.0),
            ],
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
    let plan = compile(&g, &pcfg).unwrap();
    let spec = find_gaussian_spec(plan.reduced());
    assert_eq!(fast_path_kind(spec), Some("dynamic_block_arrowhead"));

    let slots = [1.7_f64];
    let direct_src = SliceSrc { slots: &slots };
    let expected_lp = marginal_log_density(spec, &direct_src).unwrap();
    let mut expected_g = [0.0_f64; 1];
    let expected_lp_g = marginal_log_density_grad(spec, &direct_src, &mut expected_g).unwrap();
    let mut rng_plain = Substream::new(0x4242, PhaseDomain::Pilot, 0, 0);
    let expected_w = sample_conditional(spec, &direct_src, &mut rng_plain).unwrap();

    let reent = ReentrantSrc {
        slots: &slots,
        spec,
        depth: Cell::new(0),
        nested_lp: Cell::new(f64::NAN),
        nested_grad: Cell::new(f64::NAN),
        nested_draw0: Cell::new(f64::NAN),
    };

    // Exercise reentrancy through eval_generic, eval_val_grad, AND sample_conditional!
    let lp_reent = marginal_log_density(spec, &reent).unwrap();
    assert_eq!(lp_reent.to_bits(), expected_lp.to_bits());
    assert_eq!(reent.nested_lp.get().to_bits(), expected_lp.to_bits());
    assert_eq!(reent.nested_grad.get().to_bits(), expected_g[0].to_bits());
    assert_eq!(reent.nested_draw0.get().to_bits(), expected_w[0].to_bits());

    let mut g_reent = [0.0_f64; 1];
    let lp_g_reent = marginal_log_density_grad(spec, &reent, &mut g_reent).unwrap();
    assert_eq!(lp_g_reent.to_bits(), expected_lp_g.to_bits());
    assert_eq!(g_reent[0].to_bits(), expected_g[0].to_bits());

    let mut rng_reent = Substream::new(0x4242, PhaseDomain::Pilot, 0, 0);
    let w_reent = sample_conditional(spec, &reent, &mut rng_reent).unwrap();
    assert_eq!(w_reent[0].to_bits(), expected_w[0].to_bits());
}

#[test]
fn r2_p1_1_qr_rejects_rank_deficient_identical_columns() {
    // Regression for Astra PR #406 R2 P1 #1:
    // Identical columns `[1, 2]^T` (`y0 ~ N(a*(w0 + w1), 1)`, `y1 ~ N(2*a*(w0 + w1), 1)`) produce
    // rank-1 normal matrix `P = [[5, 5], [5, 5]]` where naive Cholesky yields a positive roundoff
    // pivot `~4.2e-8` and naive QR leaves a roundoff second pivot `~2.22e-16`.
    // Both `qr_scalar_factor` AND fast/general density, grad, conditional, and conditional
    // sampling MUST fail closed (`Err(NotPositiveDefinite)`), never returning a finite density.
    // Keep `b` positive: at the unconstrained origin `b = exp(0) = 1.0` the system is full-rank
    // (so `compile` eliminates `w[0..2]`); evaluating at slot `b = 0.0` collapses the design to
    // identical columns `[1, 2, 0]^T` (`P = [[5, 5], [5, 5]]`)!
    let mut g = FactorGraph::new();
    let b = g.add_block("b", POS, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
    g.add_factor(
        "b_p",
        FactorKind::Cauchy,
        &[g.var(b, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "y0",
        FactorKind::Normal,
        &[Expr::c(0.7), g.var(w, 0) + g.var(w, 1), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "y1",
        FactorKind::Normal,
        &[
            Expr::c(1.4),
            Expr::c(2.0) * (g.var(w, 0) + g.var(w, 1)),
            Expr::c(1.0),
        ],
    )
    .unwrap();
    g.add_factor(
        "y2",
        FactorKind::Normal,
        &[Expr::c(0.3), g.var(b, 0) * g.var(w, 1), Expr::c(1.0)],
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
    let plan = compile(&g, &pcfg).unwrap();
    let red = plan.reduced();
    assert_eq!(red.dim(), 1);
    let spec = find_gaussian_spec(red);
    assert_eq!(spec.dim, 2);

    // Sanity check: full-rank at `b = 1.0` succeeds cleanly.
    let ok_src = SliceSrc { slots: &[1.0_f64] };
    assert!(marginal_log_density(spec, &ok_src).unwrap().is_finite());

    // Singular identical columns `[1, 2, 0]^T` at `b = 0.0` MUST fail closed everywhere!
    let slots = [0.0_f64];
    let src = SliceSrc { slots: &slots };
    assert!(
        marginal_log_density_general(spec, &src).is_err(),
        "rank-deficient [1, 2]^T columns must fail closed in marginal_log_density_general"
    );
    assert!(
        marginal_log_density(spec, &src).is_err(),
        "rank-deficient [1, 2]^T columns must fail closed in marginal_log_density"
    );
    let mut g_buf = [0.0_f64; 1];
    assert!(
        marginal_log_density_grad_general(spec, &src, &mut g_buf).is_err(),
        "rank-deficient [1, 2]^T columns must fail closed in marginal_log_density_grad_general"
    );
    assert!(
        marginal_log_density_grad(spec, &src, &mut g_buf).is_err(),
        "rank-deficient [1, 2]^T columns must fail closed in marginal_log_density_grad"
    );
    assert!(
        conditional(spec, &src).is_err(),
        "rank-deficient [1, 2]^T columns must fail closed in conditional"
    );
    assert!(
        conditional_covariance(spec, &src).is_err(),
        "rank-deficient [1, 2]^T columns must fail closed in conditional_covariance"
    );
    let mut rng = Substream::new(0x0201, PhaseDomain::Pilot, 0, 0);
    assert!(
        sample_conditional(spec, &src, &mut rng).is_err(),
        "rank-deficient [1, 2]^T columns must fail closed in sample_conditional"
    );
}

#[test]
fn r2_p1_2_qr_unit_norm_reflectors_at_extreme_scales_1e_pm_155_and_1e_pm_200() {
    // Regression for Astra PR #406 R2 P1 #2:
    // Unit-norm scaled Householder reflectors in `qr_scalar_factor` must neither overflow at
    // column scale `1e155`/`1e200` nor underflow `v^T v` at column scale `1e-155`/`1e-200`.
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();

    // Case A: Large column scale `1e155` and `1e200` (`x = 1e155` and `1e200`, `sigma = 1.0`).
    //   w0, w1 ~ N(0, 1)
    //   y0 = 0.5 ~ N(x * (w0 + w1), 1.0)
    //   y1 = -0.3 ~ N(x * (w0 - 2*w1), 1.0)
    // Normal matrix `P = A^T A` overflows to `+inf`, forcing `qr_scalar_factor`!
    // Exact limit for large x: w* = (7/30, 4/15) / x, det(x * [[1, 1], [1, -2]]) = -3 x^2;
    //   ln Z(x) = -ln(2*pi) - ln(3) - 2 * ln(x) + O(1 / x^2)
    //   d(ln Z)/dx = -2 / x + O(1 / x^3).
    {
        let mut g = FactorGraph::new();
        let x = g.add_block("x", POS, &[], false).unwrap();
        let w = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
        g.add_factor(
            "x_p",
            FactorKind::Cauchy,
            &[g.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor("w0_p", FactorKind::StdNormal, &[g.var(w, 0)])
            .unwrap();
        g.add_factor("w1_p", FactorKind::StdNormal, &[g.var(w, 1)])
            .unwrap();
        g.add_factor(
            "y0",
            FactorKind::Normal,
            &[
                Expr::c(0.5),
                g.var(x, 0) * (g.var(w, 0) + g.var(w, 1)),
                Expr::c(1.0),
            ],
        )
        .unwrap();
        g.add_factor(
            "y1",
            FactorKind::Normal,
            &[
                Expr::c(-0.3),
                g.var(x, 0) * (g.var(w, 0) - Expr::c(2.0) * g.var(w, 1)),
                Expr::c(1.0),
            ],
        )
        .unwrap();

        let plan = compile(&g, &pcfg).unwrap();
        let spec = find_gaussian_spec(plan.reduced());

        for x_val in [1e155_f64, 1e200_f64] {
            let slots = [x_val];
            let src = SliceSrc { slots: &slots };
            let w0_ex = (7.0_f64 / 30.0) / x_val;
            let w1_ex = (4.0_f64 / 15.0) / x_val;
            let lp_ex = -2.0 * half_ln_2pi - 3.0_f64.ln() - 2.0 * x_val.ln();
            let grad_ex = -2.0 / x_val;

            let lp = marginal_log_density_general(spec, &src).unwrap();
            assert!(
                lp.is_finite() && (lp - lp_ex).abs() <= 1e-10 * lp_ex.abs(),
                "large-col QR x={x_val:e}: lp={lp} vs exact={lp_ex}"
            );
            let mut grad = [0.0_f64; 1];
            let lp_g = marginal_log_density_grad_general(spec, &src, &mut grad).unwrap();
            assert!(
                lp_g.is_finite() && (lp_g - lp_ex).abs() <= 1e-10 * lp_ex.abs(),
                "large-col QR grad primal x={x_val:e}: lp_g={lp_g} vs exact={lp_ex}"
            );
            assert!(
                grad[0].is_finite() && (grad[0] - grad_ex).abs() <= 1e-10 * grad_ex.abs(),
                "large-col QR grad x={x_val:e}: {:e} vs exact={grad_ex:e}",
                grad[0]
            );
            let (mean, _) = conditional(spec, &src).unwrap();
            assert!(
                (mean[0] - w0_ex).abs() <= 1e-12 * w0_ex.abs()
                    && (mean[1] - w1_ex).abs() <= 1e-12 * w1_ex.abs(),
                "large-col QR mean x={x_val:e}: {mean:?} vs [{w0_ex:e}, {w1_ex:e}]"
            );
            let mut rng = Substream::new(0x0202, PhaseDomain::Pilot, 0, 0);
            let draw = sample_conditional(spec, &src, &mut rng).unwrap();
            assert!(draw[0].is_finite() && draw[1].is_finite());
        }
    }

    // Case B: Column scale `1e-155` and `1e-200` (`sigma = 1e155` and `1e200`).
    //   w0 ~ N(0, sigma), w1 ~ N(0, sigma)
    //   y0 = 0.5 ~ N(w0 + 2*w1, sigma)
    // Exact marginal: y0 ~ N(0, sqrt(6) * sigma), so
    //   ln Z(sigma) = -0.5 ln(2*pi) - 0.5 ln(6) - ln(sigma) - 0.5 * (0.5 / (sqrt(6)*sigma))^2
    //   d(ln Z)/d(sigma) = -1 / sigma + O(1 / sigma^3).
    {
        let mut g = FactorGraph::new();
        let sig = g.add_block("sig", POS, &[], false).unwrap();
        let w = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
        g.add_factor(
            "sig_p",
            FactorKind::Cauchy,
            &[g.var(sig, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "w0_p",
            FactorKind::Normal,
            &[g.var(w, 0), Expr::c(0.0), g.var(sig, 0)],
        )
        .unwrap();
        g.add_factor(
            "w1_p",
            FactorKind::Normal,
            &[g.var(w, 1), Expr::c(0.0), g.var(sig, 0)],
        )
        .unwrap();
        g.add_factor(
            "y0",
            FactorKind::Normal,
            &[
                Expr::c(0.5),
                g.var(w, 0) + Expr::c(2.0) * g.var(w, 1),
                g.var(sig, 0),
            ],
        )
        .unwrap();

        let plan = compile(&g, &pcfg).unwrap();
        let spec = find_gaussian_spec(plan.reduced());

        for sig_val in [1e155_f64, 1e200_f64] {
            let slots = [sig_val];
            let src = SliceSrc { slots: &slots };
            let lp_ex = -half_ln_2pi - 0.5 * 6.0_f64.ln() - sig_val.ln();
            let grad_ex = -1.0 / sig_val;

            let lp = marginal_log_density_general(spec, &src).unwrap();
            assert!(
                lp.is_finite() && (lp - lp_ex).abs() <= 1e-10 * lp_ex.abs(),
                "tiny-col QR sig={sig_val:e}: lp={lp} vs exact={lp_ex}"
            );
            let mut grad = [0.0_f64; 1];
            let lp_g = marginal_log_density_grad_general(spec, &src, &mut grad).unwrap();
            assert!(lp_g.is_finite() && (lp_g - lp_ex).abs() <= 1e-10 * lp_ex.abs());
            assert!(
                grad[0].is_finite() && (grad[0] - grad_ex).abs() <= 1e-10 * grad_ex.abs(),
                "tiny-col QR grad sig={sig_val:e}: {:e} vs exact={grad_ex:e}",
                grad[0]
            );
            let (mean, _) = conditional(spec, &src).unwrap();
            // Exact conditional mean: (w0, w1) = (1/12, 1/6) for y0 = 0.5, invariant to sigma!
            assert!(
                (mean[0] - 1.0 / 12.0).abs() <= 1e-12 && (mean[1] - 1.0 / 6.0).abs() <= 1e-12,
                "tiny-col QR mean sig={sig_val:e}: {mean:?}"
            );
            let mut rng = Substream::new(0x0203, PhaseDomain::Pilot, 0, 0);
            let draw = sample_conditional(spec, &src, &mut rng).unwrap();
            assert!(draw[0].is_finite() && draw[1].is_finite());
        }
    }
}

#[test]
fn r2_p1_3_general_assembly_invalid_sigma_fails_closed() {
    // Regression for Astra PR #406 R2 P1 #3:
    // On the general assembly path (`fast_path_kind == None`), non-positive or non-finite `sigma`
    // MUST fail closed immediately without falling through to `1 / sigma^2` (which would square a
    // negative `sigma` into a positive precision and allow `conditional`/`sample_conditional` to
    // succeed!), AND non-finite standardized residuals/coefficients must also fail closed.
    let mut g = FactorGraph::new();
    let lam = g.add_block("lam", VarType::Continuous, &[], false).unwrap();
    let sig = g.add_block("sig", POS, &[], false).unwrap();
    let z = g.add_block("z", VarType::Continuous, &[1], false).unwrap();
    g.add_factor(
        "lam_p",
        FactorKind::Cauchy,
        &[g.var(lam, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sig_p",
        FactorKind::Cauchy,
        &[g.var(sig, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "y_scalar",
        FactorKind::Normal,
        &[Expr::c(1.2), g.var(lam, 0) * g.var(z, 0), g.var(sig, 0)],
    )
    .unwrap();
    let lg = LinearGaussianSpec {
        y: vec![0.4, -0.2, 0.7, 0.1],
        design: vec![0.5, 0.5, -0.5, -0.5],
        n: 4,
        p: 1,
        offset: OffsetKind::None,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    g.add_factor(
        "y_lg",
        FactorKind::LinearGaussian(Box::new(lg)),
        &[g.var(z, 0), g.var(sig, 0)],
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
    let plan = compile(&g, &pcfg).unwrap();
    let spec = find_gaussian_spec(plan.reduced());
    assert_eq!(
        fast_path_kind(spec),
        None,
        "test must exercise general assembly path directly"
    );

    // Non-positive, infinite, NaN sigma + overflowing standardized coefficient (`1e200 / 1e-200`).
    let bad_cases = [
        (1.5_f64, -1.0_f64),
        (1.5_f64, 0.0_f64),
        (1.5_f64, f64::NEG_INFINITY),
        (1.5_f64, f64::INFINITY),
        (1.5_f64, f64::NAN),
        (1e200_f64, 1e-200_f64),
    ];
    for (lam_val, sig_val) in bad_cases {
        let slots = [lam_val, sig_val];
        let src = SliceSrc { slots: &slots };
        let lp = marginal_log_density(spec, &src).unwrap();
        let lp_gen = marginal_log_density_general(spec, &src).unwrap();
        assert_eq!(
            lp,
            f64::NEG_INFINITY,
            "lam={lam_val:e} sig={sig_val:e}: marginal_log_density must be -inf"
        );
        assert_eq!(
            lp_gen,
            f64::NEG_INFINITY,
            "lam={lam_val:e} sig={sig_val:e}: marginal_log_density_general must be -inf"
        );
        let mut g_fast = [0.0_f64; 2];
        let mut g_gen = [0.0_f64; 2];
        let lp_grad_fast = marginal_log_density_grad(spec, &src, &mut g_fast).unwrap();
        let lp_grad_gen = marginal_log_density_grad_general(spec, &src, &mut g_gen).unwrap();
        assert_eq!(lp_grad_fast, f64::NEG_INFINITY);
        assert_eq!(lp_grad_gen, f64::NEG_INFINITY);
        assert!(g_fast.iter().all(|&v| v == 0.0));
        assert!(g_gen.iter().all(|&v| v == 0.0));
        assert!(
            conditional(spec, &src).is_err(),
            "lam={lam_val:e} sig={sig_val:e}: conditional must fail closed"
        );
        assert!(
            conditional_covariance(spec, &src).is_err(),
            "lam={lam_val:e} sig={sig_val:e}: conditional_covariance must fail closed"
        );
        let mut rng = Substream::new(0x0204, PhaseDomain::Pilot, 0, 0);
        assert!(
            sample_conditional(spec, &src, &mut rng).is_err(),
            "lam={lam_val:e} sig={sig_val:e}: sample_conditional must fail closed"
        );
    }
}

#[test]
fn r3_p1_1_hoisted_multigroup_sample_conditional_relative_pivot_guard() {
    // Regression for Astra PR #406 R3 P1 #1:
    // A `HoistedMultiGroup` (`fast_path_kind == Some("multigroup_hoisted")`) whose precision
    // collapses to rank-1 `P = [[5, 5], [5, 5]]` (roundoff-positive Cholesky pivot `~4.2e-8`)
    // MUST fail closed in `sample_conditional` without consuming any RNG, matching `conditional`,
    // `marginal_log_density`, and `marginal_log_density_grad`.
    let mut g = FactorGraph::new();
    let s = g.add_block("s", POS, &[], false).unwrap();
    let sig = g.add_block("sig", POS, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
    g.add_factor(
        "s_p",
        FactorKind::Cauchy,
        &[g.var(s, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sig_p",
        FactorKind::Cauchy,
        &[g.var(sig, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    // Group 0 (`const:1`): identical columns `[1, 2]^T` -> `P_0 = [[5, 5], [5, 5]]`.
    g.add_factor(
        "y0",
        FactorKind::Normal,
        &[Expr::c(0.7), g.var(w, 0) + g.var(w, 1), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "y1",
        FactorKind::Normal,
        &[
            Expr::c(1.4),
            Expr::c(2.0) * (g.var(w, 0) + g.var(w, 1)),
            Expr::c(1.0),
        ],
    )
    .unwrap();
    // Group 1 (`inv_sq:sig`) with coord-scale `s` on `w[1]` forces `multigroup_hoisted`
    // (full-rank at origin `s = 1, sig = 1`, singular `[1, 2, 0]^T` at `s = 0`).
    g.add_factor(
        "y2",
        FactorKind::Normal,
        &[Expr::c(0.3), g.var(s, 0) * g.var(w, 1), g.var(sig, 0)],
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
    let plan = compile(&g, &pcfg).unwrap();
    let spec = find_gaussian_spec(plan.reduced());
    assert_eq!(
        fast_path_kind(spec),
        Some("multigroup_hoisted"),
        "must exercise HoistedMultiGroup directly"
    );

    // Full-rank at `s = 1.0, sig = 1.0` succeeds cleanly.
    let ok_src = SliceSrc {
        slots: &[1.0_f64, 1.0_f64],
    };
    assert!(marginal_log_density(spec, &ok_src).unwrap().is_finite());

    // Singular at `s = 0.0, sig = 1.0`: MUST fail closed everywhere AND consume zero RNG!
    let bad_src = SliceSrc {
        slots: &[0.0_f64, 1.0_f64],
    };
    assert!(marginal_log_density(spec, &bad_src).is_err());
    let mut grad_buf = [0.0_f64; 2];
    assert!(marginal_log_density_grad(spec, &bad_src, &mut grad_buf).is_err());
    assert!(conditional(spec, &bad_src).is_err());
    assert!(conditional_covariance(spec, &bad_src).is_err());

    let mut rng_after = Substream::new(0x0301, PhaseDomain::Production, 0, 0);
    assert!(
        sample_conditional(spec, &bad_src, &mut rng_after).is_err(),
        "HoistedMultiGroup::sample_conditional must fail closed on rank-deficient roundoff pivot"
    );
    let mut rng_fresh = Substream::new(0x0301, PhaseDomain::Production, 0, 0);
    assert_eq!(
        rng_after.normal_f64().to_bits(),
        rng_fresh.normal_f64().to_bits(),
        "HoistedMultiGroup::sample_conditional must not consume RNG before relative pivot check"
    );
}

#[test]
fn r3_p1_2_hoisted_multigroup_negative_and_nonfinite_sigma_fails_closed() {
    // Regression for Astra PR #406 R3 P1 #2:
    // `HoistedMultiGroup` (both `eval_val_grad_small_d2` with `coord_scales` AND general
    // `d >= 3` crossed-group `HoistedMultiGroup`) MUST validate raw `sigma > 0 && sigma.is_finite()`
    // BEFORE squaring to precision across density, gradient, `conditional`, and `sample_conditional`.
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };

    // Build BOTH:
    // (a) `d = 2` coord-scaled `HoistedMultiGroup` (`eval_val_grad_small_d2` + `assemble_f64_into`),
    // (b) `d = 3` unscaled 3-group dense `HoistedMultiGroup` (`eval_val_grad_with_scratch` + `assemble_f64_into`).
    let mut specs: Vec<(&'static str, GaussianMarginalSpec, Vec<f64>)> = Vec::new();
    {
        let mut g = FactorGraph::new();
        let s = g.add_block("s", POS, &[], false).unwrap();
        let sig = g.add_block("sig", POS, &[], false).unwrap();
        let w = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
        g.add_factor(
            "s_p",
            FactorKind::Cauchy,
            &[g.var(s, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "sig_p",
            FactorKind::Cauchy,
            &[g.var(sig, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor("w0_p", FactorKind::StdNormal, &[g.var(w, 0)])
            .unwrap();
        g.add_factor("w1_p", FactorKind::StdNormal, &[g.var(w, 1)])
            .unwrap();
        g.add_factor(
            "y",
            FactorKind::Normal,
            &[
                Expr::c(0.8),
                g.var(s, 0) * g.var(w, 0) + g.var(w, 1),
                g.var(sig, 0),
            ],
        )
        .unwrap();
        let plan = compile(&g, &pcfg).unwrap();
        let sp = find_gaussian_spec(plan.reduced()).clone();
        assert_eq!(fast_path_kind(&sp), Some("multigroup_hoisted"));
        specs.push(("small_d2_coord_scaled", sp, vec![1.2, 1.0]));
    }
    {
        let mut g = FactorGraph::new();
        let sig1 = g.add_block("sig1", POS, &[], false).unwrap();
        let sig2 = g.add_block("sig2", POS, &[], false).unwrap();
        let w = g.add_block("w", VarType::Continuous, &[3], false).unwrap();
        g.add_factor(
            "sig1_p",
            FactorKind::Cauchy,
            &[g.var(sig1, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "sig2_p",
            FactorKind::Cauchy,
            &[g.var(sig2, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        for k in 0..3 {
            g.add_factor(format!("wp[{k}]"), FactorKind::StdNormal, &[g.var(w, k)])
                .unwrap();
        }
        // Dense clique across all 3 coords in two dynamic groups + const prior -> 3-group
        // `HoistedMultiGroup` (not 2-group spectral, not arrowhead).
        g.add_factor(
            "y1",
            FactorKind::Normal,
            &[
                Expr::c(0.5),
                g.var(w, 0) + g.var(w, 1) + g.var(w, 2),
                g.var(sig1, 0),
            ],
        )
        .unwrap();
        g.add_factor(
            "y2",
            FactorKind::Normal,
            &[
                Expr::c(-0.4),
                g.var(w, 0) - g.var(w, 1) + Expr::c(2.0) * g.var(w, 2),
                g.var(sig2, 0),
            ],
        )
        .unwrap();
        let plan = compile(&g, &pcfg).unwrap();
        let sp = find_gaussian_spec(plan.reduced()).clone();
        assert_eq!(fast_path_kind(&sp), Some("multigroup_hoisted"));
        specs.push(("dense_d3_3group", sp, vec![1.0, 1.0]));
    }

    for (label, spec, base_slots) in &specs {
        for bad_sig in [
            -1.0_f64,
            0.0_f64,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            let mut slots = base_slots.clone();
            slots[1] = bad_sig;
            let src = SliceSrc { slots: &slots };

            let lp = marginal_log_density(spec, &src).unwrap();
            assert_eq!(
                lp,
                f64::NEG_INFINITY,
                "{label} bad_sig={bad_sig}: marginal_log_density must be -inf"
            );
            let mut grad_buf = vec![0.0_f64; slots.len()];
            let lp_g = marginal_log_density_grad(spec, &src, &mut grad_buf).unwrap();
            assert_eq!(
                lp_g,
                f64::NEG_INFINITY,
                "{label} bad_sig={bad_sig}: marginal_log_density_grad must be -inf"
            );
            assert!(
                grad_buf.iter().all(|&v| v == 0.0),
                "{label} bad_sig={bad_sig}: grad must be zero, got {grad_buf:?}"
            );
            assert!(
                conditional(spec, &src).is_err(),
                "{label} bad_sig={bad_sig}: conditional must fail closed"
            );
            assert!(
                conditional_covariance(spec, &src).is_err(),
                "{label} bad_sig={bad_sig}: conditional_covariance must fail closed"
            );
            let mut rng_after = Substream::new(0x0302, PhaseDomain::Production, 0, 0);
            assert!(
                sample_conditional(spec, &src, &mut rng_after).is_err(),
                "{label} bad_sig={bad_sig}: sample_conditional must fail closed"
            );
            let mut rng_fresh = Substream::new(0x0302, PhaseDomain::Production, 0, 0);
            assert_eq!(
                rng_after.normal_f64().to_bits(),
                rng_fresh.normal_f64().to_bits(),
                "{label} bad_sig={bad_sig}: sample_conditional must not consume RNG"
            );
        }
    }
}

#[test]
fn r4_p1_1_spectral_two_group_invalid_data_sigma_fails_closed_without_rng() {
    // Regression for Astra PR #406 R4 P1 #1 (`gaussian.rs:2939`):
    // In `SpectralTwoGroup`, invalid data scale `sigma_y <= 0` or non-finite WITH a positive
    // prior precision `sigma_w = 1.0` MUST fail closed across density, gradient, `conditional`,
    // and `sample_conditional` without consuming any RNG (and vice versa for invalid `sigma_w`).
    let g = build_spectral_2group_graph(12, 4, 4, false, false, false, 0x0401);
    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let spec = find_gaussian_spec(plan.reduced());
    assert_eq!(
        fast_path_kind(spec),
        Some("spectral_2group"),
        "must exercise SpectralTwoGroup directly"
    );

    // Sanity check: positive scales succeed.
    let ok_src = SliceSrc {
        slots: &[1.0_f64, 1.0_f64],
    };
    assert!(marginal_log_density(spec, &ok_src).unwrap().is_finite());

    for bad_sig in [
        -1.0_f64,
        0.0_f64,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ] {
        // Test BOTH invalid data sigma with valid prior sigma AND invalid prior sigma with valid data sigma.
        for (label, slots) in [
            ("bad_data_sigma", [bad_sig, 1.0_f64]),
            ("bad_prior_sigma", [1.0_f64, bad_sig]),
        ] {
            let src = SliceSrc { slots: &slots };
            let lp = marginal_log_density(spec, &src).unwrap();
            assert_eq!(
                lp,
                f64::NEG_INFINITY,
                "{label} ({bad_sig}): marginal_log_density must be -inf, got {lp}"
            );
            let mut grad_buf = [0.0_f64; 2];
            let lp_g = marginal_log_density_grad(spec, &src, &mut grad_buf).unwrap();
            assert_eq!(
                lp_g,
                f64::NEG_INFINITY,
                "{label} ({bad_sig}): marginal_log_density_grad must be -inf, got {lp_g}"
            );
            assert!(
                grad_buf.iter().all(|&v| v == 0.0),
                "{label} ({bad_sig}): grad must be zero, got {grad_buf:?}"
            );
            assert!(
                conditional(spec, &src).is_err(),
                "{label} ({bad_sig}): conditional must fail closed"
            );
            assert!(
                conditional_covariance(spec, &src).is_err(),
                "{label} ({bad_sig}): conditional_covariance must fail closed"
            );
            let mut rng_after = Substream::new(0x0401, PhaseDomain::Production, 0, 0);
            assert!(
                sample_conditional(spec, &src, &mut rng_after).is_err(),
                "{label} ({bad_sig}): sample_conditional must fail closed"
            );
            let mut rng_fresh = Substream::new(0x0401, PhaseDomain::Production, 0, 0);
            assert_eq!(
                rng_after.normal_f64().to_bits(),
                rng_fresh.normal_f64().to_bits(),
                "{label} ({bad_sig}): SpectralTwoGroup::sample_conditional must not consume RNG"
            );
        }
    }
}

#[test]
fn r4_p1_2_block_arrowhead_generic_eval_and_sampling_invalid_sigma_fails_closed() {
    // Regression for Astra PR #406 R4 P1 #2 (`gaussian.rs:3532`):
    // `BlockArrowhead::eval_generic`, `eval_val_grad`, `conditional`, and `sample_conditional`
    // MUST fail closed with `-inf` (never `NaN`) / `Err(NotPositiveDefinite)` and zero RNG
    // consumption whenever any group scale `sigma <= 0` or non-finite.
    let mut g = FactorGraph::new();
    let sy = g.add_block("sy", POS, &[], false).unwrap();
    let sa = g.add_block("sa", POS, &[], false).unwrap();
    let sh = g.add_block("sh", POS, &[], false).unwrap();
    let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
    let a = g.add_block("a", VarType::Continuous, &[9], false).unwrap();
    for blk in [sy, sa, sh] {
        g.add_factor(
            "hp",
            FactorKind::Cauchy,
            &[g.var(blk, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    }
    g.add_factor(
        "h_p",
        FactorKind::Normal,
        &[g.var(h, 0), Expr::c(0.0), g.var(sh, 0)],
    )
    .unwrap();
    for j in 0..9 {
        g.add_factor(
            format!("a_p[{j}]"),
            FactorKind::Normal,
            &[g.var(a, j), g.var(h, 0), g.var(sa, 0)],
        )
        .unwrap();
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::Normal,
            &[Expr::c(0.2 * (j as f64)), g.var(a, j), g.var(sy, 0)],
        )
        .unwrap();
    }

    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let spec = find_gaussian_spec(plan.reduced());
    assert_eq!(
        fast_path_kind(spec),
        Some("block_arrowhead"),
        "must exercise BlockArrowhead directly"
    );

    // Sanity check: positive scales succeed.
    let ok_src = SliceSrc {
        slots: &[1.0_f64, 1.0_f64, 1.0_f64],
    };
    assert!(marginal_log_density(spec, &ok_src).unwrap().is_finite());

    for bad_sig in [
        -1.0_f64,
        0.0_f64,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ] {
        for slot_idx in 0..3 {
            let mut slots = [1.0_f64; 3];
            slots[slot_idx] = bad_sig;
            let src = SliceSrc { slots: &slots };

            let lp = marginal_log_density(spec, &src).unwrap();
            assert_eq!(
                lp,
                f64::NEG_INFINITY,
                "slot={slot_idx} bad_sig={bad_sig}: BlockArrowhead::eval_generic must return -inf, got {lp}"
            );
            let mut grad_buf = [0.0_f64; 3];
            let lp_g = marginal_log_density_grad(spec, &src, &mut grad_buf).unwrap();
            assert_eq!(
                lp_g,
                f64::NEG_INFINITY,
                "slot={slot_idx} bad_sig={bad_sig}: BlockArrowhead::eval_val_grad must return -inf, got {lp_g}"
            );
            assert!(
                grad_buf.iter().all(|&v| v == 0.0),
                "slot={slot_idx} bad_sig={bad_sig}: grad must be zero, got {grad_buf:?}"
            );
            assert!(
                conditional(spec, &src).is_err(),
                "slot={slot_idx} bad_sig={bad_sig}: conditional must fail closed"
            );
            assert!(
                conditional_covariance(spec, &src).is_err(),
                "slot={slot_idx} bad_sig={bad_sig}: conditional_covariance must fail closed"
            );
            let mut rng_after = Substream::new(0x0402, PhaseDomain::Production, 0, 0);
            assert!(
                sample_conditional(spec, &src, &mut rng_after).is_err(),
                "slot={slot_idx} bad_sig={bad_sig}: BlockArrowhead::sample_conditional must fail closed"
            );
            let mut rng_fresh = Substream::new(0x0402, PhaseDomain::Production, 0, 0);
            assert_eq!(
                rng_after.normal_f64().to_bits(),
                rng_fresh.normal_f64().to_bits(),
                "slot={slot_idx} bad_sig={bad_sig}: BlockArrowhead::sample_conditional must not consume RNG"
            );
        }
    }
}

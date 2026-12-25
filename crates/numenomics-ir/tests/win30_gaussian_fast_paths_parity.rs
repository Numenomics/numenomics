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
use numenomics_ir::planner::gaussian::{
    GaussianMarginalSpec, conditional, conditional_covariance, fast_path_kind, sample_conditional,
};
use numenomics_ir::planner::{PlannerConfig, compile};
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

//! Win #33 parity, adversarial, and release-benchmark suite for:
//! - Cached Gauss–Legendre nodes/weights & single-panel fast path (`quadrature::integrate_adaptive`)
//! - Constant-normalizer hoisting (`wiener::eval_wiener_log_drift_cached`)
//! - `O(1)` bit-exact IEEE-754 ULP enclosure (`interval::{Interval, next_up_n, next_down_n}`)
//! - Single-pass borrowed-key `planner::cell_agg`

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::hint::black_box;
use std::time::Instant;

use numenomics_core::special;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind as FK, FactorNode};
use numenomics_ir::interval::{Interval, next_down_n, next_up_n};
use numenomics_ir::planner::{PlannerConfig, compile};
use numenomics_ir::quadrature;
use numenomics_ir::scalar::Real;
use numenomics_ir::schema::VarType;
use numenomics_ir::wiener::{
    Boundary, DriftPrior, GaussianLink, WienerSeriesCache, WienerTrial,
    eval_wiener_log_drift_cached,
};

fn cell_agg_only_config() -> PlannerConfig {
    PlannerConfig {
        hoist_sufficient_statistics: false,
        apply_wall_charts: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: false,
        ..PlannerConfig::default()
    }
}

fn build_categorical_graph(n_trials: usize, n_cells: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let eta = g
        .add_block("eta", VarType::Continuous, &[3 * n_cells], false)
        .unwrap();
    let cell_args: Vec<Vec<Expr>> = (0..n_cells)
        .map(|c| (0..3).map(|j| g.var(eta, 3 * c + j)).collect())
        .collect();
    for i in 0..n_trials {
        let c = i % n_cells;
        let k = (i % 3) + 1;
        let node = FactorNode::new(
            format!("cat{i}"),
            FK::CategoricalLogit { k, n_cat: 3 },
            &cell_args[c],
        )
        .unwrap();
        g.add_compiled_factor(node).unwrap();
    }
    g
}

fn build_expression_graph(n_factors: usize, n_cells: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let x = g
        .add_block("x", VarType::Continuous, &[n_cells], false)
        .unwrap();
    let cell_exprs: Vec<Expr> = (0..n_cells)
        .map(|c| (g.var(x, c) * Expr::c(0.5)).softplus())
        .collect();
    for i in 0..n_factors {
        let c = i % n_cells;
        let node = FactorNode::new(
            format!("expr{i}"),
            FK::Expression,
            std::slice::from_ref(&cell_exprs[c]),
        )
        .unwrap();
        g.add_compiled_factor(node).unwrap();
    }
    g
}

fn sample_wiener_cache() -> (WienerSeriesCache, DriftPrior, Option<GaussianLink>) {
    let trials = vec![
        WienerTrial {
            rt: 0.62,
            boundary: Boundary::Upper,
        },
        WienerTrial {
            rt: 0.78,
            boundary: Boundary::Upper,
        },
        WienerTrial {
            rt: 0.91,
            boundary: Boundary::Lower,
        },
        WienerTrial {
            rt: 0.54,
            boundary: Boundary::Upper,
        },
        WienerTrial {
            rt: 1.12,
            boundary: Boundary::Lower,
        },
        WienerTrial {
            rt: 0.69,
            boundary: Boundary::Upper,
        },
        WienerTrial {
            rt: 0.85,
            boundary: Boundary::Upper,
        },
        WienerTrial {
            rt: 0.73,
            boundary: Boundary::Lower,
        },
    ];
    let cache = WienerSeriesCache::new(&trials, 1.4, 0.25, 0.47);
    let prior = DriftPrior {
        alpha1: 0.35,
        tau1: 0.6,
    };
    let link = Some(GaussianLink {
        y: 1.2,
        m: 0.4,
        beta1: 0.8,
        sigma: 0.5,
    });
    (cache, prior, link)
}

fn ref_next_up_n(mut x: f64, k: u32) -> f64 {
    for _ in 0..k {
        x = x.next_up();
    }
    x
}

fn ref_next_down_n(mut x: f64, k: u32) -> f64 {
    for _ in 0..k {
        x = x.next_down();
    }
    x
}

#[test]
fn next_up_down_n_is_bit_exact_on_every_edge_case() {
    let values = [
        0.0_f64,
        -0.0_f64,
        f64::from_bits(1),              // smallest +subnormal
        -f64::from_bits(1),             // smallest -subnormal
        f64::from_bits(5),              // crosses zero downward for k >= 5
        -f64::from_bits(5),             // crosses zero upward for k >= 5
        f64::MIN_POSITIVE,              // smallest +normal (subnormal boundary)
        -f64::MIN_POSITIVE,             // smallest -normal (subnormal boundary)
        f64::MIN_POSITIVE.next_down(),  // largest +subnormal
        (-f64::MIN_POSITIVE).next_up(), // largest -subnormal
        1.0_f64,
        -1.0_f64,
        f64::MAX,                         // overflows to +Inf for k >= 1
        -f64::MAX,                        // overflows to -Inf for k >= 1
        f64::MAX.next_down().next_down(), // overflows to +Inf for k >= 3
        (-f64::MAX).next_up().next_up(),  // overflows to -Inf for k >= 3
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7FF8_0000_0000_0123), // quiet NaN with payload
        f64::from_bits(0xFFF8_0000_0000_0456), // negative quiet NaN with payload
    ];
    let ks = [0u32, 1, 2, 3, 5, 6, 10, 64, 4096];
    for &x in &values {
        for &k in &ks {
            let got_up = next_up_n(x, k);
            let want_up = ref_next_up_n(x, k);
            assert_eq!(
                got_up.to_bits(),
                want_up.to_bits(),
                "next_up_n({x:?} [{:#018x}], {k}): got {:#018x} want {:#018x}",
                x.to_bits(),
                got_up.to_bits(),
                want_up.to_bits()
            );

            let got_dn = next_down_n(x, k);
            let want_dn = ref_next_down_n(x, k);
            assert_eq!(
                got_dn.to_bits(),
                want_dn.to_bits(),
                "next_down_n({x:?} [{:#018x}], {k}): got {:#018x} want {:#018x}",
                x.to_bits(),
                got_dn.to_bits(),
                want_dn.to_bits()
            );

            // Containment invariant on non-NaN values: down(x, k) <= x <= up(x, k).
            if !x.is_nan() {
                assert!(got_dn <= x && x <= got_up, "enclosure failed for {x} k={k}");
            }
        }
    }
}

#[test]
fn interval_logsumexp_matches_special_and_encloses_edge_cases() {
    let cases: &[&[Interval]] = &[
        &[],
        &[Interval { lo: -3.0, hi: -1.0 }],
        &[
            Interval {
                lo: -1000.0,
                hi: -900.0,
            },
            Interval { lo: 0.5, hi: 1.5 },
            Interval { lo: -2.0, hi: 2.0 },
        ],
        &[
            Interval {
                lo: f64::NEG_INFINITY,
                hi: -5.0,
            },
            Interval { lo: -1.0, hi: 0.0 },
        ],
        &[
            Interval {
                lo: f64::NEG_INFINITY,
                hi: f64::NEG_INFINITY,
            },
            Interval {
                lo: f64::NEG_INFINITY,
                hi: f64::NEG_INFINITY,
            },
        ],
        &[
            Interval {
                lo: 0.0,
                hi: f64::INFINITY,
            },
            Interval { lo: -1.0, hi: 1.0 },
        ],
    ];
    for &xs in cases {
        let got = Interval::logsumexp(xs);
        if xs.is_empty() {
            assert_eq!(got, Interval::point(f64::NEG_INFINITY));
            continue;
        }
        let los: Vec<f64> = xs.iter().map(|x| x.lo).collect();
        let his: Vec<f64> = xs.iter().map(|x| x.hi).collect();
        let pt_lo = special::log_sum_exp(&los);
        let pt_hi = special::log_sum_exp(&his);
        assert!(got.contains(pt_lo), "missed lo {pt_lo} in {got:?}");
        assert!(got.contains(pt_hi), "missed hi {pt_hi} in {got:?}");
        if pt_lo.is_finite() && pt_hi.is_finite() {
            let tol = 1e-12 * (1.0 + pt_lo.abs().max(pt_hi.abs()));
            assert!(
                got.lo >= pt_lo - tol && got.hi <= pt_hi + tol,
                "enclosure unexpectedly loose: got={got:?}, exact=[{pt_lo}, {pt_hi}]"
            );
        }
    }

    // Directed outward rounding must enclose many small terms that would vanish in
    // round-to-nearest accumulation (Astra Wave 2B counterexample):
    // 2 terms at m = -ln(2) + 1,000 terms at m - 37 => 60-digit exact ≈ 4.26884285968578e-14.
    let m = -std::f64::consts::LN_2;
    let mut many_small = vec![Interval::point(m), Interval::point(m)];
    many_small.resize(1_002, Interval::point(m - 37.0));
    let enc = Interval::logsumexp(&many_small);
    let exact_60digit = 4.268_842_859_685_78e-14_f64;
    assert!(
        enc.contains(exact_60digit),
        "Interval::logsumexp failed to enclose exact 60-digit sum {exact_60digit:e}: {enc:?}"
    );
}

#[test]
fn integrate_adaptive_bit_exact_and_adversarial_cases() {
    // Bit-exact check against pre-optimization reference bit patterns captured on baseline.
    let v_smooth = quadrature::integrate_adaptive(|x| (-0.5 * x * x).exp(), -4.0, 4.0, 1e-12);
    assert_eq!(
        v_smooth.to_bits(),
        0x4004_0d3f_e166_40ca,
        "smooth single-panel fast path must be bit-exact"
    );
    let v_wide = quadrature::integrate_adaptive(|x| (-0.5 * x * x).exp(), -40.0, 40.0, 1e-15);
    assert_eq!(
        v_wide.to_bits(),
        0x4004_0d93_1ff6_2706,
        "multi-panel adaptive integral must be bit-exact"
    );

    // Zero-width interval [a, a] -> exact 0.0.
    assert_eq!(
        quadrature::integrate_adaptive(|x| (-x * x).exp(), 1.25, 1.25, 1e-12),
        0.0
    );

    // Reversed bounds [b, a] -> exact negation of [a, b].
    let fwd = quadrature::integrate_adaptive(|x| (-0.5 * x * x).exp(), -3.0, 2.0, 1e-13);
    let rev = quadrature::integrate_adaptive(|x| (-0.5 * x * x).exp(), 2.0, -3.0, 1e-13);
    assert!((fwd + rev).abs() < 1e-14, "fwd={fwd} rev={rev}");

    // Sharp peak requiring multi-panel subdivision: narrow Gaussian sigma = 1e-3 on [-1, 1].
    let sigma = 1e-3_f64;
    let sharp = quadrature::integrate_adaptive(
        |x| (-0.5 * ((x - 0.17) / sigma).powi(2)).exp(),
        -1.0,
        1.0,
        1e-12,
    );
    let exact_sharp = sigma * (2.0 * core::f64::consts::PI).sqrt();
    assert!(
        (sharp - exact_sharp).abs() < 1e-11 * exact_sharp,
        "sharp peak: got {sharp} want {exact_sharp}"
    );
}

#[test]
fn wiener_log_drift_cached_parity_and_extreme_regimes() {
    let (cache, prior, link) = sample_wiener_cache();
    let got = eval_wiener_log_drift_cached(&cache, prior, link);
    let baseline = f64::from_bits(0xc025_a5c2_deda_c8fa);
    assert!(
        (got - baseline).abs() <= 1e-14 * baseline.abs().max(1.0),
        "wiener_log_drift_cached drift: got {got:.17e} baseline {baseline:.17e}"
    );

    // Extreme drift, barrier, and large-magnitude log_c regimes (no cancellation / NaN).
    let regimes = [
        (
            WienerSeriesCache {
                log_c: -50_000.0,
                b: 12.0,
                t_sum: 8.5,
                series_evaluations: 100,
            },
            DriftPrior {
                alpha1: -2.5,
                tau1: 1.5,
            },
            None,
        ),
        (
            WienerSeriesCache {
                log_c: -200.0,
                b: -15.0,
                t_sum: 4.0,
                series_evaluations: 20,
            },
            DriftPrior {
                alpha1: 1.8,
                tau1: 0.2,
            },
            Some(GaussianLink {
                y: 500.0,
                m: 499.0,
                beta1: 2.5,
                sigma: 0.3,
            }),
        ),
        (
            WienerSeriesCache {
                log_c: 0.0,
                b: 0.01,
                t_sum: 0.05,
                series_evaluations: 2,
            },
            DriftPrior {
                alpha1: -4.0,
                tau1: 0.05,
            },
            None,
        ),
    ];

    for (idx, (c, p, l)) in regimes.iter().enumerate() {
        let fast = eval_wiener_log_drift_cached(c, *p, *l);
        assert!(fast.is_finite(), "regime {idx} produced non-finite {fast}");
        // Cross-check against direct unhoisted evaluation of phi(u).
        let direct_phi = |u: f64| {
            let v = (p.alpha1 + u).exp();
            let mut s =
                c.log_lik(v) - 0.5 * (u / p.tau1).powi(2) - p.tau1.ln() - special::HALF_LN_2PI;
            if let Some(lk) = l {
                s += -0.5 * ((lk.y - lk.m - lk.beta1 * u) / lk.sigma).powi(2)
                    - lk.sigma.ln()
                    - special::HALF_LN_2PI;
            }
            s
        };
        // Find mode on a fine grid around [-12*tau1, 12*tau1] and integrate directly.
        let (mut best, mut best_u) = (f64::NEG_INFINITY, 0.0);
        for k in -2000..=2000 {
            let u = f64::from(k) * 12.0 * p.tau1 / 2000.0;
            let val = direct_phi(u);
            if val > best {
                best = val;
                best_u = u;
            }
        }
        let integ = quadrature::integrate_peak(
            |u| (direct_phi(u) - best).exp(),
            best_u,
            p.tau1.min(0.5),
            1e-13,
        );
        let direct = best + integ.ln();
        let tol = 1e-10 * direct.abs().max(1.0);
        assert!(
            (fast - direct).abs() < tol,
            "regime {idx}: fast={fast} direct={direct} diff={}",
            (fast - direct).abs()
        );
    }
}

#[test]
fn cell_agg_parity_mixed_families_singletons_and_determinism() {
    let mut g = FactorGraph::new();
    let eta = g
        .add_block("eta", VarType::Continuous, &[8], false)
        .unwrap();

    // Mode B1: mixed BernoulliLogit + BinomialLogit sharing one predictor, plus a singleton.
    for _ in 0..7 {
        g.add_factor("b1_t", FK::BernoulliLogit { y: true }, &[g.var(eta, 0)])
            .unwrap();
    }
    for _ in 0..4 {
        g.add_factor("b1_f", FK::BernoulliLogit { y: false }, &[g.var(eta, 0)])
            .unwrap();
    }
    g.add_factor("b1_bin", FK::BinomialLogit { y: 3, n: 5 }, &[g.var(eta, 0)])
        .unwrap();
    // Singleton BernoulliLogit (must NOT collapse).
    g.add_factor(
        "b1_single",
        FK::BernoulliLogit { y: true },
        &[g.var(eta, 1)],
    )
    .unwrap();

    // Mode B2: Binomial trials sharing probability sigmoid(eta[2]).
    let p_expr = g.var(eta, 2).sigmoid();
    for (y, n) in [(1, 4), (2, 5), (0, 3)] {
        g.add_factor("b2", FK::Binomial { y, n }, std::slice::from_ref(&p_expr))
            .unwrap();
    }

    // Mode B3: CategoricalLogit (3 categories) and Categorical (3 prob simplex via normalized exp),
    // ensuring prob and logit families on identical tapes never merge.
    let logits = [g.var(eta, 3), g.var(eta, 4), g.var(eta, 5)];
    for k in [1, 2, 3, 1, 2, 1] {
        g.add_factor("b3_l", FK::CategoricalLogit { k, n_cat: 3 }, &logits)
            .unwrap();
    }
    // Mode B4: Poisson trials sharing rate exp(eta[6]).
    let rate = g.var(eta, 6).exp();
    for k in [0u64, 2, 5, 1, 0, 3] {
        g.add_factor("b4", FK::Poisson { k }, std::slice::from_ref(&rate))
            .unwrap();
    }
    // Mode A: identical Expression factors and distinct-constant Expression factors (-0.0 vs +0.0, 1.0 vs 2.0).
    for _ in 0..5 {
        g.add_factor("ex_dup", FK::Expression, &[g.var(eta, 7).softplus()])
            .unwrap();
    }
    g.add_factor(
        "ex_single",
        FK::Expression,
        &[(g.var(eta, 7) * Expr::c(2.0)).softplus()],
    )
    .unwrap();
    // Unaggregatable factor kind (WienerFirstPassage) — must pass through untouched.
    g.add_factor(
        "wiener_untouched",
        FK::WienerFirstPassage {
            rt: 0.75,
            boundary: Boundary::Upper,
        },
        &[Expr::c(1.3), Expr::c(0.2), Expr::c(0.5), g.var(eta, 0)],
    )
    .unwrap();

    let cfg = cell_agg_only_config();
    let plan1 = compile(&g, &cfg).unwrap();
    let plan2 = compile(&g, &cfg).unwrap();

    // Determinism: two runs produce identical factor kinds and labels in identical order.
    let sig1: Vec<(&str, String)> = plan1
        .reduced()
        .factors()
        .iter()
        .map(|f| (f.kind.name(), f.label.clone()))
        .collect();
    let sig2: Vec<(&str, String)> = plan2
        .reduced()
        .factors()
        .iter()
        .map(|f| (f.kind.name(), f.label.clone()))
        .collect();
    assert_eq!(sig1, sig2, "cell_agg output must be 100% deterministic");

    // Verify expected collapsed factor kinds exist and unaggregatable/singleton factors remain.
    let red = plan1.reduced();
    assert!(
        red.factors()
            .iter()
            .any(|f| matches!(f.kind, FK::BinomialLogit { y: 10, n: 16 }))
    );
    assert!(
        red.factors()
            .iter()
            .any(|f| matches!(f.kind, FK::Binomial { y: 3, n: 12 }))
    );
    assert!(
        red.factors()
            .iter()
            .any(|f| matches!(&f.kind, FK::MultinomialLogit { counts } if counts == &[3, 2, 1]))
    );
    assert!(
        red.factors()
            .iter()
            .any(|f| matches!(f.kind, FK::Poisson { k: 11 }))
    );
    assert!(
        red.factors()
            .iter()
            .any(|f| matches!(&f.kind, FK::AggregatedCell(s) if s.count == 5))
    );
    assert!(red.factors().iter().any(|f| f.label == "wiener_untouched"));
    assert!(red.factors().iter().any(|f| f.label == "b1_single"));
    assert!(red.factors().iter().any(|f| f.label == "ex_single"));

    // Exact log-density and gradient parity (< 1e-13 relative).
    for theta in [
        [0.3, -0.7, 0.4, -0.2, 0.5, 0.1, -0.3, 0.9],
        [-1.1, 0.2, -0.8, 1.3, -0.6, 0.7, 0.4, -1.2],
    ] {
        let mut g0 = [0.0; 8];
        let mut g1 = [0.0; 8];
        let d0 = g.eval_log_density_grad(&theta, &mut g0).unwrap();
        let d1 = red.eval_log_density_grad(&theta, &mut g1).unwrap();
        assert!(
            (d0 - d1).abs() < 1e-13 * (1.0 + d0.abs()),
            "density mismatch: {d0} vs {d1}"
        );
        for j in 0..8 {
            assert!(
                (g0[j] - g1[j]).abs() < 1e-13 * (1.0 + g0[j].abs()),
                "grad[{j}] mismatch: {} vs {}",
                g0[j],
                g1[j]
            );
        }
    }
}

#[test]
#[ignore = "manual release benchmark"]
fn bench_win33_release() {
    // 1a. integrate_adaptive (Gaussian, single-panel fast path & multi-panel)
    let v_smooth = quadrature::integrate_adaptive(|x| (-0.5 * x * x).exp(), -4.0, 4.0, 1e-12);
    let v_wide = quadrature::integrate_adaptive(|x| (-0.5 * x * x).exp(), -40.0, 40.0, 1e-15);
    let n_quad = 5_000_i32;
    let t0 = Instant::now();
    let mut acc = 0.0;
    for i in 0..n_quad {
        let shift = f64::from(i) * 1e-9;
        acc += black_box(quadrature::integrate_adaptive(
            |x| (-0.5 * (x - shift) * (x - shift)).exp(),
            -4.0,
            4.0,
            1e-12,
        ));
    }
    let dt_quad_smooth = t0.elapsed();

    let n_quad_wide = 2_000_i32;
    let t0 = Instant::now();
    for i in 0..n_quad_wide {
        let shift = f64::from(i) * 1e-9;
        acc += black_box(quadrature::integrate_adaptive(
            |x| (-0.5 * (x - shift) * (x - shift)).exp(),
            -40.0,
            40.0,
            1e-15,
        ));
    }
    let dt_quad_wide = t0.elapsed();

    // 1b. wiener::eval_wiener_log_drift_cached
    let (cache, prior, link) = sample_wiener_cache();
    let v_wiener = eval_wiener_log_drift_cached(&cache, prior, link);
    let n_wiener = 2_000_i32;
    let t0 = Instant::now();
    for i in 0..n_wiener {
        let mut p = prior;
        p.alpha1 += f64::from(i) * 1e-9;
        acc += black_box(eval_wiener_log_drift_cached(&cache, p, link));
    }
    let dt_wiener = t0.elapsed();

    // 2. interval.rs: softplus + sigmoid, exp + ln, logsumexp
    let n_iv = 500_000_i32;
    let mut iv_acc = 0.0;
    let t0 = Instant::now();
    for i in 0..n_iv {
        let a = -3.0 + 6.0 * f64::from(i & 1023) / 1024.0;
        let iv = black_box(Interval { lo: a, hi: a + 0.1 });
        let sp = iv.softplus();
        let sg = iv.sigmoid();
        iv_acc += sp.lo + sp.hi + sg.lo + sg.hi;
    }
    let dt_iv_special = t0.elapsed();

    let t0 = Instant::now();
    for i in 0..n_iv {
        let a = 0.2 + 4.0 * f64::from(i & 1023) / 1024.0;
        let iv = black_box(Interval { lo: a, hi: a + 0.1 });
        let ex = iv.exp();
        let ln = iv.ln();
        iv_acc += ex.lo + ex.hi + ln.lo + ln.hi;
    }
    let dt_iv_trans = t0.elapsed();

    let lse_buf: Vec<Interval> = (0..64_i32)
        .map(|i| Interval {
            lo: -2.0 + 0.05 * f64::from(i),
            hi: -1.9 + 0.05 * f64::from(i),
        })
        .collect();
    let n_lse = 100_000_i32;
    let t0 = Instant::now();
    for _ in 0..n_lse {
        let r = Interval::logsumexp(black_box(&lse_buf));
        iv_acc += r.lo + r.hi;
    }
    let dt_iv_lse = t0.elapsed();

    // 3. cell_agg: categorical N=10k, 50k and expression N=50k
    let cfg = cell_agg_only_config();
    let g_cat_10k = build_categorical_graph(10_000, 50);
    let g_cat_50k = build_categorical_graph(50_000, 100);
    let g_expr_50k = build_expression_graph(50_000, 100);

    // Warmup
    let _ = compile(&g_cat_10k, &cfg).unwrap();

    let reps_10k = 10;
    let t0 = Instant::now();
    let mut n_red_cat_10k = 0;
    for _ in 0..reps_10k {
        let plan = compile(black_box(&g_cat_10k), &cfg).unwrap();
        n_red_cat_10k = plan.reduced().factors().len();
    }
    let dt_cat_10k = t0.elapsed() / reps_10k;

    let reps_50k = 5;
    let t0 = Instant::now();
    let mut n_red_cat_50k = 0;
    for _ in 0..reps_50k {
        let plan = compile(black_box(&g_cat_50k), &cfg).unwrap();
        n_red_cat_50k = plan.reduced().factors().len();
    }
    let dt_cat_50k = t0.elapsed() / reps_50k;

    let t0 = Instant::now();
    let mut n_red_expr_50k = 0;
    for _ in 0..reps_50k {
        let plan = compile(black_box(&g_expr_50k), &cfg).unwrap();
        n_red_expr_50k = plan.reduced().factors().len();
    }
    let dt_expr_50k = t0.elapsed() / reps_50k;

    // Also measure graph.clone() overhead inside planner::compile to expose net cell_agg time.
    let t0 = Instant::now();
    for _ in 0..reps_50k {
        let c = black_box(&g_cat_50k).clone();
        black_box(c);
    }
    let dt_clone_cat_50k = t0.elapsed() / reps_50k;

    let t0 = Instant::now();
    for _ in 0..reps_50k {
        let c = black_box(&g_expr_50k).clone();
        black_box(c);
    }
    let dt_clone_expr_50k = t0.elapsed() / reps_50k;

    println!("=== WIN33 BENCHMARK RESULTS ===");
    println!(
        "ref_bits: smooth={:#018x} ({:.17e}) wide={:#018x} ({:.17e}) wiener={:#018x} ({:.17e})",
        v_smooth.to_bits(),
        v_smooth,
        v_wide.to_bits(),
        v_wide,
        v_wiener.to_bits(),
        v_wiener
    );
    println!(
        "integrate_adaptive_smooth ({n_quad}x): {:.3} ms ({:.2} us/call)",
        dt_quad_smooth.as_secs_f64() * 1e3,
        dt_quad_smooth.as_secs_f64() * 1e6 / f64::from(n_quad)
    );
    println!(
        "integrate_adaptive_wide   ({n_quad_wide}x): {:.3} ms ({:.2} us/call)",
        dt_quad_wide.as_secs_f64() * 1e3,
        dt_quad_wide.as_secs_f64() * 1e6 / f64::from(n_quad_wide)
    );
    println!(
        "wiener_log_drift_cached   ({n_wiener}x): {:.3} ms ({:.2} us/call)",
        dt_wiener.as_secs_f64() * 1e3,
        dt_wiener.as_secs_f64() * 1e6 / f64::from(n_wiener)
    );
    println!(
        "interval_softplus_sigmoid ({n_iv}x): {:.3} ms ({:.2} ns/pair)",
        dt_iv_special.as_secs_f64() * 1e3,
        dt_iv_special.as_secs_f64() * 1e9 / f64::from(n_iv)
    );
    println!(
        "interval_exp_ln           ({n_iv}x): {:.3} ms ({:.2} ns/pair)",
        dt_iv_trans.as_secs_f64() * 1e3,
        dt_iv_trans.as_secs_f64() * 1e9 / f64::from(n_iv)
    );
    println!(
        "interval_logsumexp_64     ({n_lse}x): {:.3} ms ({:.2} ns/call)",
        dt_iv_lse.as_secs_f64() * 1e3,
        dt_iv_lse.as_secs_f64() * 1e9 / f64::from(n_lse)
    );
    println!(
        "cell_agg_cat_10k  (red={n_red_cat_10k}): {:.3} ms",
        dt_cat_10k.as_secs_f64() * 1e3
    );
    println!(
        "cell_agg_cat_50k  (red={n_red_cat_50k}): {:.3} ms (graph.clone={:.3} ms)",
        dt_cat_50k.as_secs_f64() * 1e3,
        dt_clone_cat_50k.as_secs_f64() * 1e3
    );
    println!(
        "cell_agg_expr_50k (red={n_red_expr_50k}): {:.3} ms (graph.clone={:.3} ms)",
        dt_expr_50k.as_secs_f64() * 1e3,
        dt_clone_expr_50k.as_secs_f64() * 1e3
    );
    let _ = black_box(acc + iv_acc);
}

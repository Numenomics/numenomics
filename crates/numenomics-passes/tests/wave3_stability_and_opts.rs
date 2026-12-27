//! Regression suite for the stability fixes of issue #200 and the grouped hot paths.
//!
//! Expected values come from closed forms, from `numenomics-ref`, or from an 80-digit evaluation
//! of the marginal; gradients are also checked against central differences.

use numenomics_model::{FaultKind, Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_black_box, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

fn bind(src: &str, data: &BoundData) -> ReducedPosterior {
    let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    ReducedPosterior::bind(plan, data).expect("bind")
}

fn value_grad(post: &ReducedPosterior, q: &[f64]) -> (f64, Vec<f64>) {
    let mut grad = vec![0.0; q.len()];
    let outcome = post.evaluator().value_grad(q, &mut grad);
    let value = outcome
        .as_finite()
        .unwrap_or_else(|| panic!("not finite at {q:?}: {outcome:?}"));
    (value, grad)
}

#[track_caller]
fn assert_rel(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol * (1.0 + expected.abs()),
        "{label}: actual={actual:e}, expected={expected:e}"
    );
}

/// Relative error without an absolute floor, for entries that are tiny.
#[track_caller]
fn assert_ratio(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual / expected - 1.0).abs() <= tol,
        "{label}: actual={actual:e}, expected={expected:e}"
    );
}

/// Fourth-order central differences.
#[track_caller]
fn check_fd(post: &ReducedPosterior, q: &[f64], h: f64, tol: f64) {
    let (_, grad) = value_grad(post, q);
    for i in 0..q.len() {
        let at = |step: f64| {
            let mut q = q.to_vec();
            q[i] += step;
            value_grad(post, &q).0
        };
        let fd = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
        assert_rel(grad[i], fd, tol, &format!("grad[{i}] vs FD at {q:?}"));
    }
}

/// `inverse(forward(q)) = q`.
#[track_caller]
fn check_round_trip(post: &ReducedPosterior, q: &[f64], tol: f64) {
    let (theta, _) = post.forward_transform(q).expect("forward");
    let back = post.inverse_transform(&theta).expect("inverse");
    for (i, (&b, &u)) in back.iter().zip(q).enumerate() {
        assert_rel(b, u, tol, &format!("round trip [{i}] of {q:?}"));
    }
}

// ---------------------------------------------------------------------------
// CholCorr
// ---------------------------------------------------------------------------

const LKJ: &str = r"
model lkj[K]() {
    l: chol_corr[K] ~ lkj_corr_chol(2)
}
";

#[test]
fn chol_corr_dim2_tails_are_exact() {
    let post = bind(LKJ, &BoundData::new().with_dim("K", 2));
    let (origin, _) = value_grad(&post, &[0.0]);
    for u in [1e-10, 0.3, 5.0, 10.0, 20.0, 300.0] {
        for u in [u, -u] {
            let (theta, log_jac) = post.forward_transform(&[u]).expect("forward");
            let sech = 1.0 / u.cosh();
            assert_ratio(theta[3], sech, 1e-14, "diagonal");
            assert_rel(theta[2].hypot(theta[3]), 1.0, 1e-15, "row norm");
            assert_rel(log_jac, 2.0 * sech.ln(), 1e-14, "log-Jacobian");
            check_round_trip(&post, &[u], 1e-14);
            // `lkj(2)` contributes `2 ln diag`, the Jacobian `2 ln sech`.
            let (value, grad) = value_grad(&post, &[u]);
            assert_rel(value - origin, 4.0 * sech.ln(), 1e-13, "density");
            assert_rel(grad[0], -4.0 * u.tanh(), 1e-14, "gradient");
        }
    }
    let (theta, _) = post.forward_transform(&[20.0]).expect("forward");
    assert_ratio(theta[3], 4.122_307_244_877_115e-9, 1e-14, "sech(20)");
    // `1 - tanh(1e-10)^2` rounds to one.
    let (_, log_jac) = post.forward_transform(&[1e-10]).expect("forward");
    assert_ratio(log_jac, -1e-20, 1e-12, "log-Jacobian near zero");
}

#[test]
fn chol_corr_dim3_and_4_round_trip_and_match_fd() {
    let cases: [&[f64]; 6] = [
        &[0.4, -0.9, 1.3],
        &[20.0, -20.0, 10.0],
        &[-20.0, 20.0, 20.0],
        &[0.4, -0.9, 1.3, 0.2, -0.5, 0.8],
        &[10.0, -10.0, 20.0, 20.0, 0.5, -20.0],
        &[-20.0, 20.0, 20.0, -20.0, 20.0, -20.0],
    ];
    for q in cases {
        let dim = if q.len() == 3 { 3 } else { 4 };
        let post = bind(LKJ, &BoundData::new().with_dim("K", dim));
        let (theta, _) = post.forward_transform(q).expect("forward");
        for row in theta.chunks(dim) {
            let norm = row.iter().fold(0.0_f64, |n, &x| n.hypot(x));
            assert_rel(norm, 1.0, 1e-15, "row norm");
        }
        for row in 0..dim {
            assert!(theta[row * dim + row] > 0.0, "diagonal of row {row}");
        }
        check_round_trip(&post, q, 1e-13);
        check_fd(&post, q, 1e-3, 1e-9);
    }
}

#[test]
fn chol_corr_inverse_rejects_rows_off_the_sphere() {
    let post = bind(LKJ, &BoundData::new().with_dim("K", 2));
    for row in [[1.0, 0.5], [0.0, 0.0], [0.5, 0.5], [f64::NAN, 1.0]] {
        assert!(
            post.inverse_transform(&[1.0, 0.0, row[0], row[1]]).is_err(),
            "{row:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Simplex
// ---------------------------------------------------------------------------

const DIRICHLET: &str = r"
model dirichlet_only[K]() {
    p: simplex[K] ~ dirichlet(ones(K))
}
";

#[test]
fn simplex_dim2_tails_are_exact() {
    let post = bind(DIRICHLET, &BoundData::new().with_dim("K", 2));
    let (origin, _) = value_grad(&post, &[0.0]);
    let softplus = |u: f64| u.max(0.0) + (-u.abs()).exp().ln_1p();
    for u in [0.3, 5.0, 25.0, 40.0, 300.0] {
        for u in [u, -u] {
            let (theta, log_jac) = post.forward_transform(&[u]).expect("forward");
            assert_ratio(theta[0], (-softplus(-u)).exp(), 1e-14, "stick");
            assert_ratio(theta[1], (-softplus(u)).exp(), 1e-14, "remainder");
            assert_rel(theta.iter().sum(), 1.0, 1e-15, "sum");
            assert_rel(log_jac, -softplus(-u) - softplus(u), 1e-15, "log-Jacobian");
            check_round_trip(&post, &[u], 1e-15);
            let (value, grad) = value_grad(&post, &[u]);
            let expected = -softplus(u) - softplus(-u) + 2.0 * 2.0_f64.ln();
            assert_rel(value - origin, expected, 1e-13, "density");
            assert_rel(grad[0], -(0.5 * u).tanh(), 1e-13, "gradient");
        }
    }
    let (theta, _) = post.forward_transform(&[40.0]).expect("forward");
    assert_ratio(theta[1], 4.248_354_255_291_589e-18, 1e-14, "sigmoid(-40)");
}

#[test]
fn simplex_dim4_round_trips_and_matches_fd() {
    let post = bind(DIRICHLET, &BoundData::new().with_dim("K", 4));
    for q in [
        [0.4, -0.9, 1.3],
        [40.0, 40.0, 40.0],
        [-40.0, 40.0, -40.0],
        [40.0, -40.0, 0.7],
        [-40.0, -40.0, -40.0],
    ] {
        let (theta, _) = post.forward_transform(&q).expect("forward");
        assert!(theta.iter().all(|&p| p > 0.0), "{theta:?}");
        assert_rel(theta.iter().sum(), 1.0, 1e-15, "sum");
        check_round_trip(&post, &q, 1e-14);
        check_fd(&post, &q, 1e-3, 1e-9);
    }
}

// ---------------------------------------------------------------------------
// Interval
// ---------------------------------------------------------------------------

const BELOW_ZERO: &str = r"
model below_zero() {
    x: interval(-1e18, 0.0) ~ normal(0.0, 5.0)
}
";

const INTERVAL: &str = r"
model bounded() {
    x: interval(-1.0, 3.0) ~ normal(0.5, 0.7)
}
";

#[test]
fn interval_keeps_its_distance_to_both_bounds() {
    let post = bind(BELOW_ZERO, &BoundData::new());
    let (theta, _) = post.forward_transform(&[40.0]).expect("forward");
    assert_ratio(theta[0], -4.248_354_255_291_589, 1e-14, "distance to 0");
    check_round_trip(&post, &[40.0], 1e-14);
    // `d ln p / dx = -x / 25`, `dx / du = -x`, and the log-Jacobian adds `-tanh(u / 2) = -1`.
    let (_, grad) = value_grad(&post, &[40.0]);
    let x = theta[0];
    assert_rel(grad[0], x * x / 25.0 - 1.0, 1e-14, "gradient");

    let post = bind(INTERVAL, &BoundData::new());
    for u in [-25.0, -3.0, 0.0, 0.8, 3.0, 25.0_f64] {
        let (theta, log_jac) = post.forward_transform(&[u]).expect("forward");
        assert!(theta[0] > -1.0 && theta[0] < 3.0, "{u}: {}", theta[0]);
        let tail = 4.0 / (1.0 + u.abs().exp());
        let nearest = if u > 0.0 { 3.0 - tail } else { -1.0 + tail };
        assert_rel(theta[0], nearest, 1e-16, "nearer bound");
        let expected = 4.0_f64.ln() - u.abs() - 2.0 * (-u.abs()).exp().ln_1p();
        assert_rel(log_jac, expected, 1e-14, "log-Jacobian");
        check_fd(&post, &[u], 1e-3, 1e-9);
    }
    for u in [-3.0, 0.0, 0.8, 3.0] {
        check_round_trip(&post, &[u], 1e-14);
    }
    // The spacing of doubles next to a bound limits how much of `u` the value still holds.
    check_round_trip(&post, &[25.0], 1e-6);
    let largest = 3.0_f64.next_down();
    let u = post.inverse_transform(&[largest]).expect("inverse")[0];
    assert!(u.is_finite() && u > 36.0, "{u}");
}

// ---------------------------------------------------------------------------
// Ordered and ZeroSum
// ---------------------------------------------------------------------------

#[test]
fn ordered_and_zero_sum_match_fd() {
    let ordered = bind(
        "model o[K]() {\n    c: ordered[K] ~ normal(0.3, 1.2)\n}\n",
        &BoundData::new().with_dim("K", 4),
    );
    for q in [[0.4, -0.9, 0.3, 0.1], [-1.5, -20.0, 1.0, -8.0]] {
        check_fd(&ordered, &q, 1e-3, 1e-8);
    }
    check_round_trip(&ordered, &[0.4, -0.9, 0.3, 0.1], 1e-14);
    // Centered OrderedSoftplus does not overflow at u = 710 (unlike exp(710)), while genuine
    // floating-point overflow (sum exceeding f64::MAX) is still reported.
    check_round_trip(&ordered, &[0.0, 710.0, 0.0, 0.0], 1e-12);
    assert!(
        ordered
            .forward_transform(&[0.0, f64::MAX, f64::MAX, 0.0])
            .is_err(),
        "an overflowing step is reported"
    );
    assert!(ordered.inverse_transform(&[0.0, 1.0, 1.0, 2.0]).is_err());

    let zero_sum = bind(
        "model z[K]() {\n    v: zero_sum[K] ~ normal(0.3, 1.2)\n}\n",
        &BoundData::new().with_dim("K", 4),
    );
    let q = [0.4, -0.9, 1.3];
    let (theta, log_jac) = zero_sum.forward_transform(&q).expect("forward");
    assert_rel(theta.iter().sum(), 0.0, 1e-15, "sum");
    assert_rel(log_jac, 0.0, 0.0, "log-Jacobian");
    check_round_trip(&zero_sum, &q, 1e-14);
    check_fd(&zero_sum, &q, 1e-3, 1e-9);
    // The rounding of large entries is not a violation of the constraint ...
    for q in [[1e12, 1.0, -3e12], [7e12, 3e12, 1e11], [0.3, 1e13, 2.7e12]] {
        check_round_trip(&zero_sum, &q, 1e-3);
    }
    // ... but a sum of 1 is, at any magnitude that can resolve it.
    assert!(
        zero_sum
            .inverse_transform(&[1e12, -1e12, 1.0, 0.0])
            .is_err()
    );
}

// ---------------------------------------------------------------------------
// BlockDiagMv
// ---------------------------------------------------------------------------

const VARYING_SLOPES: &str = r"
model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(PRIOR)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

fn slopes(
    prior: &str,
    k: usize,
    groups: usize,
    x: &[f64],
    group: &[usize],
    y: &[f64],
) -> ReducedPosterior {
    let data = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", k)
        .with_dim("Obs", y.len())
        .with_reals("X", x.to_vec())
        .with_indices("group", group)
        .with_reals("y", y.to_vec());
    bind(&VARYING_SLOPES.replace("PRIOR", prior), &data)
}

/// `ln half_normal(x | 2)`.
fn half_normal_2(x: f64) -> f64 {
    -HALF_LN_2PI - x * x / 8.0
}

#[test]
fn mv_block_large_common_level_does_not_cancel() {
    // Second moments of `y` are 3e18, whose rounding exceeds the residual sum of squares 2.
    for level in [0.0, 1e9, -1e12] {
        let y = [level - 1.0, level, level + 1.0];
        let prior = format!("{level:.1}, 1.0");
        let post = slopes(&prior, 1, 1, &[1.0; 3], &[0; 3], &y);
        let q = [level, 0.0, 0.0];
        let (value, grad) = value_grad(&post, &q);
        // The priors at `mu = level`, `tau = sigma = 1`; the Jacobians vanish.
        let block = value - 2.0 * half_normal_2(1.0) + HALF_LN_2PI;
        let exact = -3.0 * HALF_LN_2PI - 2.0_f64.ln() - 1.0;
        assert_rel(block, exact, 1e-14, "marginal");
        assert_rel(exact, -4.449_962_780_173_963, 1e-14, "closed form");
        // Beyond the block: `-1/4` from the prior and `1` from the Jacobian of the logarithm.
        assert_rel(grad[0], 0.0, 1e-14, "d mu");
        assert_rel(grad[1] - 0.75, -0.75, 1e-14, "d tau");
        assert_rel(grad[2] - 0.75, -0.25, 1e-14, "d sigma");

        let (mean, precision) = &post.conditional_mv_moments(&q, 0).expect("moments")[0];
        assert_rel(mean[0], level, 1e-15, "mean");
        assert_rel(precision[0], 4.0, 1e-14, "precision");
    }
}

#[test]
fn mv_block_matches_high_precision_in_hard_cases() {
    // Values and gradients from an 80-digit evaluation of `ln N(y | X mu, X S X^T + sigma^2 I)`
    // with the priors and Jacobians.
    #[allow(clippy::type_complexity)]
    let cases: [(&[f64], &[f64], [f64; 6], f64, [f64; 6]); 5] = [
        // `I + X^T X` rounds to a singular matrix.
        (
            &[1e8, 1e8],
            &[1.0],
            [0.25, -0.5, 0.0, 0.0, 0.0, 0.0],
            -28.184_318_432_030_356,
            [
                0.115_000_004_999_999_99,
                0.145_000_005,
                0.265_625_001_250_000_05,
                0.265_625_001_250_000_05,
                -0.484_374_998_749_999_95,
                0.75,
            ],
        ),
        (
            &[1e8, 1e8],
            &[1.0],
            [0.25, -0.5, 0.75, -0.5, 0.625, -0.5],
            -30.007_601_279_796_82,
            [
                0.029_848_203_593_874_117,
                0.059_848_203_593_874_12,
                -0.940_030_959_482_597_6,
                0.737_600_882_902_171_4,
                -2.358_700_692_670_388_4,
                0.908_030_139_707_139_4,
            ],
        ),
        // One row of ordinary size next to a huge one.
        (
            &[1e8, 1e8, 1.0, -1.0],
            &[1.0, 0.5],
            [0.25, -0.5, 0.75, -0.5, 0.625, -0.5],
            -31.050_435_668_405_036,
            [
                -0.100_211_157_016_419_08,
                0.685_314_654_702_613_4,
                -1.068_895_359_387_526_3,
                0.306_071_425_511_649_23,
                -1.950_939_529_465_730_8,
                0.624_790_612_256_810_5,
            ],
        ),
        // The same with a correlation of `tanh(20)`.
        (
            &[1e8, 1e8, 1.0, -1.0],
            &[1.0, 0.5],
            [0.25, -0.5, 0.75, -0.5, 20.0, -0.5],
            -107.207_089_236_455_64,
            [
                -0.446_844_066_351_714_6,
                1.696_076_051_694_353_6,
                -0.982_611_840_187_339_5,
                0.778_645_596_962_981_3,
                -4.0,
                0.318_623_274_173_869_2,
            ],
        ),
        // Funnel neck in the first coefficient.
        (
            &[1.0, 2.0, 1.0, -1.0, 1.0, 0.5],
            &[1.0, 0.5, -3.0],
            [0.25, -0.5, -20.0, 0.5, -1.25, 0.5],
            -37.584_425_504_763_104,
            [
                -0.760_474_059_809_970_3,
                0.152_436_598_186_899_14,
                1.000_000_000_541_028,
                -0.471_893_281_882_572_2,
                3.393_134_559_651_205_3,
                2.275_308_243_393_868,
            ],
        ),
    ];
    for (case, (x, y, q, value, grad)) in cases.into_iter().enumerate() {
        let post = slopes("0, 5", 2, 1, x, &vec![0; y.len()], y);
        let (v, g) = value_grad(&post, &q);
        assert_rel(v, value, 1e-13, &format!("case {case}"));
        for (i, (&a, e)) in g.iter().zip(grad).enumerate() {
            assert_rel(a, e, 1e-12, &format!("case {case} grad[{i}]"));
        }
        check_fd(&post, &q, 1e-3, 1e-8);
        let draw = post.reconstruct(&q, 11).expect("reconstruct");
        let beta = &draw.values["beta"];
        assert!(beta.iter().all(|b| b.is_finite()), "{beta:?}");
        if x[0] > 1.0 {
            // The huge row fixes the sum of the coefficients to about 1e-8.
            assert!((beta[0] + beta[1] - 1e-8).abs() < 1e-7, "{beta:?}");
        }
    }
}

/// Reproducible values in `[-1, 1)`.
fn uniforms(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let u = (state >> 11) as f64 / (1_u64 << 52) as f64;
            u - 1.0
        })
        .collect()
}

#[test]
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn mv_block_every_kernel_size_matches_the_joint_density() {
    // Sizes 1 to 4 run on the stack, 5 and 6 on the heap. The last group has no observations and
    // the one before it fewer than `K`.
    for k in 1..=6 {
        let groups = 4;
        let group: Vec<usize> = [vec![0; 9], vec![1; 7], vec![2; 1]].concat();
        let n = group.len();
        let x = uniforms(n * k, 5 + k as u64);
        let y: Vec<f64> = uniforms(n, 77).iter().map(|e| 3.0 + e).collect();
        let post = slopes("0, 5", k, groups, &x, &group, &y);
        let mut q = uniforms(post.layout().total_dim, 31);
        check_fd(&post, &q, 1e-3, 1e-9);

        // `p(theta) p(beta | theta) = p(theta, beta)`.
        let beta = uniforms(groups * k, 13);
        let (value, _) = value_grad(&post, &q);
        let (theta, log_jac) = post.forward_transform(&q).expect("forward");
        let mut conditional = 0.0;
        for (b, (mean, precision)) in beta
            .chunks(k)
            .zip(post.conditional_mv_moments(&q, 0).expect("moments"))
        {
            let d: Vec<f64> = b.iter().zip(&mean).map(|(b, m)| b - m).collect();
            let mut quad = 0.0;
            let mut a = precision.clone();
            for i in 0..k {
                for j in 0..k {
                    quad += d[i] * precision[i * k + j] * d[j];
                }
            }
            for p in 0..k {
                conditional += 0.5 * a[p * k + p].ln() - HALF_LN_2PI;
                for i in (p + 1)..k {
                    let f = a[i * k + p] / a[p * k + p];
                    for j in p..k {
                        a[i * k + j] -= f * a[p * k + j];
                    }
                }
            }
            conditional -= 0.5 * quad;
        }
        let model = compile_source(
            &VARYING_SLOPES.replace("PRIOR", "0, 5"),
            &ModuleRegistry::new(),
            None,
        )
        .expect("compile");
        let data = DataEnv::new()
            .with_dim("Group", groups)
            .with_dim("K", k)
            .with_dim("Obs", n)
            .with_reals("X", x)
            .with_indices("group", &group)
            .with_reals("y", y);
        let params = ParamEnv::new()
            .with_reals("mu", theta[..k].to_vec())
            .with_reals("tau", theta[k..2 * k].to_vec())
            .with_reals("l_omega", theta[2 * k..2 * k + k * k].to_vec())
            .with_real("sigma", theta[2 * k + k * k])
            .with_reals("beta", beta);
        let joint = RefInterpreter::new(&model)
            .eval_log_density(&data, &params)
            .as_finite()
            .expect("finite");
        assert_rel(value - log_jac + conditional, joint, 1e-12, "joint");

        // Without data the draw of the last group comes from the prior.
        q[k..2 * k].fill(-30.0);
        let draw = post.reconstruct(&q, 3).expect("reconstruct");
        for (b, mu) in draw.values["beta"][3 * k..].iter().zip(&q) {
            assert_rel(*b, *mu, 1e-11, "prior draw");
        }
    }
}

#[test]
fn mv_block_in_a_general_density_pulls_back_without_the_jacobian() {
    // The specialized evaluator does not know a vector location, so the rest of this model runs
    // as a compiled density that has the Jacobians already.
    let src = VARYING_SLOPES.replace("PRIOR", "0, 5").replace(
        "    sigma: positive",
        "    plate j in K {\n        extra[j] ~ normal(mu[j], 1.5)\n    }\n    sigma: positive",
    );
    let data = BoundData::new()
        .with_dim("Group", 2)
        .with_dim("K", 2)
        .with_dim("Obs", 5)
        .with_reals("X", uniforms(10, 4))
        .with_indices("group", &[0, 1, 1, 0, 1])
        .with_reals("y", uniforms(5, 6));
    let post = bind(&src, &data);
    assert_eq!(post.layout().total_dim, 8);
    for u in [0.7, 20.0, -20.0] {
        let mut q = uniforms(8, 21);
        q[4] = u;
        check_fd(&post, &q, 1e-3, 1e-8);
    }
}

#[test]
fn mv_block_does_not_square_sigma() {
    let post = slopes("0, 5", 1, 1, &[1.0; 2], &[0; 2], &[1.0, 2.0]);
    let q = [0.5, 0.0, 400.0];
    // `sigma^2 = e^800` overflows; the half-normal prior does as well, so look at the draw.
    let draw = post.reconstruct(&q, 5).expect("reconstruct");
    assert!(draw.values["beta"][0].is_finite());
    let (mean, precision) = &post.conditional_mv_moments(&q, 0).expect("moments")[0];
    assert_rel(mean[0], 0.5, 1e-15, "prior mean");
    assert_rel(precision[0], 1.0, 1e-15, "prior precision");
}

// ---------------------------------------------------------------------------
// Grouped non-centered observations
// ---------------------------------------------------------------------------

const GROUPED: &str = r"
model grouped[G, Obs](
    g: index[G][Obs], b: int[Obs], c: int[Obs], y: real[Obs], w: real[Obs],
    se: positive[Obs], sg: positive[G]
) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    sigma: positive ~ half_normal(2.0)
    plate j in G {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe FACTOR
    }
}
";

#[test]
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn grouped_observations_match_reference_and_fd() {
    let (n, groups) = (500, 5);
    let noise = uniforms(4 * n, 99);
    // Group 3 has no observations.
    let g: Vec<usize> = (0..n).map(|i| [0, 1, 2, 4][(i * i + i / 7) % 4]).collect();
    let b: Vec<i64> = noise[..n].iter().map(|&u| i64::from(u > -0.3)).collect();
    #[allow(clippy::cast_possible_truncation)]
    let c: Vec<i64> = noise[n..2 * n]
        .iter()
        .map(|&u| (4.0 * (u + 1.0)) as i64)
        .collect();
    let y: Vec<f64> = noise[2 * n..3 * n].iter().map(|u| 1.0 + 2.0 * u).collect();
    let se: Vec<f64> = noise[3 * n..].iter().map(|u| 1.5 + u).collect();
    let sg = vec![0.5, 1.0, 1.5, 2.0, 2.5];
    let w: Vec<f64> = y.iter().map(|v| 0.5 - v).collect();

    for factors in [
        &["b[i] ~ bernoulli_logit(alpha[g[i]])"][..],
        &["c[i] ~ poisson_log(alpha[g[i]])"],
        // A second family keeps Pass 4 from eliminating `alpha`.
        &[
            "y[i] ~ normal(alpha[g[i]], sigma)",
            "b[i] ~ bernoulli_logit(alpha[g[i]])",
        ],
        &[
            "y[i] ~ normal(alpha[g[i]], se[i])",
            "w[i] ~ normal(alpha[g[i]], sg[g[i]])",
            "c[i] ~ poisson_log(alpha[g[i]])",
        ],
    ] {
        let src = GROUPED.replace("FACTOR", &factors.join("\n        observe "));
        let model = compile_source(&src, &ModuleRegistry::new(), None).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        assert_eq!(plan.non_centerings.len(), 1, "{factors:?}");
        let bound = BoundData::new()
            .with_dim("G", groups)
            .with_dim("Obs", n)
            .with_indices("g", &g)
            .with_ints("b", b.clone())
            .with_ints("c", c.clone())
            .with_reals("y", y.clone())
            .with_reals("w", w.clone())
            .with_reals("se", se.clone())
            .with_reals("sg", sg.clone());
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let q = [0.3, -0.4, 0.2, 0.5, -1.0, 1.5, 0.1, -0.7];
        assert_eq!(post.layout().total_dim, q.len());
        let (value, grad) = value_grad(&post, &q);
        check_fd(&post, &q, 1e-3, 1e-9);

        let (theta, log_jac) = post.forward_transform(&q).expect("forward");
        let alpha: Vec<f64> = q[3..].iter().map(|z| theta[0] + theta[1] * z).collect();
        let data = DataEnv::new()
            .with_dim("G", groups)
            .with_dim("Obs", n)
            .with_indices("g", &g)
            .with_ints("b", b.clone())
            .with_ints("c", c.clone())
            .with_reals("y", y.clone())
            .with_reals("w", w.clone())
            .with_reals("se", se.clone())
            .with_reals("sg", sg.clone());
        let params = ParamEnv::new()
            .with_real("mu", theta[0])
            .with_real("tau", theta[1])
            .with_real("sigma", theta[2])
            .with_reals("alpha", alpha.clone());
        let reference = RefInterpreter::new(&model)
            .eval_log_density(&data, &params)
            .as_finite()
            .expect("finite");
        let expected = reference + log_jac + post.non_center_jacobian(&q).expect("scale");
        assert!(
            (value - expected).abs() < 1e-10,
            "{factors:?}: {value} vs {expected}"
        );

        // Sharper than differences: the compiled density of `alpha`, one term per observation,
        // pulled back through `alpha = mu + tau z`.
        let centered = ReducedPosterior::bind(compile_black_box(&model).expect("plan"), &bound)
            .expect("bind black box");
        let mut q_alpha = q;
        q_alpha[3..].copy_from_slice(&alpha);
        let (_, g) = value_grad(&centered, &q_alpha);
        let mut pulled = [g[0], g[1] + 5.0, g[2], 0.0, 0.0, 0.0, 0.0, 0.0];
        for j in 3..8 {
            pulled[0] += g[j];
            pulled[1] += theta[1] * q[j] * g[j];
            pulled[j] = theta[1] * g[j];
        }
        for (i, (&a, e)) in grad.iter().zip(pulled).enumerate() {
            assert_rel(a, e, 1e-12, &format!("{factors:?} grad[{i}]"));
        }
    }
}

#[test]
fn grouped_bernoulli_gradient_survives_saturation() {
    let src = GROUPED.replace("FACTOR", "b[i] ~ bernoulli_logit(alpha[g[i]])");
    let data = BoundData::new()
        .with_dim("G", 1)
        .with_dim("Obs", 3)
        .with_indices("g", &[0; 3])
        .with_ints("b", vec![1; 3]);
    let data = ["y", "w", "se"]
        .into_iter()
        .fold(data, |d, name| d.with_reals(name, vec![1.0; 3]))
        .with_ints("c", vec![0; 3])
        .with_reals("sg", vec![1.0]);
    let post = bind(&src, &data);
    // `alpha = 40`: the likelihood moves `mu` by `3 sigmoid(-40)`, which `3 - 3 sigmoid(40)`
    // rounds to 0. Prior and `z` contribute `-40 / 25` and 0.
    let (_, grad) = value_grad(&post, &[40.0, 0.0, 0.0, 0.0]);
    assert_rel(grad[0], -1.6, 1e-15, "d mu");
    assert_ratio(grad[3], 3.0 * (-40.0_f64).exp(), 1e-14, "d z");
}

// ---------------------------------------------------------------------------
// HMM sweeps
// ---------------------------------------------------------------------------

#[test]
fn hmm_sweeps_match_enumeration_at_every_length() {
    const HMM: &str = r"
model hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
        sigma[s]: positive ~ half_normal(2)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";
    let model = compile_source(HMM, &ModuleRegistry::new(), None).expect("compile");
    // One observation leaves no transition to sweep over. The outlier 60 has emission
    // probabilities that underflow next to each other.
    for y in [
        vec![0.7],
        vec![0.7, -1.2],
        vec![0.7, -1.2, 2.5, 0.1, 3.0, -2.0],
        vec![0.7, 60.0, 2.5, -40.0],
    ] {
        for k in [2, 3] {
            let data = BoundData::new()
                .with_dim("Time", y.len())
                .with_dim("State", k)
                .with_reals("y", y.clone());
            let post = bind(HMM, &data);
            let q = uniforms(post.layout().total_dim, 3 + k as u64);
            check_fd(&post, &q, 1e-3, 1e-8);
            // Initial and transition probabilities down to `sigmoid(-40)`, whose adjoints are
            // large.
            let mut tail = q.clone();
            for (u, sign) in tail[..k * k - 1].iter_mut().zip([1.0, -1.0].iter().cycle()) {
                *u = 40.0 * sign;
            }
            check_fd(&post, &tail, 1e-3, 1e-8);
            let (value, _) = value_grad(&post, &q);
            let (theta, log_jac) = post.forward_transform(&q).expect("forward");
            let data = DataEnv::new()
                .with_dim("Time", y.len())
                .with_dim("State", k)
                .with_reals("y", y.clone());
            let params = ParamEnv::new()
                .with_reals("pi", theta[..k].to_vec())
                .with_reals("trans", theta[k..k + k * k].to_vec())
                .with_reals("mu", theta[k + k * k..2 * k + k * k].to_vec())
                .with_reals("sigma", theta[2 * k + k * k..].to_vec());
            let reference = RefInterpreter::new(&model)
                .eval_marginal_log_density(&data, &params, 100_000)
                .as_finite()
                .expect("finite");
            assert_rel(value - log_jac, reference, 1e-13, "marginal");
            let path = &post.reconstruct_discrete(&q, 8).expect("ffbs")["z"];
            assert_eq!(path.len(), y.len());
        }
    }
}

// ---------------------------------------------------------------------------
// PR #225 adversarial math review regressions (P1-1, P1-2, P1-3, P2-1)
// ---------------------------------------------------------------------------

#[test]
fn mv_block_sigma_grad_is_cancellation_free_via_q22_rho() {
    // P1-1a: K=1, X=[1e8], y=[0], mu=[1e9], tau=[1], sigma=1 -> exact likelihood+Jac d/d(log sigma)
    // = 101.0; VARYING_SLOPES has sigma ~ half_normal(2) with d/d(log sigma) = -1/4 = -0.25 -> 100.75.
    let post1 = slopes("0.0, 5.0", 1, 1, &[1e8], &[0], &[0.0]);
    let q1 = [1e9, 0.0, 0.0];
    let (_, g1) = value_grad(&post1, &q1);
    let prior_d_log_sigma = -0.25;
    assert_rel(
        g1[2],
        101.0 + prior_d_log_sigma,
        1e-10,
        "K=1 d/d(log sigma)",
    );

    // P1-1b: K=2, X=[1e8, 1e8], y=[0], mu=[1e8, 1e8], tau=[1, 1], L=I, sigma=1.
    // Marginal variance V = 1 + 2e16, mean = 2e16 -> likelihood d/d(log sigma) = 1.0;
    // plus LowerExp Jacobian (+1.0) + half_normal(2) prior (-0.25) = 1.75.
    let post2 = slopes("0.0, 5.0", 2, 1, &[1e8, 1e8], &[0], &[0.0]);
    let q2 = [1e8, 1e8, 0.0, 0.0, 0.0, 0.0];
    let (_, g2) = value_grad(&post2, &q2);
    assert_rel(g2[5], 2.0 + prior_d_log_sigma, 1e-10, "K=2 d/d(log sigma)");

    // P1-1c: Opus's extreme-small-sigma counterexample: K=2, n=2, X=[[1,0.4],[0.3,-1]], y=[1,0.5], ln(sigma)=-37.
    let post3 = slopes(
        "0.0, 5.0",
        2,
        1,
        &[1.0, 0.4, 0.3, -1.0],
        &[0, 0],
        &[1.0, 0.5],
    );
    let q3 = [0.3, -0.4, 0.2, 0.1, 0.0, -37.0];
    let (_, g3) = value_grad(&post3, &q3);
    assert_rel(g3[5], 1.0, 1e-10, "K=2 ln(sigma)=-37 d/d(log sigma)");
}

#[test]
fn mv_block_subnormal_sigma_returns_outside_support_not_fault() {
    // P1-2: u_sigma = -714 gives subnormal sigma (~8.21e-311) with 1/sigma = +inf.
    // Must return OutsideSupport (never Fault/NaN) on both Obs=0 and Obs=1.
    for obs in [0usize, 1] {
        let g_idx = vec![0usize; obs];
        let x = vec![1.0; obs * 2];
        let y = vec![0.0; obs];
        let post = slopes("0.0, 5.0", 2, 1, &x, &g_idx, &y);
        let q = [0.0, 0.0, 0.0, 0.0, 0.0, -714.0];
        let mut grad = vec![0.0; q.len()];
        let out = post.evaluator().value_grad(&q, &mut grad);
        assert!(
            matches!(out, Outcome::OutsideSupport),
            "Obs={obs}, u_sigma=-714 expected OutsideSupport, got {out:?}"
        );
    }

    // Empty block (Obs=0) with finite sigma must not corrupt sigma gradient.
    let post_empty = slopes("0.0, 5.0", 2, 1, &[], &[], &[]);
    let q = [0.3, -0.4, 0.2, 0.1, 0.0, 0.0];
    let (_, grad) = value_grad(&post_empty, &q);
    // Only half_normal(2) prior (-0.25) + LowerExp Jacobian (+1.0) contributes to sigma: 0.75.
    assert_rel(grad[5], 0.75, 1e-12, "Obs=0 sigma grad");
}

#[test]
fn chol_corr_subnormal_diagonal_round_trips_and_exp_bijectors_guard_overflow() {
    const BOUNDS: &str = r"
model bounds() {
    a: lower(0) ~ half_normal(2)
    b: upper(0) ~ normal(-1, 2)
}
";
    // P1-3a: CholCorr at |u| = 711.0 produces a positive subnormal diagonal where
    // entry / tail_norm overflows f64::MAX, yet asymptotic log formula recovers u exactly.
    let post = bind(LKJ, &BoundData::new().with_dim("K", 2));
    for u in [711.0, -711.0] {
        let (theta, log_jac) = post.forward_transform(&[u]).expect("forward at 711");
        assert!(theta[3] > 0.0 && theta[3].is_finite(), "diag={}", theta[3]);
        assert!(log_jac.is_finite());
        let recovered = post.inverse_transform(&theta).expect("inverse at 711");
        assert!(
            (recovered[0] - u).abs() <= 1e-12 * u.abs(),
            "u={u}: got {}",
            recovered[0]
        );
    }

    // P1-3b: LowerExp / UpperNegExp reject overflow in forward_transform and never yield NaN
    // in pullback when gx == 0.0 at large u.
    let bounds_post = bind(BOUNDS, &BoundData::new());
    assert!(
        bounds_post.forward_transform(&[800.0, 0.0]).is_err(),
        "LowerExp must reject overflow at u=800"
    );
    assert!(
        bounds_post.forward_transform(&[0.0, 800.0]).is_err(),
        "UpperNegExp must reject overflow at u=800"
    );
    // Evaluating at u=710 overflows exp(710) -> must report a DomainError fault (never finite NaN/inf).
    let mut g = vec![0.0; 2];
    let out = bounds_post.evaluator().value_grad(&[710.0, 0.0], &mut g);
    assert!(
        matches!(
            out,
            Outcome::Fault {
                kind: FaultKind::DomainError,
                ..
            }
        ),
        "overflowing LowerExp must report DomainError fault, got {out:?}"
    );
    let out_upper = bounds_post.evaluator().value_grad(&[0.0, 710.0], &mut g);
    assert!(
        matches!(
            out_upper,
            Outcome::Fault {
                kind: FaultKind::DomainError,
                ..
            }
        ),
        "overflowing UpperNegExp must report DomainError fault, got {out_upper:?}"
    );
}

#[test]
fn hmm_tiny_sigma_with_zero_residual_does_not_produce_nan() {
    // P2-1: u_sigma = -460 -> sd ~ 1.6e-200 where sd^2 underflows to 0.0.
    // With y[t] == mu[s], diff / sd == 0.0 must stay finite (not (-inf) * 0.0 = NaN).
    const HMM_TINY: &str = r"
model hmm_tiny[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
        sigma[s]: positive ~ half_normal(2)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";
    const HMM_SHARED_TINY: &str = r"
model hmm_shared_tiny[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    sigma: positive ~ half_normal(2)
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";
    for u_sigma in [-460.0_f64, (6e-155_f64).ln()] {
        for y in [vec![0.0], vec![0.0, 0.0]] {
            let data = BoundData::new()
                .with_dim("Time", y.len())
                .with_dim("State", 2)
                .with_reals("y", y.clone());
            let post = bind(HMM_TINY, &data);
            // Unconstrained layout for State=2: pi(1), trans(2), mu(2), sigma(2) -> 7 coords.
            let q = vec![0.0, 0.0, 0.0, 0.0, 0.0, u_sigma, u_sigma];
            let (val, grad) = value_grad(&post, &q);
            assert!(val.is_finite(), "T={}, u={u_sigma}: val={val}", y.len());
            assert!(
                grad.iter().all(|g| g.is_finite()),
                "T={}, u={u_sigma}: non-finite grad={grad:?}",
                y.len()
            );
            // At y == mu == 0 with symmetric states and tiny sigma (prior grad ~ 0),
            // likelihood d/d(log sigma[s]) = -T/2 and LowerExp Jacobian = +1 -> 1 - T/2.
            #[allow(clippy::cast_precision_loss)]
            let expected_d_log_sigma = 1.0 - 0.5 * (y.len() as f64);
            assert_rel(
                grad[5],
                expected_d_log_sigma,
                1e-12,
                "per-state d/d(log sigma[0])",
            );
            assert_rel(
                grad[6],
                expected_d_log_sigma,
                1e-12,
                "per-state d/d(log sigma[1])",
            );
            let path = &post.reconstruct_discrete(&q, 42).expect("ffbs")["z"];
            assert_eq!(path.len(), y.len());
        }
    }

    // Shared-sigma T=1, y=mu=0, sd=6e-155: `-0.5 / sd^2` is finite while `1 / sd^2` overflows.
    // Likelihood d/d(log sigma) = -1.0, plus LowerExp Jacobian (+1.0) -> 0.0 (never NaN).
    let shared_data = BoundData::new()
        .with_dim("Time", 1)
        .with_dim("State", 2)
        .with_reals("y", vec![0.0]);
    let shared_post = bind(HMM_SHARED_TINY, &shared_data);
    // Unconstrained layout: pi(1), sigma(1), trans(2), mu(2) -> 6 coords.
    let q_shared = [0.0, (6e-155_f64).ln(), 0.0, 0.0, 0.0, 0.0];
    let (val_shared, grad_shared) = value_grad(&shared_post, &q_shared);
    assert!(val_shared.is_finite(), "shared val={val_shared}");
    assert!(
        grad_shared.iter().all(|g| g.is_finite()),
        "shared non-finite grad={grad_shared:?}"
    );
    assert_rel(grad_shared[1], 0.0, 1e-12, "shared T=1 d/d(log sigma)");
}
